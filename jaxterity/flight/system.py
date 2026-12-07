# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""One diagram: an electric quadrotor from its battery to its controller.

:func:`quadrotor_system` assembles the cascade of
:func:`~jaxterity.flight.quadrotor_diagram` around the same airframe, with the
ideal rotor lag replaced by speed controllers, motors and propellers on one
battery (:mod:`jaxterity.flight.propulsion`), with the air's density taken from
the vehicle's altitude and, if asked for, shear, turbulence and gusts
(:mod:`jaxterity.flight.environment`). With sensor settings the controllers fly
on an estimate (:mod:`jaxterity.flight.navigation`), and with a mission a flight
manager takes the vehicle from the ground and back to it
(:mod:`jaxterity.flight.mission`).

This is a simulation on nominal values. Nothing in it has been compared with a
flight.

Frame
-----
world (z up) and body (rotors push along ``+z``).

Units
-----
SI.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax.numpy as jnp
import jaxonomy
import numpy as np
from jaxonomy.framework.dependency_graph import DependencyTicket
from jaxonomy.framework.leaf_system import LeafSystem
from jaxonomy.library import Adder, Clock, Constant, isa_density

from ..errors import JaxterityError
from ..robot.block import RobotBlock
from ._units import declare_units
from ._values import require
from .blocks import RotorForce
from .environment import AirData, Wind, add_wind, seed_turbulence, set_wind
from .excitation import ExcitationSource, ManoeuvrePlan
from .mission import (
    Arming,
    FlightEvents,
    GroundContact,
    Guidance,
    Mission,
    Transition,
    TransitionLog,
    flight_state_machine,
)
from .navigation import SensorSettings, add_navigation, seed_sensors
from .propulsion import (
    ElectricPropulsion,
    PackSpec,
    PropulsionSpec,
    SpeedController,
    hover_point,
    set_soc,
)
from .quadrotor import _G, Airframe, LoopRates, add_cascade, wire_cascade


class _ScriptedCommands(LeafSystem):
    """A command link and a termination command as functions of time.

    Outputs ``link_valid`` (0 inside a dropout window) and ``terminate`` (from
    ``terminate_at`` on); parameters ``link_dropouts`` ``(n, 2)`` and
    ``terminate_at``, s.
    """

    def __init__(self, link_dropouts, terminate_at, *, name: str = "commands"):
        super().__init__(name=name)
        windows = np.asarray(link_dropouts, dtype=float).reshape(-1, 2)
        self.declare_dynamic_parameter("link_dropouts", jnp.asarray(windows))
        self.declare_dynamic_parameter(
            "terminate_at", jnp.asarray(terminate_at, dtype=float)
        )
        for output, calc, value in (
            ("link_valid", self._link, 1.0),
            ("terminate", self._terminate, False),
        ):
            self.declare_output_port(
                calc,
                name=output,
                requires_inputs=False,
                prerequisites_of_calc=[DependencyTicket.time],
                default_value=jnp.asarray(value),
            )
        declare_units(
            self,
            outputs={"link_valid": "1", "terminate": "1"},
            parameters={"link_dropouts": "s", "terminate_at": "s"},
        )

    def _link(self, time, state, **params):
        windows = params["link_dropouts"]
        lost = jnp.any((time >= windows[:, 0]) & (time < windows[:, 1]))
        return jnp.where(lost, 0.0, 1.0)

    def _terminate(self, time, state, **params):
        return time >= params["terminate_at"]


def _scripted(link_dropouts, terminate_at, mission):
    """The two scripted arguments of :func:`quadrotor_system`, checked."""
    if link_dropouts is None and terminate_at is None:
        return None
    if mission is None:
        raise JaxterityError(
            "quadrotor_system: link_dropouts and terminate_at act through the "
            "flight manager. Fix: give a mission."
        )
    refused = JaxterityError(
        "quadrotor_system: link_dropouts must be (start, end) windows with "
        f"0 <= start < end, got {link_dropouts}."
    )
    try:
        windows = [(float(a), float(b)) for a, b in (link_dropouts or ())]
    except (TypeError, ValueError):
        raise refused from None
    if not all(0.0 <= a < b for a, b in windows):
        raise refused
    at = math.inf if terminate_at is None else float(terminate_at)
    if not at >= 0.0:
        raise JaxterityError(
            f"quadrotor_system: terminate_at must be >= 0, got {terminate_at}."
        )
    return windows, at


def set_flying_mass(context, body: RobotBlock, mass, *, ground=None, truth=None):
    """``context`` with a flying body of ``mass``.

    Sets what the body's mass means to every block that holds it: the body's own
    ``<link>.mass`` parameter (its inertia and centre of mass stay, so the
    extra is a point mass at the centre of mass); the ground's spring and
    dampers, which are sized to the vehicle's weight (``ground``); and the mass
    the sensors' truth divides the force by to read a specific force
    (``truth``). The controllers, the estimator and the flight manager are
    designed for the bare airframe and stay so. Traceable.

    Args
    ----
    context : jaxonomy context
        Of the diagram that holds the blocks.
    body : RobotBlock
        The floating body: a robot of one link.
    mass : float
        The flying body's whole mass, kg.
    ground : GroundContact or None
        The ground under the body, if there is one.
    truth : SensorTruth or None
        The sensors' truth block, if the controllers fly on sensors.

    Raises
    ------
    JaxterityError
        If the robot has more than one link, or a concrete ``mass`` is not
        finite and positive.

    Frame
    -----
    body.

    Units
    -----
    kg.
    """
    links = body.robot.links
    if len(links) != 1:
        raise JaxterityError(
            f"set_flying_mass: the body must be a robot of one link, got {len(links)}."
        )
    require(
        "set_flying_mass: mass",
        mass,
        lambda v: np.isfinite(v) & (v > 0.0),
        "finite and > 0",
    )
    value = jnp.asarray(mass, dtype=float)
    leaf = context[body.system_id].with_parameters({f"{links[0].name}.mass": value})
    context = context.with_subcontext(body.system_id, leaf)
    if ground is not None:
        context = ground.with_mass(context, value)
    if truth is not None:
        leaf = context[truth.system_id].with_parameters({"mass": value})
        context = context.with_subcontext(truth.system_id, leaf)
    return context


@dataclasses.dataclass(frozen=True)
class QuadrotorSystem:
    """A built :func:`quadrotor_system`: the diagram and its blocks.

    Every block is a field, to read signals from and to set parameters on.

    Frame
    -----
    world and body.

    Units
    -----
    SI.
    """

    diagram: jaxonomy.Diagram
    airframe: Airframe
    position_setpoint: Any
    yaw_setpoint: Any
    wind: Any  #: its output port is the wind at the vehicle, world, m/s
    disturbance: Any
    position: Any
    velocity: Any
    attitude: Any
    rate: Any
    allocator: Any
    speed_controller: SpeedController
    propulsion: Any  #: ElectricPropulsion, or a PropulsionNetwork
    air: AirData
    force: RotorForce
    body: RobotBlock
    turbulence: Any = None  #: DrydenTurbulence, with a Wind that has it
    gust: Any = None  #: DiscreteGust, with a Wind that has one
    navigation: Any = None  #: NavigationBlocks, with SensorSettings
    manager: Any = None  #: the flight manager's StateMachine, with a Mission
    events: Any = None  #: FlightEvents
    guidance: Any = None  #: Guidance
    log: Any = None  #: TransitionLog
    ground: Any = None  #: GroundContact
    excitation: Any = None  #: ExcitationSource
    #: The scripted link and termination, with ``link_dropouts`` or
    #: ``terminate_at``: parameters of the same names, s.
    commands: Any = None
    plant: Airframe | None = None  #: the aircraft that flies
    wind_blocks: Any = None  #: the :class:`WindBlocks`, with a ``Wind``
    wind_setting: Wind | None = None  #: the ``Wind`` they were built from

    def context(self, key=None):
        """A context at the initial condition the system was built with.

        Args
        ----
        key : jax.random.PRNGKey or None
            The run's key: every random source of the system takes its stream
            from it. None is ``PRNGKey(0)``. To fly many keys from one
            context, :meth:`with_conditions` sets them (``gust_key``,
            ``sensor_key``), traced or not.

        Frame
        -----
        n/a.

        Units
        -----
        n/a.
        """
        context = self.diagram.create_context()
        if self.turbulence is not None:
            context = seed_turbulence(context, self.turbulence, key)
        if self.navigation is not None:
            context = seed_sensors(context, self.navigation, key)
        return context

    def with_conditions(
        self,
        context,
        *,
        wind_speed=None,
        wind_from=None,
        payload=None,
        soc=None,
        gust_key=None,
        sensor_key=None,
    ):
        """``context`` with the conditions a study varies set, nothing rebuilt.

        Every argument may be traced, so one built system flies many flights
        under ``jax.vmap`` and has a gradient with respect to them under
        ``jax.grad``. A flight without a mode change, as a hover is, has a
        smooth outcome in them; across a change of mode the module documents
        gradients as unsound. The random streams are set by ``gust_key`` and
        ``sensor_key``; one not given keeps the stream the context holds
        (:meth:`context`'s ``key``). A flight given the key ``k`` for both is
        the flight of ``context(k)``.

        What stays as built: the turbulence's nominal height and sample time,
        the shear law and what the checks at build were made against (the
        pack's ability to hover the airframe at its charge, the controllers'
        design mass); a payload the rotors cannot lift, or a charge that cannot
        hover the airframe, is flown, not refused. Of the random streams, how
        each comes from its key (folded with the block's name), the sensors'
        noise levels and biases, and the discrete gust's shape, which has no
        randomness, stay too; a key has no gradient.

        Args
        ----
        context : jaxonomy context
            Of this system's diagram.
        wind_speed : float or None
            Steady wind speed at the ``Wind``'s reference height, m/s, with the
            turbulence and any gust that follow it (:func:`set_wind`).
        wind_from : float or None
            Compass bearing the wind comes from, rad clockwise from north.
        payload : float or None
            Mass carried, kg: a point mass at the centre of mass, added to the
            flying body's own (:func:`set_flying_mass`). 0 is the body as built.
        soc : float or None
            Start charge, in ``[0, 1]`` (:func:`~jaxterity.flight.set_soc`).
        gust_key : jax.random.PRNGKey or None
            The turbulence's stream (:func:`~jaxterity.flight.seed_turbulence`):
            its gust history and start. ``PRNGKey(k)`` for member ``k`` gives
            each member gusts of its own, reproduced from ``k`` alone.
        sensor_key : jax.random.PRNGKey or None
            Every sensor's noise stream (:func:`~jaxterity.flight.seed_sensors`),
            each the key folded with the sensor's name.

        Returns
        -------
        context
            Equal to the input where nothing is given.

        Raises
        ------
        JaxterityError
            If a wind is given and the system was built with a constant wind
            vector; if ``soc`` is given and the system was built with
            ``network=True``; if ``gust_key`` is given and the wind has no
            turbulence, or ``sensor_key`` and the system has no sensors; or a
            concrete value is out of range.

        Frame
        -----
        world.

        Units
        -----
        m/s, rad, kg, state of charge.
        """
        if wind_speed is not None or wind_from is not None:
            if self.wind_blocks is None:
                raise JaxterityError(
                    "with_conditions: this system was built with a constant wind "
                    "vector, which has no speed or direction to vary. Fix: build "
                    "it with a Wind."
                )
            context = set_wind(
                context,
                self.wind_blocks,
                self.wind_setting,
                speed=wind_speed,
                from_direction=wind_from,
            )
        if payload is not None:
            require(
                "with_conditions: payload",
                payload,
                lambda v: np.isfinite(v) & (v >= 0.0),
                "finite and >= 0",
            )
            truth = None if self.navigation is None else self.navigation.truth
            context = set_flying_mass(
                context,
                self.body,
                self.plant.mass + jnp.asarray(payload, dtype=float),
                ground=self.ground,
                truth=truth,
            )
        if soc is not None:
            if not isinstance(self.propulsion, ElectricPropulsion):
                raise JaxterityError(
                    "with_conditions: the compiled propulsion network (network="
                    "True) fixes its start charge when it is compiled. Fix: build "
                    "it at the charge, or use network=False."
                )
            context = set_soc(context, self.propulsion, soc)
        if gust_key is not None:
            if self.turbulence is None:
                raise JaxterityError(
                    "with_conditions: gust_key is given and this system has no "
                    "turbulence. Fix: build it with Wind(..., turbulence=True), "
                    "or leave gust_key out."
                )
            context = seed_turbulence(context, self.turbulence, gust_key)
        if sensor_key is not None:
            if self.navigation is None:
                raise JaxterityError(
                    "with_conditions: sensor_key is given and this system has no "
                    "sensors. Fix: build it with sensors=SensorSettings(), or "
                    "leave sensor_key out."
                )
            context = seed_sensors(context, self.navigation, sensor_key)
        return context

    def transitions(self, context) -> list[Transition]:
        """The flight manager's record in a run's final context.

        Args
        ----
        context : jaxonomy context
            ``result.context`` of a flight of a system with a mission.

        Raises
        ------
        JaxterityError
            Without a mission, or if the record overflowed.

        Frame
        -----
        n/a.

        Units
        -----
        ns.
        """
        if self.log is None:
            raise JaxterityError("This system has no mission, so no record.")
        return self.log.entries(context[self.log.system_id].discrete_state)


def quadrotor_system(
    airframe: Airframe,
    propulsion: PropulsionSpec,
    battery: PackSpec,
    *,
    position_setpoint=(0.0, 0.0, 0.0),
    yaw_setpoint: float = 0.0,
    q0=None,
    qd0=None,
    soc0: float = 1.0,
    wind=(0.0, 0.0, 0.0),
    external_force=(0.0, 0.0, 0.0),
    field_elevation: float = 0.0,
    sensors: SensorSettings | None = None,
    mission: Mission | None = None,
    plant: Airframe | None = None,
    plant_propulsion: PropulsionSpec | None = None,
    plant_battery: PackSpec | None = None,
    excitation: ManoeuvrePlan | None = None,
    rates: LoopRates = LoopRates(),
    position: dict | None = None,
    velocity: dict | None = None,
    attitude: dict | None = None,
    rate: dict | None = None,
    speed_controller: dict | None = None,
    network: bool = False,
    link_dropouts=None,
    terminate_at: float | None = None,
) -> QuadrotorSystem:
    """Assemble an electric quadrotor and the cascade flying it.

    Setpoints → cascade → rotor-speed commands → speed controllers → duty ratios
    → motors and propellers on one pack → shaft speeds → rotor forces at the
    air's density → the floating body. The flight starts with the shafts at
    the hover speeds of the starting altitude. The controllers' thrust map is at
    sea-level density and their integrators start at zero, so well above sea
    level the vehicle first sags, until the velocity integrator takes up the
    difference.

    Args
    ----
    airframe : Airframe
        e.g. :func:`~jaxterity.flight.x500_airframe`.
    propulsion : PropulsionSpec
        One motor and propeller; one per rotor, all alike. Its coefficients
        should reproduce the airframe's rotor coefficients, as
        ``zoo.x500.propulsion()`` does.
    battery : PackSpec
        The one pack all units draw from.
    position_setpoint : array-like ``(3,)``
        World position to hold, m.
    yaw_setpoint : float
        Heading to hold, rad.
    q0, qd0 : array-like or None
        Initial ``[p, quat]`` and ``[v, ω]`` (default: level, at the origin, at
        rest).
    soc0 : float
        Initial state of charge. A context can start at another:
        :meth:`QuadrotorSystem.with_conditions`.
    wind : array-like ``(3,)`` or Wind
        A constant velocity of the air, world, m/s, or a
        :class:`~jaxterity.flight.Wind` setting (shear above the ground at
        ``z = 0``, turbulence, gust). A context can set the speed and the
        direction of a ``Wind``: :meth:`QuadrotorSystem.with_conditions`.
    external_force : array-like ``(3,)``
        A constant force on the centre of mass, world, N.
    field_elevation : float
        Height of the world origin above mean sea level, m.
    sensors : SensorSettings or None
        Fly on what these sensors measure, through an estimator
        (:mod:`jaxterity.flight.navigation`). None flies on the true state.
    mission : Mission or None
        Fly this mission under the flight manager
        (:mod:`jaxterity.flight.mission`): the vehicle starts disarmed with its
        motors stopped at ``q0``, which is home (default: on the ground at the
        origin), takes off, and lands. ``position_setpoint`` is then unused,
        and the position loop's speed bounds and the velocity loop's horizontal
        acceleration bound are the mission's.
    plant : Airframe or None
        The aircraft that flies, when it is not the one the controllers and the
        estimator were designed for (``airframe``): its body, rotors, drag and
        mass.
        A context can carry a payload on top of its mass:
        :meth:`QuadrotorSystem.with_conditions`.
    plant_propulsion, plant_battery : PropulsionSpec, PackSpec or None
        Likewise the motors, propellers and pack that fly.
    excitation : ManoeuvrePlan or None
        Fly this time table of setpoints and rate doublets
        (:mod:`jaxterity.flight.excitation`), relative to ``q0`` and
        ``yaw_setpoint``; ``position_setpoint`` is then unused. Not with a
        mission.
    rates : LoopRates
        Rates of the cascade's loops.
    position, velocity, attitude, rate, speed_controller : dict or None
        Further arguments of each controller block.
    network : bool
        Fly Jaxonomy's compiled propulsion units
        (:func:`~jaxterity.physics.add_propulsion_network`) instead of the
        averaged block. The system is then stiff: use the ``bdf`` solver, and
        expect it to run far slower than real time.
    link_dropouts : sequence of ``(start, end)`` or None
        Windows, s, in which the command link is lost; the manager acts on a
        loss as the mission's ``link_loss_after`` and ``link_loss_action`` say.
        None wires no link: it is present for ever. Needs a mission.
    terminate_at : float or None
        When the flight is terminated, s: the manager stops the rotors at its
        next sample and never arms again. None wires no termination. Needs a
        mission. Both are scripted by ``system.commands``, whose parameters
        ``link_dropouts`` and ``terminate_at`` can be set per context
        (``terminate_at=float("inf")`` wires one that never comes). A caller
        with its own signals builds from :class:`~jaxterity.flight.FlightEvents`
        and :func:`~jaxterity.flight.flight_state_machine`.

    Returns
    -------
    QuadrotorSystem
        ``diagram`` exports ``q``, ``qd``, ``rotor_speeds`` and ``soc``.

    Raises
    ------
    JaxterityError
        If the pack cannot hover the airframe at ``soc0``; a mission is given
        with a ``q0`` that is not on the ground; ``link_dropouts`` or
        ``terminate_at`` is given without a mission, or out of range.

    Frame
    -----
    world and body.

    Units
    -----
    SI.

    Examples
    --------
    >>> from jaxterity.flight import quadrotor_system, x500_airframe
    >>> from jaxterity.zoo import x500
    >>> system = quadrotor_system(x500_airframe(), x500.propulsion(),
    ...                           x500.battery(), position_setpoint=[1, 0, 0])
    >>> system.speed_controller.dt
    0.001
    """
    n = airframe.rotors.n_rotors
    q0 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] if q0 is None else q0
    flies = airframe if plant is None else plant
    unit_flies = propulsion if plant_propulsion is None else plant_propulsion
    pack_flies = battery if plant_battery is None else plant_battery
    if excitation is not None and mission is not None:
        raise JaxterityError(
            "quadrotor_system: an excitation is flown in one flight mode; give "
            "either excitation or mission."
        )
    if mission is not None and not abs(float(q0[2])) <= 0.1:
        raise JaxterityError(
            "quadrotor_system: a mission starts on the ground, which is at z = 0, "
            f"got q0 at z = {float(q0[2])}. Fix: a q0 with z = 0."
        )
    scripted = _scripted(link_dropouts, terminate_at, mission)
    qd0 = [0.0] * 6 if qd0 is None else qd0
    altitude = field_elevation + float(q0[2])
    start = hover_point(
        propulsion,
        battery,
        airframe.mass * _G / n,
        n_units=n,
        soc=soc0,
        density=isa_density(altitude),
    )
    if mission is not None:
        position = {
            "v_xy_max": mission.cruise_speed,
            "v_up_max": mission.climb_speed,
            "v_down_max": mission.descent_speed,
            **(position or {}),
        }
        velocity = {
            "a_xy_max": mission.cruise_acceleration,
            **(velocity or {}),
            "reset_input": True,
        }
        rate = {**(rate or {}), "reset_input": True}
    if not 0.0 < float(start.duty) < 1.0:
        raise JaxterityError(
            "quadrotor_system: the pack and propulsion unit cannot hover this "
            f"airframe at soc0={soc0}, {altitude:.0f} m above sea level. Fix: a "
            "higher soc0, a larger propeller or a higher pack voltage."
        )
    builder = jaxonomy.DiagramBuilder()

    def constant(value, name):
        return builder.add(Constant(jnp.asarray(value, dtype=float), name=name))

    force_in = jnp.concatenate([jnp.asarray(external_force, dtype=float), jnp.zeros(3)])
    position_source = constant(position_setpoint, "position_setpoint")
    yaw_source = constant(yaw_setpoint, "yaw_setpoint")
    wind_source = None if isinstance(wind, Wind) else constant(wind, "wind")
    disturbance = constant(force_in, "disturbance")
    cascade = add_cascade(
        builder,
        airframe,
        rates=rates,
        position=position,
        velocity=velocity,
        attitude=attitude,
        rate=rate,
    )
    # Under a mission the flight starts disarmed, with the motors stopped.
    armed = mission is None
    esc = builder.add(
        SpeedController(
            propulsion,
            n,
            duty0=jnp.full(n, start.duty if armed else 0.0),
            **(speed_controller or {}),
        )
    )
    w0 = jnp.full(n, start.speed if armed else 0.0)
    power: Any
    if network:
        from ..physics.propulsion_network import add_propulsion_network

        power = add_propulsion_network(
            builder,
            unit_flies,
            pack_flies,
            n,
            w0=w0,
            soc0=soc0,
            current0=float(start.current) if armed else 0.0,
        )
        duty_in, density_in = power.duty, power.density
        speeds, soc, voltage = power.speeds, power.soc, power.voltage
    else:
        power = builder.add(
            ElectricPropulsion(unit_flies, pack_flies, n, w0=w0, soc0=soc0)
        )
        duty_in, density_in = power.input_ports
        speeds, soc, voltage = power.output_ports[:3]
    air = builder.add(AirData(field_elevation=field_elevation))
    force = builder.add(
        RotorForce(
            flies.rotors,
            drag_coefficient=flies.drag_coefficient,
            density_input=True,
        )
    )
    body = builder.add(RobotBlock(flies.robot, q0, qd0))
    ground: Any = None
    if mission is not None:
        ground = builder.add(GroundContact(flies.mass, flies.inertia))
    total = builder.add(Adder(2 if ground is None else 3, name="total_force"))
    q, qd = body.output_ports
    density = air.output_ports[0]
    navigation = None
    if sensors is not None:
        navigation = add_navigation(
            builder,
            sensors,
            q=q,
            qd=qd,
            force=total.output_ports[0],
            mass=flies.mass,
            q0=q0,
            qd0=qd0,
        )
    turbulence = gust = wind_blocks = None
    if wind_source is None:
        wind_blocks = add_wind(builder, wind, q)
        wind_source, turbulence, gust = wind_blocks

    seen_q, seen_qd = (
        (q, qd) if navigation is None else (navigation.estimate.output_ports)
    )
    command = cascade.allocator.output_ports[0]
    manager = events = guidance = log = commands = None
    setpoint = position_source.output_ports[0]
    heading = yaw_source.output_ports[0]
    offset = source = None
    if excitation is not None:
        source = builder.add(
            ExcitationSource(excitation, np.asarray(q0, float)[:3], yaw_setpoint)
        )
        setpoint, heading, offset = source.output_ports
    if mission is not None:
        home = np.asarray(q0, dtype=float)[:3]
        clock = builder.add(Clock(name="mission_clock"))
        link_input = link_dropouts is not None
        terminate_input = terminate_at is not None
        events = builder.add(
            FlightEvents(
                mission,
                home,
                airframe.mass,
                link_input=link_input,
                terminate_input=terminate_input,
            )
        )
        manager = builder.add(
            flight_state_machine(link_input=link_input, terminate_input=terminate_input)
        )
        guidance = builder.add(Guidance(mission, home))
        arming = builder.add(Arming(n))
        log = builder.add(TransitionLog())
        valid = (
            constant(1.0, "gnss_always").output_ports[0]
            if navigation is None
            else navigation.gnss.output_ports[2]
        )
        now = clock.output_ports[0]
        out = {port.name: port for port in manager.output_ports}
        into = {port.name: port for port in manager.input_ports}
        for source, destination in zip(
            (
                seen_q,
                seen_qd,
                cascade.velocity.output_ports[1],
                valid,
                soc,
                out["mode"],
                out["wp"],
                now,
            ),
            events.input_ports,
        ):
            builder.connect(source, destination)
        if scripted is not None:
            commands = builder.add(_ScriptedCommands(*scripted))
            read = {port.name: port for port in events.input_ports}
            for source, name, used in zip(
                commands.output_ports,
                ("link_valid", "terminate"),
                (link_input, terminate_input),
            ):
                if used:
                    builder.connect(source, read[name])
        for port in events.output_ports:
            builder.connect(port, into[port.name])
        builder.connect(now, into["t"])
        for source, destination in zip(
            (out["mode"], out["wp"], out["cause"], seen_q), guidance.input_ports
        ):
            builder.connect(source, destination)
        for name, destination in zip(
            ("mode", "wp", "cause", "entered"), log.input_ports
        ):
            builder.connect(out[name], destination)
        builder.connect(command, arming.input_ports[0])
        builder.connect(out["mode"], arming.input_ports[1])
        command = arming.output_ports[0]
        # Not armed, so nothing for the loops to integrate against.
        builder.connect(arming.output_ports[1], cascade.velocity.input_ports[3])
        builder.connect(arming.output_ports[1], cascade.rate.input_ports[2])
        setpoint = guidance.output_ports[0]
        builder.connect(q, ground.input_ports[0])
        builder.connect(qd, ground.input_ports[1])
        builder.connect(ground.output_ports[0], total.input_ports[2])
    wire_cascade(
        builder,
        cascade,
        position_setpoint=setpoint,
        yaw_setpoint=heading,
        rate_offset=offset,
        q=seen_q,
        qd=seen_qd,
    )
    for source, destination in (
        (command, esc.input_ports[0]),
        (speeds, esc.input_ports[1]),
        (voltage, esc.input_ports[2]),
        (esc.output_ports[0], duty_in),
        (q, air.input_ports[0]),
        (density, density_in),
        (speeds, force.input_ports[0]),
        (q, force.input_ports[1]),
        (qd, force.input_ports[2]),
        (wind_source.output_ports[0], force.input_ports[3]),
        (density, force.input_ports[4]),
        (force.output_ports[0], total.input_ports[0]),
        (disturbance.output_ports[0], total.input_ports[1]),
        (total.output_ports[0], body.input_ports[0]),
    ):
        builder.connect(source, destination)
    builder.export_output(q, "q")
    builder.export_output(qd, "qd")
    builder.export_output(speeds, "rotor_speeds")
    builder.export_output(soc, "soc")
    return QuadrotorSystem(
        diagram=builder.build(name="quadrotor_system"),
        airframe=airframe,
        position_setpoint=position_source,
        yaw_setpoint=yaw_source,
        wind=wind_source,
        disturbance=disturbance,
        position=cascade.position,
        velocity=cascade.velocity,
        attitude=cascade.attitude,
        rate=cascade.rate,
        allocator=cascade.allocator,
        speed_controller=esc,
        propulsion=power,
        air=air,
        force=force,
        body=body,
        turbulence=turbulence,
        gust=gust,
        navigation=navigation,
        manager=manager,
        events=events,
        guidance=guidance,
        log=log,
        ground=ground,
        excitation=source,
        commands=commands,
        plant=flies,
        wind_blocks=wind_blocks,
        wind_setting=wind if wind_blocks is not None else None,
    )


__all__ = ["quadrotor_system", "QuadrotorSystem", "set_flying_mass"]
