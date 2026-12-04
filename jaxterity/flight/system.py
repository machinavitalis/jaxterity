# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""One diagram: an electric quadrotor from its battery to its controller.

:func:`quadrotor_system` assembles the cascade of
:func:`~jaxterity.flight.quadrotor_diagram` around the same airframe, with the
ideal rotor lag replaced by speed controllers, motors and propellers on one
battery (:mod:`jaxterity.flight.propulsion`), with the air's density taken from
the vehicle's altitude and, if asked for, shear, turbulence and gusts
(:mod:`jaxterity.flight.environment`).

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
from typing import Any

import jax.numpy as jnp
import jaxonomy
from jaxonomy.library import Adder, Constant, isa_density

from ..errors import JaxterityError
from ..robot.block import RobotBlock
from .blocks import RotorForce
from .environment import AirData, Wind, add_wind, seed_turbulence
from .navigation import SensorSettings, add_navigation, seed_sensors
from .propulsion import (
    ElectricPropulsion,
    PackSpec,
    PropulsionSpec,
    SpeedController,
    hover_point,
)
from .quadrotor import _G, Airframe, LoopRates, _add_cascade, _wire_cascade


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

    def context(self, key=None):
        """A context at the initial condition the system was built with.

        Args
        ----
        key : jax.random.PRNGKey or None
            The run's key: every random source of the system takes its stream
            from it. None is ``PRNGKey(0)``. Not traceable: to ``vmap`` over
            runs, build one context per key and stack them.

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
    rates: LoopRates = LoopRates(),
    position: dict | None = None,
    velocity: dict | None = None,
    attitude: dict | None = None,
    rate: dict | None = None,
    speed_controller: dict | None = None,
    network: bool = False,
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
        Initial state of charge.
    wind : array-like ``(3,)`` or Wind
        A constant velocity of the air, world, m/s, or a
        :class:`~jaxterity.flight.Wind` setting (shear above the ground at
        ``z = 0``, turbulence, gust).
    external_force : array-like ``(3,)``
        A constant force on the centre of mass, world, N.
    field_elevation : float
        Height of the world origin above mean sea level, m.
    sensors : SensorSettings or None
        Fly on what these sensors measure, through an estimator
        (:mod:`jaxterity.flight.navigation`). None flies on the true state.
    rates : LoopRates
        Rates of the cascade's loops.
    position, velocity, attitude, rate, speed_controller : dict or None
        Further arguments of each controller block.
    network : bool
        Fly Jaxonomy's compiled propulsion units
        (:func:`~jaxterity.physics.add_propulsion_network`) instead of the
        averaged block. The system is then stiff: use the ``bdf`` solver, and
        expect it to run far slower than real time.

    Returns
    -------
    QuadrotorSystem
        ``diagram`` exports ``q``, ``qd``, ``rotor_speeds`` and ``soc``.

    Raises
    ------
    JaxterityError
        If the pack cannot hover the airframe at ``soc0``.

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
    cascade = _add_cascade(builder, airframe, rates, position, velocity, attitude, rate)
    esc = builder.add(
        SpeedController(
            propulsion,
            n,
            duty0=jnp.full(n, start.duty),
            **(speed_controller or {}),
        )
    )
    w0 = jnp.full(n, start.speed)
    power: Any
    if network:
        from ..physics.propulsion_network import add_propulsion_network

        power = add_propulsion_network(
            builder,
            propulsion,
            battery,
            n,
            w0=w0,
            soc0=soc0,
            current0=float(start.current),
        )
        duty_in, density_in = power.duty, power.density
        speeds, soc, voltage = power.speeds, power.soc, power.voltage
    else:
        power = builder.add(
            ElectricPropulsion(propulsion, battery, n, w0=w0, soc0=soc0)
        )
        duty_in, density_in = power.input_ports
        speeds, soc, voltage = power.output_ports[:3]
    air = builder.add(AirData(field_elevation=field_elevation))
    force = builder.add(
        RotorForce(
            airframe.rotors,
            drag_coefficient=airframe.drag_coefficient,
            density_input=True,
        )
    )
    body = builder.add(RobotBlock(airframe.robot, q0, qd0))
    total = builder.add(Adder(2, name="total_force"))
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
            mass=airframe.mass,
            q0=q0,
            qd0=qd0,
        )
    turbulence = gust = None
    if wind_source is None:
        wind_source, turbulence, gust = add_wind(builder, wind, q)

    seen_q, seen_qd = (
        (q, qd) if navigation is None else (navigation.estimate.output_ports)
    )
    _wire_cascade(
        builder,
        cascade,
        position_setpoint=position_source.output_ports[0],
        yaw_setpoint=yaw_source.output_ports[0],
        q=seen_q,
        qd=seen_qd,
    )
    for source, destination in (
        (cascade.allocator.output_ports[0], esc.input_ports[0]),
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
    )


__all__ = ["quadrotor_system", "QuadrotorSystem"]
