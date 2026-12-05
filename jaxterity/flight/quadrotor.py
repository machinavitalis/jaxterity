# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""One diagram: a quadrotor, its rotors and motors, and the cascade flying it."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import jaxonomy
from jaxonomy.library import Adder, Constant

from ..actuators.rotor import RotorDrive, Rotors
from ..robot import Robot
from ..robot.block import RobotBlock
from .blocks import (
    AttitudeController,
    ControlAllocator,
    PositionController,
    RateController,
    RotorForce,
    VelocityController,
)

_G = 9.81


class Airframe(NamedTuple):
    """What the cascade needs to know of a quadrotor.

    ``robot`` is a single body on a floating base whose origin is its centre of
    mass, with its principal axes along the body axes; ``rotors`` push along
    body ``+z``.
    """

    robot: Robot
    rotors: Rotors
    mass: float  #: kg
    inertia: tuple[float, float, float]  #: principal moments, kg·m²
    tau_up: float  #: rotor lag spinning up, s
    tau_down: float  #: rotor lag spinning down, s
    drag_coefficient: float = 0.0  #: rotor drag, N per (rad/s) per (m/s)

    def hover_speeds(self) -> jnp.ndarray:
        """Speeds of a level hover for rotors placed symmetrically, rad/s."""
        n = self.rotors.n_rotors
        k_f = jnp.broadcast_to(self.rotors.k_f, (n,))
        return jnp.sqrt(self.mass * _G / (n * k_f))


def x500_airframe() -> Airframe:
    """The zoo's X500-class quadrotor, at its nominal values."""
    from ..zoo import x500

    return Airframe(
        robot=x500.load(),
        rotors=x500.rotors(),
        mass=x500.MASS,
        inertia=x500.INERTIA,
        tau_up=x500.TAU_UP,
        tau_down=x500.TAU_DOWN,
        drag_coefficient=x500.DRAG_COEFFICIENT,
    )


class LoopRates(NamedTuple):
    """The rate of each loop, Hz (see :mod:`jaxterity.flight.blocks`)."""

    position: float = 50.0
    velocity: float = 50.0
    attitude: float = 250.0
    rate: float = 1000.0


class FlightBlocks(NamedTuple):
    """The blocks of a :func:`quadrotor_diagram`, to read and to set."""

    position_setpoint: Constant
    yaw_setpoint: Constant
    wind: Constant
    disturbance: Constant
    position: PositionController
    velocity: VelocityController
    attitude: AttitudeController
    rate: RateController
    allocator: ControlAllocator
    drive: RotorDrive
    force: RotorForce
    body: RobotBlock


class CascadeBlocks(NamedTuple):
    """The blocks :func:`add_cascade` adds."""

    position: PositionController  #: outputs the velocity setpoint, world, m/s
    velocity: VelocityController  #: output 1 is the collective thrust, N
    attitude: AttitudeController  #: outputs the body-rate setpoint, rad/s
    rate: RateController  #: outputs the body moment, N·m
    allocator: ControlAllocator  #: output 0 is the rotor speed command, rad/s


def add_cascade(
    builder,
    airframe: Airframe,
    *,
    rates: LoopRates = LoopRates(),
    position: dict | None = None,
    velocity: dict | None = None,
    attitude: dict | None = None,
    rate: dict | None = None,
) -> CascadeBlocks:
    """Add the four loops and the allocator of the cascade to ``builder``.

    Nothing is connected yet: :func:`wire_cascade` does that. The two steps are
    apart so that a setpoint can come from a block that itself reads one of the
    loops, as a flight manager reads the commanded thrust.
    :func:`quadrotor_diagram` and :func:`~jaxterity.flight.quadrotor_system`
    are built with these two.

    Args
    ----
    builder : jaxonomy.DiagramBuilder
        Receives the blocks.
    airframe : Airframe
        The loops are computed for its mass, inertia and rotors.
    rates : LoopRates
        Loop rates, Hz.
    position, velocity, attitude, rate : dict or None
        Further arguments of :class:`PositionController`,
        :class:`VelocityController`, :class:`AttitudeController` and
        :class:`RateController` (gains, bounds, ``reset_input``, ``name``).

    Returns
    -------
    CascadeBlocks
        ``allocator.output_ports[0]`` is the command to the rotors (rad/s per
        rotor) and ``allocator.output_ports[1]`` its saturation flags.

    Frame
    -----
    world and body.

    Units
    -----
    SI.

    Examples
    --------
    >>> import jaxonomy
    >>> from jaxterity.flight import add_cascade, x500_airframe
    >>> cascade = add_cascade(jaxonomy.DiagramBuilder(), x500_airframe())
    >>> [p.name for p in cascade.allocator.output_ports]
    ['speed_command', 'saturation', 'yaw_share']
    """
    return CascadeBlocks(
        position=builder.add(
            PositionController(rate_hz=rates.position, **(position or {}))
        ),
        velocity=builder.add(
            VelocityController(
                airframe.mass, rate_hz=rates.velocity, **(velocity or {})
            )
        ),
        attitude=builder.add(
            AttitudeController(rate_hz=rates.attitude, **(attitude or {}))
        ),
        rate=builder.add(
            RateController(airframe.inertia, rate_hz=rates.rate, **(rate or {}))
        ),
        allocator=builder.add(ControlAllocator(airframe.rotors)),
    )


def wire_cascade(
    builder,
    cascade: CascadeBlocks,
    *,
    position_setpoint,
    yaw_setpoint,
    q,
    qd,
    rate_offset=None,
) -> None:
    """Connect a cascade's loops to each other, their setpoints and the state.

    Left for the caller: the command, ``cascade.allocator.output_ports[0]``, and
    where ``reset_input`` was asked for, the ``reset`` inputs
    (``cascade.velocity.input_ports[3]``, ``cascade.rate.input_ports[2]``).

    Args
    ----
    builder : jaxonomy.DiagramBuilder
        The one given to :func:`add_cascade`.
    cascade : CascadeBlocks
        From :func:`add_cascade`.
    position_setpoint : OutputPort
        World position to hold, ``(3,)``, m.
    yaw_setpoint : OutputPort
        Heading to hold, rad.
    q, qd : OutputPort
        The state to fly on, as a floating base's: ``q`` is position (m) and
        quaternion ``(w, x, y, z)``, ``qd`` velocity (world, m/s) and body rate
        (rad/s). The true state or an estimate.
    rate_offset : OutputPort or None
        A body rate added to the attitude loop's setpoint, ``(3,)``, rad/s,
        through an ``Adder`` named ``rate_setpoint_with_offset``.

    Frame
    -----
    world and body.

    Units
    -----
    SI.
    """
    rate_setpoint = cascade.attitude.output_ports[0]
    if rate_offset is not None:
        added = builder.add(Adder(2, name="rate_setpoint_with_offset"))
        builder.connect(rate_setpoint, added.input_ports[0])
        builder.connect(rate_offset, added.input_ports[1])
        rate_setpoint = added.output_ports[0]
    for source, destination in (
        (position_setpoint, cascade.position.input_ports[0]),
        (q, cascade.position.input_ports[1]),
        (cascade.position.output_ports[0], cascade.velocity.input_ports[0]),
        (qd, cascade.velocity.input_ports[1]),
        (yaw_setpoint, cascade.velocity.input_ports[2]),
        (cascade.velocity.output_ports[0], cascade.attitude.input_ports[0]),
        (q, cascade.attitude.input_ports[1]),
        (rate_setpoint, cascade.rate.input_ports[0]),
        (qd, cascade.rate.input_ports[1]),
        (cascade.velocity.output_ports[1], cascade.allocator.input_ports[0]),
        (cascade.rate.output_ports[0], cascade.allocator.input_ports[1]),
    ):
        builder.connect(source, destination)


def _add_cascade(builder, airframe, rates, position, velocity, attitude, rate):
    """:func:`add_cascade` under its earlier name and argument order."""
    return add_cascade(
        builder,
        airframe,
        rates=rates,
        position=position,
        velocity=velocity,
        attitude=attitude,
        rate=rate,
    )


#: :func:`wire_cascade` under its earlier name.
_wire_cascade = wire_cascade


def quadrotor_diagram(
    airframe: Airframe,
    *,
    position_setpoint,
    yaw_setpoint: float = 0.0,
    q0=None,
    qd0=None,
    w0=None,
    wind=(0.0, 0.0, 0.0),
    external_force=(0.0, 0.0, 0.0),
    rates: LoopRates = LoopRates(),
    position: dict | None = None,
    velocity: dict | None = None,
    attitude: dict | None = None,
    rate: dict | None = None,
) -> tuple[jaxonomy.Diagram, FlightBlocks]:
    """Close the cascade around an airframe, holding one position and heading.

    ``Constant`` setpoints → position, velocity, attitude and rate loops →
    allocation → rotor lag → rotor forces → the floating body, with the body's
    ``q`` and ``qd`` fed back to every loop (full state, no estimator).

    Args
    ----
    airframe : Airframe
        e.g. :func:`x500_airframe`.
    position_setpoint : array-like ``(3,)``
        World position to hold, m.
    yaw_setpoint : float
        Heading to hold, rad.
    q0, qd0 : array-like or None
        Initial ``[p, quat]`` and ``[v, ω]`` (default: level, at the origin, at
        rest).
    w0 : array-like or None
        Initial rotor speeds, rad/s (default: hovering).
    wind : array-like ``(3,)``
        Velocity of the air, world, m/s.
    external_force : array-like ``(3,)``
        A constant force on the centre of mass, world, N.
    rates : LoopRates
        Loop rates.
    position, velocity, attitude, rate : dict or None
        Further arguments of each controller block (gains, bounds).

    Returns
    -------
    (Diagram, FlightBlocks)
        The diagram exports ``q``, ``qd`` and ``rotor_speeds``, so it can sit in
        a larger one; the flight is also the ``body`` block's state ``[q, qd]``.
        Change a setpoint through its block's ``value`` parameter.

    Examples
    --------
    >>> from jaxterity.flight import quadrotor_diagram, x500_airframe
    >>> diagram, blocks = quadrotor_diagram(
    ...     x500_airframe(), position_setpoint=[1.0, 0.0, 0.0]
    ... )
    >>> blocks.rate.dt
    0.001
    """
    builder = jaxonomy.DiagramBuilder()
    q0 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] if q0 is None else q0
    qd0 = [0.0] * 6 if qd0 is None else qd0
    w0 = airframe.hover_speeds() if w0 is None else w0

    def constant(value, name):
        return builder.add(Constant(jnp.asarray(value, dtype=float), name=name))

    force_in = jnp.concatenate([jnp.asarray(external_force, dtype=float), jnp.zeros(3)])
    position_source = constant(position_setpoint, "position_setpoint")
    yaw_source = constant(yaw_setpoint, "yaw_setpoint")
    wind_source = constant(wind, "wind")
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
    blocks = FlightBlocks(
        position_setpoint=position_source,
        yaw_setpoint=yaw_source,
        wind=wind_source,
        disturbance=disturbance,
        position=cascade.position,
        velocity=cascade.velocity,
        attitude=cascade.attitude,
        rate=cascade.rate,
        allocator=cascade.allocator,
        drive=builder.add(
            RotorDrive(
                airframe.rotors.n_rotors,
                tau_up=airframe.tau_up,
                tau_down=airframe.tau_down,
                max_speed=airframe.rotors.max_speed,
                w0=w0,
            )
        ),
        force=builder.add(
            RotorForce(airframe.rotors, drag_coefficient=airframe.drag_coefficient)
        ),
        body=builder.add(RobotBlock(airframe.robot, q0, qd0)),
    )
    total = builder.add(Adder(2, name="total_force"))
    q, qd = blocks.body.output_ports

    wire_cascade(
        builder,
        cascade,
        position_setpoint=blocks.position_setpoint.output_ports[0],
        yaw_setpoint=blocks.yaw_setpoint.output_ports[0],
        q=q,
        qd=qd,
    )
    wires = [
        (blocks.allocator.output_ports[0], blocks.drive.input_ports[0]),
        (blocks.drive.output_ports[0], blocks.force.input_ports[0]),
        (q, blocks.force.input_ports[1]),
        (qd, blocks.force.input_ports[2]),
        (blocks.wind.output_ports[0], blocks.force.input_ports[3]),
        (blocks.force.output_ports[0], total.input_ports[0]),
        (blocks.disturbance.output_ports[0], total.input_ports[1]),
        (total.output_ports[0], blocks.body.input_ports[0]),
    ]
    for source, destination in wires:
        builder.connect(source, destination)
    builder.export_output(q, "q")
    builder.export_output(qd, "qd")
    builder.export_output(blocks.drive.output_ports[0], "rotor_speeds")
    return builder.build(name="quadrotor"), blocks


__all__ = [
    "Airframe",
    "x500_airframe",
    "LoopRates",
    "FlightBlocks",
    "quadrotor_diagram",
    "CascadeBlocks",
    "add_cascade",
    "wire_cascade",
]
