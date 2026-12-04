# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""X500-class quadrotor: a 2.06 kg PX4 development airframe with four rotors.

The class of the Holybro X500 V2 kit (about 500 mm wheelbase, flown with PX4).
Source: PX4/PX4-gazebo-models ``models/x500_base`` and ``models/x500``,
BSD-3-Clause (the vendored ``LICENSE`` in this directory; ``AGENTS/LIBRARIES.md``).
Every number is the simulation model's nominal value: nothing here was measured
on a vehicle or fitted to a flight.

One rigid body on a ``FLOATING`` base (``nq == 7``, ``nv == 6``) whose origin is
the centre of mass. Body axes are x forward, y left, z up, as the Crazyflie
entry's; world axes are read as north, west, up. This directory's ``README.md``
gives the conversion to PX4's forward-right-down and north-east-down.

The input of :func:`rotor_dynamics` is the four shaft speeds in rad/s, numbered
and turning as PX4's "Quadrotor X" (motors 1..4: front-right, rear-left,
front-left, rear-right; the first two counter-clockwise). Per rotor ``T = k_f ω²``
and ``Q = k_m ω²``, with a linear rotor drag against the air velocity, in which
the wind enters. :func:`rotor_drive` is the first-order speed lag, a block of its
own. Not modelled: inflow, ground effect, blade flapping, the rolling moment of
the discs, rotor gyroscopics, the battery, and a motor's idle speed.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from typing import TYPE_CHECKING

import jax.numpy as jnp

from ...robot import (
    Frame,
    FramedQuantity,
    Joint,
    JointLimits,
    JointType,
    Position,
    Robot,
    Transform,
    from_mjcf,
)
from ...robot._rotation import quat_to_matrix

if TYPE_CHECKING:  # the rotor layer is an engine block's module: see rotors()
    from ...actuators import RotorDrive, Rotors
    from ...flight.propulsion import PackSpec, PropulsionSpec

#: Vendored mesh-free MJCF. ``URDF_PATH`` aliases it so the generic zoo
#: machinery (golden-path lookup) works unchanged for this MJCF-sourced robot.
MJCF_PATH = pathlib.Path(__file__).with_name("x500.xml")
URDF_PATH = MJCF_PATH
SOURCE = "https://github.com/PX4/PX4-gazebo-models (models/x500_base, models/x500)"
LICENSE = "BSD-3-Clause"

#: The single rigid body of the model (the welded root after import).
_ROOT_LINK = "x500"
#: Standard gravity [m/s²] used by the default MJX model.
_G = 9.81

# The source's links: the airframe, and four rotors at (±0.174, ±0.174, 0.06) m
# from the airframe link's origin.
_AIRFRAME_MASS = 2.0
_ROTOR_MASS = 0.016076923076923075
_ARM_XY = 0.174
_ROTOR_Z = 0.06

#: Total mass [kg]: the airframe link and four rotor links.
MASS = _AIRFRAME_MASS + 4.0 * _ROTOR_MASS
#: Principal moments of inertia about the centre of mass [kg·m²], body x, y, z.
#: The vendored ``<inertial>``: the five links composed, each rotor at its
#: azimuth-averaged inertia.
INERTIA = (0.0238909430827317, 0.0238909430827317, 0.043999953714003955)
#: Hub distance from the centre in the rotor plane [m] (half the wheelbase).
ARM_LENGTH = _ARM_XY * math.sqrt(2.0)
#: Height of the rotor hubs above the centre of mass [m].
HUB_HEIGHT = _ROTOR_Z - 4.0 * _ROTOR_MASS * _ROTOR_Z / MASS
#: Thrust coefficient [N·s²/rad²] (the source's ``motorConstant``).
K_F = 8.54858e-06
#: Reaction-torque coefficient [N·m·s²/rad²]: ``momentConstant`` (0.016 m) × k_f.
K_M = 0.016 * K_F
#: Highest shaft speed [rad/s] (``maxRotVelocity``).
MAX_SPEED = 1000.0
#: Speed-lag time constants spinning up and down [s].
TAU_UP = 0.0125
TAU_DOWN = 0.025
#: Rotor-drag coefficient [N per (rad/s) per (m/s)] (``rotorDragCoefficient``).
DRAG_COEFFICIENT = 8.06428e-05
#: Propeller diameter assumed by :func:`propulsion` [m] (10 inch). The source
#: model gives rotor coefficients, not a propeller.
PROP_DIAMETER = 0.254


def _with_floating_base(robot: Robot) -> Robot:
    """Attach a 6-DoF :class:`JointType.FLOATING` base (world → x500), ADR-018."""
    free = Joint(
        name="floating_base",
        joint_type=JointType.FLOATING,
        parent_link="world",
        child_link=_ROOT_LINK,
        axis=FramedQuantity(Position(jnp.array([0.0, 0.0, 1.0])), Frame("world")),
        limits=JointLimits(lower=-1.0, upper=1.0, effort=1.0, velocity=1.0),
        origin=Transform.identity(Frame("world")),
        damping=jnp.asarray(0.0),
        friction=jnp.asarray(0.0),
    )
    return dataclasses.replace(robot, joints=(free,) + robot.joints)


def load() -> Robot:
    """Load the (uncalibrated) X500-class quadrotor on its floating base.

    Returns
    -------
    Robot
        A single rigid body, origin at the centre of mass, on a ``FLOATING``
        joint (``nq == 7``: position and unit quaternion; ``nv == 6``).

    Examples
    --------
    >>> from jaxterity import zoo
    >>> drone = zoo.load("x500")
    >>> f = zoo.x500.rotor_dynamics()          # f(state, rotor_speeds, wind)
    >>> speeds = zoo.x500.hover_rotor_speeds()  # four rad/s
    """
    return _with_floating_base(from_mjcf(MJCF_PATH))


def rotors() -> Rotors:
    """The four rotors: PX4 "Quadrotor X" numbering in forward-left-up axes."""
    from ...actuators import quad_x

    return quad_x(
        arm_length=ARM_LENGTH,
        k_f=K_F,
        k_m=K_M,
        max_speed=MAX_SPEED,
        height=HUB_HEIGHT,
    )


def rotor_drive(*, w0=None, name: str = "rotor_drive") -> RotorDrive:
    """The motors as a diagram block: speed commands in, shaft speeds out.

    Args
    ----
    w0 : array-like ``(4,)`` or None
        Initial shaft speeds, rad/s (default: at rest).
    name : str
        Block name.
    """
    from ...actuators import RotorDrive

    return RotorDrive(
        4,
        tau_up=TAU_UP,
        tau_down=TAU_DOWN,
        max_speed=MAX_SPEED,
        w0=w0,
        name=name,
    )


def propulsion() -> PropulsionSpec:
    """One motor and propeller of the electric propulsion model.

    A propeller of :data:`PROP_DIAMETER` whose static coefficients reproduce
    :data:`K_F` and :data:`K_M` at sea-level density, on a 920 rpm/V motor of
    142 mΩ (the maker's figures for a T-Motor MN2212 V2.0 KV920, as Jaxonomy's
    propulsion example quotes them). The shaft inertia and the supply
    resistance are illustrative. None of it was measured on this airframe.

    Frame
    -----
    shaft.

    Units
    -----
    SI.
    """
    from ...flight.propulsion import PropulsionSpec

    return PropulsionSpec.for_rotor_constants(
        K_F,
        K_M,
        diameter=PROP_DIAMETER,
        motor_resistance=0.142,
        motor_constant=60.0 / (2.0 * math.pi * 920.0),
        inertia=3.5e-5,
        supply_resistance=0.02,
    )


def battery() -> PackSpec:
    """An illustrative four-cell, 5 A·h pack: not a product's data.

    Frame
    -----
    pack terminals.

    Units
    -----
    A·h, V, ohm, F.
    """
    from ...flight.propulsion import PackSpec

    cell = (3.2, 3.6, 3.7, 3.8, 3.97, 4.2)
    return PackSpec(
        capacity=5.0,
        soc_points=(0.0, 0.1, 0.2, 0.5, 0.8, 1.0),
        voltage_points=tuple(4.0 * v for v in cell),
        resistance=0.015,
        polarisation_resistance=0.02,
        polarisation_capacitance=500.0,
    )


def hover_thrust() -> float:
    """Collective thrust [N] that exactly cancels gravity: ``MASS · g``."""
    return MASS * _G


def hover_rotor_speeds() -> jnp.ndarray:
    """The four shaft speeds [rad/s] of a level hover: ``√(m g / 4 k_f)`` each."""
    return jnp.full(4, math.sqrt(hover_thrust() / (4.0 * K_F)))


def hover_control() -> jnp.ndarray:
    """The wrench ``[thrust, Mx, My, Mz]`` of a level hover."""
    return jnp.array([hover_thrust(), 0.0, 0.0, 0.0])


def rotor_dynamics(*, drag_coefficient: float | None = None):
    """The quadrotor driven by its rotor speeds, ``f(state, rotor_speeds, wind)``.

    Composes :meth:`Robot.functional_dynamics` with
    :func:`jaxterity.actuators.rotor_generalized_force`, so it is ``jit`` and
    ``vmap``-able. The speeds are what the shafts turn at: no lag and no bound is
    applied here.

    Args
    ----
    drag_coefficient : float, optional
        Rotor-drag coefficient; default :data:`DRAG_COEFFICIENT`, 0 for none.

    Returns
    -------
    Callable
        ``f(state, rotor_speeds, wind=None) -> dstate``. ``state`` is
        ``[p(3), quat wxyz(4), v_world(3), ω_body(3)]``, ``rotor_speeds`` the
        four shaft speeds [rad/s], ``wind`` the velocity of the air in world
        axes [m/s], zero when omitted. ``dstate`` is the derivative of ``state``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from jaxterity import zoo
    >>> f = zoo.x500.rotor_dynamics()
    >>> level = jnp.zeros(13).at[3].set(1.0)
    >>> dstate = f(level, zoo.x500.hover_rotor_speeds())
    >>> bool(jnp.abs(dstate[7:]).max() < 1e-9)
    True
    """
    from ...actuators import rotor_generalized_force

    airframe = rotors()
    coefficient = DRAG_COEFFICIENT if drag_coefficient is None else drag_coefficient
    base = load().functional_dynamics()

    def f(state: jnp.ndarray, rotor_speeds: jnp.ndarray, wind=None) -> jnp.ndarray:
        force = rotor_generalized_force(
            airframe,
            rotor_speeds,
            state[:7],
            state[7:],
            wind=wind,
            drag_coefficient=coefficient,
        )
        return base(state, force)

    return f


def control_to_generalized_force(state: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
    """Map a body wrench ``u = [thrust, Mx, My, Mz]`` to the base generalized force.

    Thrust acts along body ``+z`` and is rotated into the world frame; the
    moments stay in the body frame, which is the free joint's rotational
    coordinate. The lumped counterpart of :func:`rotor_dynamics`, without drag.
    """
    thrust_world = u[0] * quat_to_matrix(state[3:7])[:, 2]
    return jnp.concatenate([thrust_world, u[1:4]])


def thrust_dynamics():
    """The quadrotor driven by a body wrench, ``f(state, u)``, ``jit``/``vmap``-able.

    ``u = [thrust (N), Mx, My, Mz (N·m)]``, as the Crazyflie entry takes it. It
    applies no rotor bounds and no drag.
    """
    base = load().functional_dynamics()

    def f(state: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
        return base(state, control_to_generalized_force(state, u))

    return f


__all__ = [
    "load",
    "rotors",
    "rotor_drive",
    "rotor_dynamics",
    "propulsion",
    "battery",
    "hover_rotor_speeds",
    "hover_thrust",
    "hover_control",
    "thrust_dynamics",
    "control_to_generalized_force",
    "MASS",
    "INERTIA",
    "ARM_LENGTH",
    "HUB_HEIGHT",
    "K_F",
    "K_M",
    "MAX_SPEED",
    "TAU_UP",
    "TAU_DOWN",
    "DRAG_COEFFICIENT",
    "PROP_DIAMETER",
    "MJCF_PATH",
    "URDF_PATH",
    "SOURCE",
    "LICENSE",
]
