# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The cascade's control laws as pure functions, one per loop.

``jit``/``vmap``-able and differentiable in gains, states and setpoints; the
blocks of :mod:`jaxterity.flight.blocks` hold only their rates and integrators.

Conventions, those of a floating base here (ADR-018): world z points up, the
rotors push along body ``+z``, a quaternion is ``(w, x, y, z)`` from body to
world, velocities are world-frame and angular velocities body-frame.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..actuators.rotor import Allocation, Rotors, allocate, thrust_moment_matrix
from ..robot._rotation import quat_to_matrix
from ..robot.robot import _quat_mul

_E_Z = np.array([0.0, 0.0, 1.0])  # NumPy: no JAX array before x64 is set
_TINY = 1e-12


def _conjugate(quat):
    return quat * jnp.array([1.0, -1.0, -1.0, -1.0])


def _canonical(quat):
    """The same rotation with ``w >= 0``: the short way round."""
    return jnp.where(quat[0] < 0.0, -quat, quat)


def _unit(vector):
    return vector / jnp.sqrt(jnp.maximum(jnp.sum(vector**2), _TINY))


def _limit_horizontal(vector, horizontal_max, down_max, up_max):
    """``vector`` with its x-y part's length and its z part bounded."""
    norm = jnp.sqrt(jnp.maximum(jnp.sum(vector[:2] ** 2), _TINY))
    scale = jnp.minimum(1.0, horizontal_max / norm)
    return jnp.concatenate(
        [vector[:2] * scale, jnp.clip(vector[2:], -down_max, up_max)]
    )


def matrix_to_quat(rotation) -> jnp.ndarray:
    """The ``(w, x, y, z)`` quaternion, ``w >= 0``, of a rotation matrix.

    Shepperd's method, computing all four branches and taking the one whose
    denominator is largest, so it is well conditioned at every attitude and has
    no Python branch.
    """
    r = jnp.asarray(rotation)
    d0, d1, d2 = r[0, 0], r[1, 1], r[2, 2]
    a, b, c = r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]
    p, q, s = r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[1, 2] + r[2, 1]
    lead = jnp.stack(
        [1 + d0 + d1 + d2, 1 + d0 - d1 - d2, 1 - d0 + d1 - d2, 1 - d0 - d1 + d2]
    )
    twice = jnp.sqrt(jnp.maximum(lead, _TINY))  # 2·|largest component|
    rows = jnp.stack(
        [
            jnp.stack([lead[0], a, b, c]),
            jnp.stack([a, lead[1], p, q]),
            jnp.stack([b, p, lead[2], s]),
            jnp.stack([c, q, s, lead[3]]),
        ]
    )
    best = jnp.argmax(lead)
    return _canonical(rows[best] / (2.0 * twice[best]))


def velocity_setpoint(
    position_setpoint, position, *, kp, v_xy_max, v_up_max, v_down_max
) -> jnp.ndarray:
    """Position loop: ``kp ∘ (p_sp − p)``, with the speed bounded (m/s, world)."""
    wanted = jnp.asarray(kp) * (jnp.asarray(position_setpoint) - position)
    return _limit_horizontal(wanted, v_xy_max, v_down_max, v_up_max)


class VelocityLaw(NamedTuple):
    """What the velocity loop asks for, and its next integrator."""

    acceleration: jnp.ndarray  #: world acceleration asked for, bounded, m/s²
    integral: jnp.ndarray  #: integrator after this step, m/s²
    saturated: jnp.ndarray  #: bool: a bound acted on the acceleration


def velocity_law(
    velocity_setpoint,
    velocity,
    integral,
    derivative,
    *,
    kp,
    ki,
    kd,
    dt,
    integral_max,
    a_xy_max,
    a_up_max,
    a_down_max,
) -> VelocityLaw:
    """Velocity loop: PID on the velocity error, the D term on the measurement.

    ``derivative`` is the measured velocity's rate of change (m/s²). The
    integrator is bounded and holds still while the acceleration is bounded and
    the error would push it further.
    """
    error = jnp.asarray(velocity_setpoint) - velocity
    wanted = kp * error + integral - kd * jnp.asarray(derivative)
    bounded = _limit_horizontal(wanted, a_xy_max, a_down_max, a_up_max)
    clipped = jnp.abs(wanted - bounded) > 0.0
    winding = clipped & (error * wanted > 0.0)
    step = jnp.where(winding, 0.0, ki * error * dt)
    return VelocityLaw(
        bounded,
        jnp.clip(integral + step, -integral_max, integral_max),
        jnp.any(clipped),
    )


def attitude_and_thrust(
    acceleration, yaw, *, mass, gravity, tilt_max
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The attitude and collective thrust that give a world acceleration.

    The thrust axis points along ``a + g·ẑ``, tilted no further than
    ``tilt_max`` from vertical; the heading is ``yaw``. The thrust keeps the
    vertical part of the demand when the tilt bound acts.

    Args
    ----
    acceleration : Array ``(3,)``
        World acceleration wanted, m/s².
    yaw : float
        Heading of body ``+x`` about world ``+z``, rad.
    mass : float
        kg. gravity : float, m/s². tilt_max : float, rad, below π/2.

    Returns
    -------
    (Array ``(4,)``, Array)
        Attitude quaternion (body to world) and thrust along body ``+z``, N.
    """
    force = jnp.asarray(acceleration) + gravity * _E_Z
    direction = _unit(force)
    horizontal = jnp.sqrt(jnp.maximum(jnp.sum(direction[:2] ** 2), _TINY))
    over = jnp.arctan2(horizontal, direction[2]) > tilt_max
    limited = jnp.concatenate(
        [
            direction[:2] / horizontal * jnp.sin(tilt_max),
            jnp.cos(tilt_max) * jnp.ones(1),
        ]
    )
    z_body = jnp.where(over, limited, direction)
    # The heading fixes body x in the plane across y_c (PX4's construction).
    y_c = jnp.stack([-jnp.sin(yaw), jnp.cos(yaw), jnp.zeros(())])
    x_body = _unit(jnp.cross(y_c, z_body))
    y_body = jnp.cross(z_body, x_body)
    quat = matrix_to_quat(jnp.stack([x_body, y_body, z_body], axis=1))
    return quat, mass * force[2] / z_body[2]


def attitude_rate_setpoint(
    attitude_setpoint, attitude, *, kp, yaw_weight, rate_max
) -> jnp.ndarray:
    """Attitude loop: body-rate setpoint from the quaternion error, tilt first.

    The error is split (Brescianini, Hehn and D'Andrea, *Nonlinear quadrocopter
    attitude control*, ETH Zurich, 2013) into the shortest rotation that brings
    the thrust axis onto its setpoint and the remaining turn about that axis,
    which is weighted by ``yaw_weight``; the rate is
    ``kp ∘ 2·vec(q_error)``, taking ``q_error`` with ``w >= 0`` so the turn is
    the short way. The yaw gain is divided by ``yaw_weight``, so ``kp[2]`` is
    the effective gain on a small yaw error. No Euler angle appears.

    Args
    ----
    attitude_setpoint, attitude : Array ``(4,)``
        Quaternions ``(w, x, y, z)``, body to world.
    kp : Array ``(3,)``
        Gains about body x, y, z, 1/s.
    yaw_weight : float
        In ``(0, 1]``; the share of the yaw error acted on together with tilt.
    rate_max : Array ``(3,)``
        Bound on each rate, rad/s.

    Returns
    -------
    Array ``(3,)``
        Body-rate setpoint, rad/s.
    """
    q = _unit(jnp.asarray(attitude))
    q_sp = _unit(jnp.asarray(attitude_setpoint))
    z_now = quat_to_matrix(q)[:, 2]
    z_want = quat_to_matrix(q_sp)[:, 2]
    along = 1.0 + jnp.dot(z_now, z_want)
    # The shortest rotation taking one thrust axis onto the other, in the world.
    arc = _unit(jnp.concatenate([along[None], jnp.cross(z_now, z_want)]))
    # Exactly opposite axes have no shortest rotation: act on the whole error.
    tilt_only = jnp.where(along < 1e-6, q_sp, _quat_mul(arc, q))
    twist = _canonical(_quat_mul(_conjugate(tilt_only), q_sp))
    half = yaw_weight * jnp.arctan2(twist[3], twist[0])
    weighted = jnp.stack([jnp.cos(half), 0.0 * half, 0.0 * half, jnp.sin(half)])
    target = _quat_mul(tilt_only, weighted)
    error = _canonical(_quat_mul(_conjugate(q), target))[1:]
    gains = jnp.asarray(kp) * jnp.stack([1.0, 1.0, 1.0 / yaw_weight])
    return jnp.clip(2.0 * gains * error, -jnp.asarray(rate_max), jnp.asarray(rate_max))


class RateLaw(NamedTuple):
    """The body moment the rate loop asks for, and its next integrator."""

    moment: jnp.ndarray  #: body moment, N·m
    integral: jnp.ndarray  #: integrator after this step, rad/s²
    saturated: jnp.ndarray  #: bool: a bound acted on the angular acceleration


def rate_law(
    rate_setpoint,
    rate,
    integral,
    derivative,
    *,
    kp,
    ki,
    kd,
    dt,
    integral_max,
    alpha_max,
    inertia,
) -> RateLaw:
    """Rate loop: PID giving an angular acceleration, then the moment it takes.

    ``α = kp ∘ e + I − kd ∘ dω/dt``, bounded by ``alpha_max``, and
    ``M = J α + ω × J ω``. Gains are therefore in 1/s, whatever the airframe's
    inertia ``J`` (principal moments). The integrator is bounded and holds still
    on an axis whose acceleration is bounded and whose error would push it
    further.
    """
    omega = jnp.asarray(rate)
    error = jnp.asarray(rate_setpoint) - omega
    wanted = (
        jnp.asarray(kp) * error + integral - jnp.asarray(kd) * jnp.asarray(derivative)
    )
    limit = jnp.asarray(alpha_max)
    alpha = jnp.clip(wanted, -limit, limit)
    clipped = jnp.abs(wanted - alpha) > 0.0
    step = jnp.where(
        clipped & (error * wanted > 0.0), 0.0, jnp.asarray(ki) * error * dt
    )
    inertia = jnp.asarray(inertia)
    moment = inertia * alpha + jnp.cross(omega, inertia * omega)
    return RateLaw(
        moment,
        jnp.clip(integral + step, -integral_max, integral_max),
        jnp.any(clipped),
    )


def allocate_yaw_last(rotors: Rotors, thrust, moment) -> tuple[Allocation, jnp.ndarray]:
    """:func:`~jaxterity.actuators.allocate`, giving up yaw before anything else.

    Yaw moment comes from the rotors' reaction torque, which has far less
    authority than the arms give roll and pitch. The yaw demand is scaled by the
    largest ``s`` in ``[0, 1]`` that keeps every rotor inside its bounds, then
    the result is allocated; what is still outside is clipped and flagged.

    Returns
    -------
    (Allocation, Array)
        The allocation and ``s``, which is 1 when the whole yaw demand was kept.
    """
    matrix = thrust_moment_matrix(rotors)
    inverse = jnp.linalg.pinv(matrix)
    moment = jnp.asarray(moment)
    without = inverse @ jnp.stack([thrust, moment[0], moment[1], 0.0])
    yaw = inverse[:, 3] * moment[2]
    upper = jnp.broadcast_to(rotors.max_speed, without.shape) ** 2
    divisor = jnp.where(yaw == 0.0, 1.0, yaw)
    room = jnp.where(
        yaw > 0.0,
        (upper - without) / divisor,
        jnp.where(yaw < 0.0, -without / divisor, jnp.inf),
    )
    share = jnp.clip(jnp.min(room), 0.0, 1.0)
    # A hair inside the bound: the rotor the share was sized by must not read as
    # saturated through rounding.
    share = jnp.where(share < 1.0, share * (1.0 - 1e-9), share)
    out = allocate(rotors, thrust, moment * jnp.stack([1.0, 1.0, share]))
    return out, share


__all__ = [
    "matrix_to_quat",
    "velocity_setpoint",
    "VelocityLaw",
    "velocity_law",
    "attitude_and_thrust",
    "attitude_rate_setpoint",
    "RateLaw",
    "rate_law",
    "allocate_yaw_last",
]
