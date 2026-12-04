# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The X500 quadrotor — a floating rigid body driven by four rotor speeds.

The shared zoo harness (``test_zoo.py``) covers the free-fall golden. This file
covers the rotor model: the inertial values against the per-link numbers they are
composed from, hover, free fall, the rotor path against the lumped wrench of the
same speeds, drag in wind, a hover golden and the documented PX4 conversion.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.actuators import rotor_wrench
from jaxterity.errors import ZooError
from jaxterity.robot import JointType
from jaxterity.robot.mjcf import _quat_to_matrix
from jaxterity.testing import tolerances as tol

pytest.importorskip("mujoco")

_REGEN = bool(os.environ.get("JAXTERITY_REGEN_GOLDEN"))
_G = 9.81

# PX4-gazebo-models ``models/x500_base/model.sdf``: the airframe link and the four
# rotor links (mass, diagonal inertia, hub position in forward-left-up axes), and
# the motor model of ``models/x500/model.sdf``.
_BASE = (2.0, (0.02166666666666667, 0.02166666666666667, 0.04000000000000001))
_ROTOR = (
    0.016076923076923075,
    (3.8464910483993325e-07, 2.6115851691700804e-05, 2.649858234714004e-05),
)
_HUBS = np.array(
    [
        [0.174, -0.174, 0.06],
        [-0.174, 0.174, 0.06],
        [0.174, 0.174, 0.06],
        [-0.174, -0.174, 0.06],
    ]
)
_K_F = 8.54858e-06
_MOMENT_CONSTANT = 0.016
_DRAG = 8.06428e-05

# state = [x y z, quat(w,x,y,z), v(3), ω(3)]; level, 1 m up, at rest.
_LEVEL = jnp.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def _composed():
    """Mass, centre of mass and inertia of the five links as one rigid body. A
    spinning rotor is taken at its azimuth-averaged inertia."""
    mr, ir = _ROTOR
    mass = _BASE[0] + 4 * mr
    com = mr * _HUBS.sum(axis=0) / mass
    averaged = np.diag([(ir[0] + ir[1]) / 2, (ir[0] + ir[1]) / 2, ir[2]])
    parts = [(_BASE[0], np.diag(_BASE[1]), np.zeros(3))]
    parts += [(mr, averaged, hub) for hub in _HUBS]
    inertia = sum(
        i + m * ((r - com) @ (r - com) * np.eye(3) - np.outer(r - com, r - com))
        for m, i, r in parts
    )
    return mass, com, inertia


def _random_states(n: int, seed: int = 0) -> jnp.ndarray:
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    p = jax.random.uniform(keys[0], (n, 3), minval=-5.0, maxval=5.0)
    quat = jax.random.normal(keys[1], (n, 4))
    quat = quat / jnp.linalg.norm(quat, axis=1, keepdims=True)
    v = jax.random.uniform(keys[2], (n, 3), minval=-5.0, maxval=5.0)
    w = jax.random.uniform(keys[3], (n, 3), minval=-3.0, maxval=3.0)
    return jnp.concatenate([p, quat, v, w], axis=1)


def _speeds(n: int, seed: int = 1) -> jnp.ndarray:
    return jax.random.uniform(
        jax.random.PRNGKey(seed), (n, 4), minval=100.0, maxval=900.0
    )


def _rk4(f, state, dt, n):
    def step(s, _):
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        return s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), None

    return jax.jit(lambda s: jax.lax.scan(step, s, None, length=n)[0])(state)


def test_topology_is_a_single_floating_body():
    robot = zoo.load("x500")
    assert [link.name for link in robot.links] == ["x500"]
    assert [j.joint_type for j in robot.joints] == [JointType.FLOATING]
    _, sysm = robot.to_diagram(
        q0=[0, 0, 0, 1, 0, 0, 0], qd0=[0] * 6, return_system=True
    )
    assert (sysm._nq, sysm._nv) == (7, 6)


def test_inertials_are_the_sum_of_the_source_links():
    mass, com, inertia = _composed()
    link = zoo.load("x500").links[0]
    assert zoo.x500.MASS == pytest.approx(mass, rel=1e-15)
    assert float(link.mass) == pytest.approx(mass, rel=1e-15)
    np.testing.assert_allclose(np.asarray(link.inertia), inertia, atol=1e-15)
    np.testing.assert_allclose(zoo.x500.INERTIA, np.diag(inertia), rtol=1e-14)
    # The body's origin is the composed centre of mass.
    np.testing.assert_allclose(np.asarray(link.com), 0.0, atol=0)
    np.testing.assert_allclose(
        np.asarray(zoo.x500.rotors().position), _HUBS - com, atol=1e-15
    )


def test_rotors_carry_the_source_motor_model():
    """Index 0..3 is PX4 motor 1..4 and the source's ``rotor_0..3``; the first
    two turn counter-clockwise."""
    rotors = zoo.x500.rotors()
    assert rotors.spin == (1, 1, -1, -1)
    assert float(rotors.k_f) == _K_F
    assert float(rotors.k_m) == pytest.approx(_MOMENT_CONSTANT * _K_F, rel=1e-15)
    assert float(rotors.max_speed) == 1000.0
    assert zoo.x500.DRAG_COEFFICIENT == _DRAG
    drive = zoo.x500.rotor_drive()
    assert float(drive.tau_up) == 0.0125
    assert float(drive.tau_down) == 0.025
    assert float(drive.max_speed) == 1000.0


def test_hover_rotor_speeds_cancel_gravity():
    f = zoo.x500.rotor_dynamics()
    speeds = zoo.x500.hover_rotor_speeds()
    assert speeds.shape == (4,) and float(speeds.max()) < 1000.0
    accel = np.asarray(f(_LEVEL, speeds)[7:13])
    np.testing.assert_allclose(accel, 0.0, atol=1e-9)


def test_stopped_rotors_are_free_fall():
    """No thrust and no spin: no drag either, whatever the air is doing."""
    f = zoo.x500.rotor_dynamics()
    state = _LEVEL.at[7:10].set(jnp.array([2.0, -1.0, 0.5]))
    accel = np.asarray(f(state, jnp.zeros(4), jnp.array([5.0, 3.0, 0.0]))[7:13])
    np.testing.assert_allclose(accel, [0.0, 0.0, -_G, 0.0, 0.0, 0.0], atol=1e-12)


def test_rotor_path_equals_the_lumped_wrench_of_the_same_speeds():
    rotors = zoo.x500.rotors()
    lumped = zoo.x500.thrust_dynamics()
    wrench = jax.vmap(lambda s: rotor_wrench(rotors, s))
    states, speeds = _random_states(32), _speeds(32)
    u = wrench(speeds)[:, 2:]
    without_drag = zoo.x500.rotor_dynamics(drag_coefficient=0.0)
    np.testing.assert_allclose(
        np.asarray(jax.vmap(without_drag)(states, speeds)),
        np.asarray(jax.vmap(lumped)(states, u)),
        atol=1e-9,
    )
    # With drag, the two agree where there is no airspeed and no body rate.
    quiet = states.at[:, 7:].set(0.0)
    np.testing.assert_allclose(
        np.asarray(jax.vmap(zoo.x500.rotor_dynamics())(quiet, speeds)),
        np.asarray(jax.vmap(lumped)(quiet, u)),
        atol=1e-9,
    )


def test_wind_pushes_downwind_through_the_rotor_drag():
    """At hover in a 3 m/s wind: ``c·Σω·w`` downwind, and since the hubs sit
    above the centre of mass the same force tips the vehicle."""
    f = zoo.x500.rotor_dynamics()
    speeds = zoo.x500.hover_rotor_speeds()
    wind = jnp.array([3.0, 0.0, 0.0])
    accel = np.asarray(f(_LEVEL, speeds, wind)[7:13])
    force = _DRAG * float(speeds.sum()) * 3.0
    _, com, inertia = _composed()
    assert accel[0] == pytest.approx(force / zoo.x500.MASS, rel=1e-9)
    assert accel[4] == pytest.approx((0.06 - com[2]) * force / inertia[1, 1], rel=1e-9)
    np.testing.assert_allclose(accel[[1, 2, 3, 5]], 0.0, atol=1e-9)
    # Flying at the wind's velocity there is no airspeed and no drag.
    drifting = _LEVEL.at[7:10].set(wind)
    np.testing.assert_allclose(
        np.asarray(f(drifting, speeds, wind)[7:13]), 0.0, atol=1e-9
    )


def test_wind_defaults_to_still_air():
    f = zoo.x500.rotor_dynamics()
    state, speeds = _random_states(1)[0], _speeds(1)[0]
    np.testing.assert_array_equal(
        np.asarray(f(state, speeds)), np.asarray(f(state, speeds, jnp.zeros(3)))
    )


def test_rotor_dynamics_is_jit_and_vmap_safe():
    f = zoo.x500.rotor_dynamics()
    states, speeds = _random_states(16), _speeds(16)
    winds = jax.random.normal(jax.random.PRNGKey(2), (16, 3))
    out = jax.jit(jax.vmap(f))(states, speeds, winds)
    assert out.shape == (16, 13) and np.all(np.isfinite(np.asarray(out)))
    for i in (0, 11):
        np.testing.assert_allclose(
            np.asarray(out[i]),
            np.asarray(f(states[i], speeds[i], winds[i])),
            atol=1e-9,
        )


def test_hover_speeds_hold_still_air_and_drift_in_wind_as_recorded():
    """0.5 s of fixed hover speeds: still air leaves the vehicle where it was; in
    a steady wind it drifts and tips, which the committed golden records."""
    f = zoo.x500.rotor_dynamics()
    speeds = zoo.x500.hover_rotor_speeds()
    still = _rk4(lambda s: f(s, speeds), _LEVEL, 0.002, 250)
    np.testing.assert_allclose(np.asarray(still), np.asarray(_LEVEL), atol=1e-9)

    wind = jnp.array([3.0, -2.0, 0.0])
    out = np.asarray(_rk4(lambda s: f(s, speeds, wind), _LEVEL, 0.002, 250))
    assert out[0] > 1e-3 and out[1] < -1e-3  # downwind
    path = zoo.x500.MJCF_PATH.with_name("golden_hover.npz")
    if _REGEN:
        np.savez(path, final_state=out)
        pytest.skip("regenerated the hover golden")
    golden = np.load(path)["final_state"]
    dt = str(out.dtype)
    for part, quantity in (
        (slice(0, 7), "joint_position"),
        (slice(7, 13), "joint_velocity"),
    ):
        np.testing.assert_allclose(
            out[part],
            golden[part],
            atol=tol.atol(quantity, "rk4", dt),
            rtol=tol.rtol(quantity, "rk4", dt),
        )


def test_the_documented_px4_conversion_is_a_half_turn_about_x():
    """The README maps world north-west-up / body forward-left-up to PX4's
    north-east-down / forward-right-down by negating y and z, and the quaternion
    ``(w, x, y, z)`` to ``(w, x, -y, -z)``: check the quaternion rule."""
    flip = np.diag([1.0, -1.0, -1.0])
    for state in np.asarray(_random_states(8)):
        quat = state[3:7]
        px4 = quat * np.array([1.0, 1.0, -1.0, -1.0])
        np.testing.assert_allclose(
            _quat_to_matrix(px4), flip @ _quat_to_matrix(quat) @ flip, atol=1e-14
        )


def test_x500_is_registered_and_uncalibrated():
    assert "x500" in zoo.available()
    with pytest.raises(ZooError, match="no calibrated.json"):
        zoo.calibrated("x500")
