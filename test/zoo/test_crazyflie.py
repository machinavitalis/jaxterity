# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Crazyflie nano-quadrotor — floating base + thrust/moment wrench.

The shared zoo harness (``test_zoo.py``) covers the free-fall golden. This file
covers what makes it a *quadrotor*: the body thrust+moment wrench model. The
control input is the physical wrench ``u = [thrust, Mx, My, Mz]``; the headline
checks are that hover thrust cancels gravity and that tilting the body tilts the
thrust vector (the attitude → world-force coupling), with the quaternion config
map (ADR-018) staying consistent on a free body.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.actuators import rotor_wrench
from jaxterity.robot import JointType

pytest.importorskip("mujoco")

# state = [x y z, quat(w,x,y,z), v(3), ω(3)]; level hover at z = 0.1, at rest.
_LEVEL = jnp.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_topology_is_a_single_floating_body():
    """One free body: a FLOATING base over the single cf2 link (nq 7, nv 6)."""
    robot = zoo.load("crazyflie")
    assert len(robot.links) == 1
    assert [j.joint_type for j in robot.joints] == [JointType.FLOATING]
    _, sysm = robot.to_diagram(
        q0=[0, 0, 0, 1, 0, 0, 0], qd0=[0] * 6, return_system=True
    )
    assert (sysm._nq, sysm._nv) == (7, 6)


def test_hover_thrust_cancels_gravity():
    """At ``u = [m·g, 0, 0, 0]`` the vehicle's acceleration is ~zero."""
    f = zoo.crazyflie.thrust_dynamics()
    dstate = f(_LEVEL, zoo.crazyflie.hover_control())
    accel = np.asarray(dstate[7:13])  # [a_world(3), α_body(3)]
    assert np.allclose(accel, 0.0, atol=1e-5), accel


def test_zero_thrust_is_free_fall():
    """No thrust ⇒ pure ½·g·t² drop, no spurious lateral/angular accel."""
    f = zoo.crazyflie.thrust_dynamics()
    accel = np.asarray(f(_LEVEL, jnp.zeros(4))[7:13])
    assert accel[2] == pytest.approx(-9.81, rel=1e-3)
    assert np.allclose(np.delete(accel, 2), 0.0, atol=1e-6)


def test_thrust_tilts_with_attitude():
    """Thrust acts along body +z: pitching the body produces lateral force.

    With the body pitched about +y by θ, hover-magnitude collective thrust has a
    world-x component ``m·g·sin θ`` and a reduced world-z component ``m·g·cos θ``
    — the coupling a position controller relies on. Verifies the quaternion →
    world-frame rotation in ``control_to_generalized_force``.
    """
    theta = 0.3  # rad, pitch about +y
    quat = jnp.array([jnp.cos(theta / 2), 0.0, jnp.sin(theta / 2), 0.0])
    state = _LEVEL.at[3:7].set(quat)
    f = zoo.crazyflie.thrust_dynamics()
    accel = np.asarray(f(state, zoo.crazyflie.hover_control())[7:13])
    # a = (thrust/m)·ẑ_body − g·ẑ_world; thrust/m = g, so a = g·(ẑ_body − ẑ_world).
    g = 9.81
    assert accel[0] == pytest.approx(g * np.sin(theta), rel=2e-3)  # forward
    assert accel[2] == pytest.approx(g * (np.cos(theta) - 1.0), rel=2e-3)  # sinks


def test_thrust_dynamics_is_jit_and_vmap_safe():
    """The control env is a pure function: jit + vmap over a batch of states."""
    f = zoo.crazyflie.thrust_dynamics()
    states = jnp.broadcast_to(_LEVEL, (8, 13))
    us = jnp.broadcast_to(zoo.crazyflie.hover_control(), (8, 4))
    out = jax.jit(jax.vmap(f))(states, us)
    assert out.shape == (8, 13)
    assert np.all(np.isfinite(np.asarray(out)))


def test_hover_holds_altitude_in_closed_loop():
    """Integrated over 0.5 s, hover thrust keeps the vehicle within ~1 mm of z0.

    End-to-end check that the wrench model + quaternion integration produce a
    genuine equilibrium, not just an instantaneous zero acceleration.
    """
    f = zoo.crazyflie.thrust_dynamics()
    u = zoo.crazyflie.hover_control()
    dt, n = 0.005, 100
    state = _LEVEL

    def rk4(s):
        k1 = f(s, u)
        k2 = f(s + 0.5 * dt * k1, u)
        k3 = f(s + 0.5 * dt * k2, u)
        k4 = f(s + dt * k3, u)
        return s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    step = jax.jit(rk4)
    for _ in range(n):
        state = step(state)
    z = float(state[2])
    assert abs(z - 0.1) < 1e-3, z
    assert abs(float(jnp.linalg.norm(state[3:7])) - 1.0) < 1e-6


# --- four rotors ------------------------------------------------------------
# gym-pybullet-drones' ``cf2x.urdf`` and ``BaseAviary``: coefficients per RPM²,
# propellers 0..3 front-right, rear-right, rear-left, front-left.

_KF_RPM, _KM_RPM = 3.16e-10, 7.94e-12
_PROPS = np.array([[0.028, -0.028], [-0.028, -0.028], [-0.028, 0.028], [0.028, 0.028]])
#: This entry's index (PX4's motor order) of each source propeller.
_OURS_OF_PROP = [0, 3, 1, 2]


def test_rotor_wrench_is_the_source_models_for_the_same_rpm():
    rpm = np.array([14000.0, 15500.0, 13000.0, 16000.0])  # source's prop order
    thrust, torque = _KF_RPM * rpm**2, _KM_RPM * rpm**2
    want = np.array(
        [
            0.0,
            0.0,
            thrust.sum(),
            np.sum(_PROPS[:, 1] * thrust),
            -np.sum(_PROPS[:, 0] * thrust),
            -torque[0] + torque[1] - torque[2] + torque[3],
        ]
    )
    speeds = np.zeros(4)
    speeds[_OURS_OF_PROP] = rpm * 2.0 * np.pi / 60.0
    got = rotor_wrench(zoo.crazyflie.rotors(), jnp.asarray(speeds))
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12, atol=1e-15)


def test_rotor_numbering_and_top_speed():
    rotors = zoo.crazyflie.rotors()
    assert rotors.spin == (1, 1, -1, -1)
    np.testing.assert_allclose(
        np.asarray(rotors.position)[_OURS_OF_PROP, :2], _PROPS, atol=1e-15
    )
    # The source's top speed: a thrust-to-weight ratio of 2.25 at g = 9.8.
    top = float(rotors.max_speed)
    assert 4 * float(rotors.k_f) * top**2 == pytest.approx(2.25 * 0.027 * 9.8)


def test_hover_rotor_speeds_cancel_gravity():
    f = zoo.crazyflie.rotor_dynamics()
    speeds = zoo.crazyflie.hover_rotor_speeds()
    assert float(speeds.max()) < zoo.crazyflie.MAX_SPEED
    np.testing.assert_allclose(np.asarray(f(_LEVEL, speeds)[7:13]), 0.0, atol=1e-9)


def test_rotor_path_matches_the_wrench_path_and_wind_drags():
    state = _LEVEL.at[7:13].set(jnp.array([1.0, -0.5, 0.2, 0.3, -0.2, 0.4]))
    speeds = jnp.array([1400.0, 1600.0, 1500.0, 1550.0])
    wrench = rotor_wrench(zoo.crazyflie.rotors(), speeds)[2:]
    np.testing.assert_allclose(
        np.asarray(zoo.crazyflie.rotor_dynamics(drag_coefficient=0.0)(state, speeds)),
        np.asarray(zoo.crazyflie.thrust_dynamics()(state, wrench)),
        atol=1e-9,
    )
    f = zoo.crazyflie.rotor_dynamics()
    hover = zoo.crazyflie.hover_rotor_speeds()
    wind = jnp.array([2.0, 0.0, 0.0])
    accel = np.asarray(f(_LEVEL, hover, wind)[7:13])
    # Source: horizontal drag = c · (sum of rotor speeds) · air speed.
    c = zoo.crazyflie.DRAG_COEFFICIENT
    assert c == 9.1785e-7
    assert accel[0] == pytest.approx(c * float(hover.sum()) * 2.0 / 0.027, rel=1e-9)
    np.testing.assert_allclose(accel[1:], 0.0, atol=1e-9)
