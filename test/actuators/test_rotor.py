# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The rotor layer: speeds to body wrench, allocation, and the speed lag.

What a multirotor's controller and plant both rest on: ``T = k_f ω²`` and
``Q = k_m ω²`` per rotor, summed about the centre of mass; the inverse of that
map with its saturation said out loud; and the first-order lag of rotor speed.
The geometry here is a generic quadrotor, not any one airframe.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy.library import Constant

from jaxterity.actuators import (
    Allocation,
    RotorDrive,
    Rotors,
    allocate,
    allocation_matrix,
    quad_x,
    rotor_drag_wrench,
    rotor_generalized_force,
    rotor_speed_derivative,
    rotor_speed_step,
    rotor_thrust_torque,
    rotor_wrench,
    thrust_moment_matrix,
)
from jaxterity.data import RotorSpeedTelemetry
from jaxterity.errors import JaxterityError
from jaxterity.robot.mjcf import _quat_to_matrix
from jaxterity.testing import tolerances as tol

_ARM = 0.25
_KF = 8.5e-6
_KM = 1.4e-7
_WMAX = 1000.0
_CD = 8e-5
_SPEEDS = jnp.array([400.0, 520.0, 610.0, 333.0])


def _quad(**overrides) -> Rotors:
    kw = dict(arm_length=_ARM, k_f=_KF, k_m=_KM, max_speed=_WMAX)
    kw.update(overrides)
    return quad_x(**kw)


def _hexa() -> Rotors:
    angles = np.arange(6) * np.pi / 3.0
    position = np.stack([0.3 * np.cos(angles), 0.3 * np.sin(angles), 0 * angles], 1)
    return Rotors(position, (1, -1, 1, -1, 1, -1), k_f=_KF, k_m=_KM, max_speed=_WMAX)


# --- geometry -------------------------------------------------------------


def test_quad_x_follows_px4_numbering():
    """Motors 1..4: front-right, rear-left, front-left, rear-right; the first
    two spin counter-clockwise seen from above (PX4 "Quadrotor X"). Body axes
    are forward, left, up, so a right-hand rotor has negative y."""
    rotors = _quad()
    a = _ARM / np.sqrt(2.0)
    np.testing.assert_allclose(
        np.asarray(rotors.position),
        [[a, -a, 0.0], [-a, a, 0.0], [a, a, 0.0], [-a, -a, 0.0]],
        atol=1e-15,
    )
    assert rotors.spin == (1, 1, -1, -1)
    np.testing.assert_array_equal(np.asarray(rotors.axis), [[0.0, 0.0, 1.0]] * 4)


def test_one_rotor_gives_its_thrust_lever_arm_and_reaction_torque():
    """Rotor 1 alone: thrust up at the front-right hub (nose up, left side down)
    and a reaction torque against its counter-clockwise spin (yaw right)."""
    rotors = _quad()
    speeds = jnp.array([500.0, 0.0, 0.0, 0.0])
    T, Q = _KF * 500.0**2, _KM * 500.0**2
    a = _ARM / np.sqrt(2.0)
    np.testing.assert_allclose(
        np.asarray(rotor_wrench(rotors, speeds)),
        # r × F with r = (a, -a, 0), F = (0, 0, T): (-a T, -a T, 0).
        [0.0, 0.0, T, -a * T, -a * T, -Q],
        atol=1e-12,
    )
    thrust, torque = rotor_thrust_torque(rotors, speeds)
    np.testing.assert_allclose(np.asarray(thrust), [T, 0, 0, 0], atol=1e-15)
    np.testing.assert_allclose(np.asarray(torque), [Q, 0, 0, 0], atol=1e-15)


def test_the_layer_is_frame_agnostic():
    """The same quadrotor written in forward-right-down axes gives the same
    wrench, written in those axes."""
    flu = _quad(height=0.06)
    flip = jnp.array([1.0, -1.0, -1.0])
    frd = Rotors(
        flu.position * flip,
        flu.spin,
        k_f=_KF,
        k_m=_KM,
        max_speed=_WMAX,
        axis=(0.0, 0.0, -1.0),
    )
    speeds = jnp.array([400.0, 520.0, 610.0, 333.0])
    w_flu = rotor_wrench(flu, speeds)
    w_frd = rotor_wrench(frd, speeds)
    np.testing.assert_allclose(
        np.asarray(w_frd), np.asarray(jnp.concatenate([flip, flip]) * w_flu), atol=1e-13
    )
    # Collective thrust is positive along the thrust axis in both.
    np.testing.assert_allclose(
        np.asarray(thrust_moment_matrix(frd) @ speeds**2)[0],
        np.asarray(thrust_moment_matrix(flu) @ speeds**2)[0],
        rtol=1e-14,
    )


def test_allocation_matrix_is_the_wrench_of_squared_speeds():
    rotors = _hexa()
    speeds = jnp.array([100.0, 900.0, 250.0, 600.0, 410.0, 777.0])
    np.testing.assert_allclose(
        np.asarray(allocation_matrix(rotors) @ speeds**2),
        np.asarray(rotor_wrench(rotors, speeds)),
        atol=1e-12,
    )


# --- allocation -----------------------------------------------------------


@pytest.mark.parametrize("make", [_quad, _hexa], ids=["quad", "hexa"])
def test_wrench_speeds_wrench_round_trips_in_the_feasible_set(make):
    """Wrenches made by feasible speeds are reproduced to 1e-9, unsaturated."""
    rotors = make()
    n = len(rotors.spin)
    speeds = jax.random.uniform(
        jax.random.PRNGKey(0), (500, n), minval=0.3 * _WMAX, maxval=0.7 * _WMAX
    )
    B = thrust_moment_matrix(rotors)
    wanted = speeds**2 @ B.T
    out = jax.jit(jax.vmap(lambda w: allocate(rotors, w[0], w[1:])))(wanted)
    # The minimum-norm answer for six rotors may leave the box for a few draws;
    # every draw it does not is feasible and must round-trip.
    ok = ~np.any(np.asarray(out.saturation) != 0, axis=1)
    assert ok.sum() >= (500 if n == 4 else 400)
    got = jax.vmap(lambda s: rotor_wrench(rotors, s))(out.speeds)
    got4 = np.concatenate([np.asarray(got)[:, 2:3], np.asarray(got)[:, 3:]], axis=1)
    np.testing.assert_allclose(got4[ok], np.asarray(wanted)[ok], rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(out.wrench)[ok], np.asarray(wanted)[ok], rtol=0, atol=1e-9
    )
    if n == 4:
        np.testing.assert_allclose(np.asarray(out.speeds), np.asarray(speeds), 1e-10)


def test_a_yaw_moment_speeds_up_the_rotors_that_spin_against_it():
    """+Mz (nose left) comes from the reaction of the clockwise rotors, so they
    speed up and the counter-clockwise ones slow down, thrust unchanged."""
    rotors = _quad()
    T = 20.0
    level = allocate(rotors, T, jnp.zeros(3))
    yawed = allocate(rotors, T, jnp.array([0.0, 0.0, 0.05]))
    ccw = np.asarray(rotors.spin) > 0
    delta = np.asarray(yawed.speeds) - np.asarray(level.speeds)
    assert np.all(delta[~ccw] > 0) and np.all(delta[ccw] < 0)
    assert float(yawed.wrench[0]) == pytest.approx(T, abs=1e-9)
    # And the other way round: the counter-clockwise pair alone yaws negative.
    only_ccw = jnp.where(jnp.asarray(ccw), 500.0, 0.0)
    assert float(rotor_wrench(rotors, only_ccw)[5]) < 0


@pytest.mark.parametrize(
    "thrust,moment,flags",
    [
        (4 * _KF * _WMAX**2 * 1.2, (0.0, 0.0, 0.0), (1, 1, 1, 1)),
        (-1.0, (0.0, 0.0, 0.0), (-1, -1, -1, -1)),
        # A yaw demand past the authority: one pair pinned high, one at zero.
        (17.0, (0.0, 0.0, 1.0), (-1, -1, 1, 1)),
    ],
    ids=["too-much-thrust", "negative-thrust", "too-much-yaw"],
)
def test_saturation_is_reported(thrust, moment, flags):
    rotors = _quad()
    out = allocate(rotors, thrust, jnp.asarray(moment))
    assert isinstance(out, Allocation)
    assert tuple(np.asarray(out.saturation)) == flags
    assert bool(out.saturated)
    speeds = np.asarray(out.speeds)
    assert np.all(speeds >= 0.0) and np.all(speeds <= _WMAX)
    # The reported wrench is the one the clipped speeds give, not the request.
    np.testing.assert_allclose(
        np.asarray(out.wrench),
        np.asarray(thrust_moment_matrix(rotors) @ out.speeds**2),
        atol=1e-9,
    )
    wanted = np.concatenate([[thrust], moment])
    assert np.max(np.abs(np.asarray(out.wrench) - wanted)) > 1e-3
    # The unclipped demand is kept, so a caller can see by how much.
    np.testing.assert_allclose(
        np.asarray(thrust_moment_matrix(rotors) @ out.demand), wanted, atol=1e-8
    )


def test_allocate_takes_plain_numbers():
    rotors = _quad()
    moment = [0.1, -0.2, 0.02]
    np.testing.assert_array_equal(
        allocate(rotors, 20.0, moment).speeds,
        allocate(rotors, jnp.asarray(20.0), jnp.asarray(moment)).speeds,
    )


def test_a_hover_allocation_is_not_saturated():
    out = allocate(_quad(), 20.0, jnp.zeros(3))
    assert not bool(out.saturated)
    assert np.all(np.asarray(out.saturation) == 0)


def test_allocate_gradient_is_finite_with_a_rotor_pinned_at_zero():
    """A rotor clipped to zero must not poison the gradient with a NaN."""
    rotors = _quad()
    g = jax.grad(lambda t: jnp.sum(allocate(rotors, t, jnp.zeros(3)).speeds))(-1.0)
    assert float(g) == 0.0


# --- jit, vmap and gradients over parameters -------------------------------


def test_jit_and_vmap_over_a_thousand_parameter_draws():
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    n = 1000
    arm = jax.random.uniform(keys[0], (n,), minval=0.1, maxval=0.5)
    kf = jax.random.uniform(keys[1], (n,), minval=5e-6, maxval=1.5e-5)
    km = jax.random.uniform(keys[2], (n,), minval=5e-8, maxval=3e-7)
    speeds = jnp.array([420.0, 510.0, 480.0, 450.0])

    def one(a, f, m):
        rotors = quad_x(arm_length=a, k_f=f, k_m=m, max_speed=_WMAX)
        wrench = rotor_wrench(rotors, speeds)
        back = allocate(rotors, wrench[2], wrench[3:])
        return wrench, back.speeds

    wrench, back = jax.jit(jax.vmap(one))(arm, kf, km)
    assert wrench.shape == (n, 6)
    np.testing.assert_allclose(
        np.asarray(back), np.broadcast_to(np.asarray(speeds), (n, 4)), rtol=1e-10
    )
    single = jax.jit(one)
    looped = np.stack(
        [np.asarray(single(arm[i], kf[i], km[i])[0]) for i in range(0, n, 97)]
    )
    np.testing.assert_allclose(np.asarray(wrench)[::97], looped, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("which", ["k_f", "k_m", "arm_length"])
def test_reverse_mode_gradients_match_finite_differences(which):
    base = dict(arm_length=_ARM, k_f=_KF, k_m=_KM)
    speeds = jnp.array([420.0, 615.0, 380.0, 540.0])

    def wrench(x):
        return rotor_wrench(quad_x(**{**base, which: x}, max_speed=_WMAX), speeds)

    x0 = base[which]
    analytic = np.asarray(jax.jacrev(wrench)(jnp.asarray(x0)))
    h = 1e-6 * x0
    numeric = np.asarray((wrench(x0 + h) - wrench(x0 - h)) / (2 * h))
    assert np.any(np.abs(analytic) > 0)
    np.testing.assert_allclose(
        analytic,
        numeric,
        rtol=tol.gradient_rtol("float64"),
        atol=1e-6 * np.max(np.abs(numeric)),
    )


# --- rotor drag ------------------------------------------------------------


def test_drag_opposes_the_air_velocity_across_the_discs():
    """Each hub pushes back with ``c·ω·v``, so hubs above the centre of mass also
    pitch the body; the part of the velocity along the thrust axis gives none."""
    rotors = _quad(height=0.06)
    wrench = np.asarray(
        rotor_drag_wrench(rotors, _SPEEDS, _CD, jnp.array([3.0, 0.0, 5.0]))
    )
    force = np.zeros((4, 3))
    force[:, 0] = -_CD * np.asarray(_SPEEDS) * 3.0
    np.testing.assert_allclose(wrench[:3], force.sum(axis=0), atol=1e-14)
    moment = np.cross(np.asarray(rotors.position), force).sum(axis=0)
    np.testing.assert_allclose(wrench[3:], moment, atol=1e-14)
    assert wrench[4] == pytest.approx(0.06 * wrench[0], rel=1e-12) and wrench[4] < 0
    axial = rotor_drag_wrench(rotors, _SPEEDS, _CD, jnp.array([0.0, 0.0, 5.0]))
    np.testing.assert_allclose(np.asarray(axial), 0.0, atol=1e-15)


def test_drag_damps_a_yaw_rate():
    """Turning about the thrust axis moves every hub sideways: the moment opposes
    the rate by ``c·rate·Σω·arm²``."""
    wrench = rotor_drag_wrench(
        _quad(), _SPEEDS, _CD, jnp.zeros(3), body_rate=jnp.array([0.0, 0.0, 2.0])
    )
    want = -_CD * 2.0 * float(jnp.sum(_SPEEDS)) * _ARM**2
    assert float(wrench[5]) == pytest.approx(want, rel=1e-12)


def test_drag_is_frame_agnostic():
    flu = _quad(height=0.06)
    flip = jnp.array([1.0, -1.0, -1.0])
    frd = Rotors(
        flu.position * flip,
        flu.spin,
        k_f=_KF,
        k_m=_KM,
        max_speed=_WMAX,
        axis=(0.0, 0.0, -1.0),
    )
    v, w = jnp.array([2.0, -1.0, 0.5]), jnp.array([0.3, -0.4, 1.0])
    out_flu = rotor_drag_wrench(flu, _SPEEDS, _CD, v, body_rate=w)
    out_frd = rotor_drag_wrench(frd, _SPEEDS, _CD, v * flip, body_rate=w * flip)
    np.testing.assert_allclose(
        np.asarray(out_frd),
        np.asarray(jnp.concatenate([flip, flip]) * out_flu),
        atol=1e-14,
    )


def test_generalized_force_rotates_the_force_and_keeps_the_moment_in_the_body():
    """For a floating base the force is world-frame and the moment body-frame; the
    drag sees the velocity relative to the air, turned into body axes."""
    rotors = _quad(height=0.06)
    quat = np.array([0.8, 0.2, -0.4, 0.4])
    quat /= np.linalg.norm(quat)
    q = jnp.concatenate([jnp.array([1.0, 2.0, 3.0]), jnp.asarray(quat)])
    v, rate = np.array([4.0, -2.0, 1.0]), np.array([0.5, 0.1, -0.7])
    wind = np.array([1.0, 3.0, -0.5])
    qd = jnp.concatenate([jnp.asarray(v), jnp.asarray(rate)])
    rotation = _quat_to_matrix(quat)
    body = rotor_wrench(rotors, _SPEEDS) + rotor_drag_wrench(
        rotors,
        _SPEEDS,
        _CD,
        jnp.asarray(rotation.T @ (v - wind)),
        body_rate=jnp.asarray(rate),
    )
    got = rotor_generalized_force(
        rotors, _SPEEDS, q, qd, wind=jnp.asarray(wind), drag_coefficient=_CD
    )
    np.testing.assert_allclose(
        np.asarray(got[:3]), rotation @ np.asarray(body[:3]), atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(got[3:]), np.asarray(body[3:]), atol=1e-14)
    # No coefficient, no drag; moving with the air without turning, none either.
    still = rotor_wrench(rotors, _SPEEDS)
    want = np.concatenate([rotation @ np.asarray(still[:3]), np.asarray(still[3:])])
    np.testing.assert_allclose(
        np.asarray(rotor_generalized_force(rotors, _SPEEDS, q, qd)), want, atol=1e-12
    )
    with_air = rotor_generalized_force(
        rotors,
        _SPEEDS,
        q,
        jnp.concatenate([jnp.asarray(v), jnp.zeros(3)]),
        wind=jnp.asarray(v),
        drag_coefficient=_CD,
    )
    np.testing.assert_allclose(np.asarray(with_air), want, atol=1e-12)


# --- the lag ---------------------------------------------------------------


def test_speed_lag_uses_the_up_constant_up_and_the_down_constant_down():
    tau_up, tau_down = 0.0125, 0.025
    speeds = jnp.array([100.0, 900.0])
    command = jnp.array([500.0, 500.0])
    rate = rotor_speed_derivative(speeds, command, tau_up=tau_up, tau_down=tau_down)
    np.testing.assert_allclose(
        np.asarray(rate), [400.0 / tau_up, -400.0 / tau_down], rtol=1e-12
    )
    dt = 0.01
    stepped = rotor_speed_step(speeds, command, dt, tau_up=tau_up, tau_down=tau_down)
    np.testing.assert_allclose(
        np.asarray(stepped),
        [500.0 - 400.0 * np.exp(-dt / tau_up), 500.0 + 400.0 * np.exp(-dt / tau_down)],
        rtol=1e-12,
    )


def test_rotor_drive_block_follows_its_step_response_and_reports_saturation():
    drive = RotorDrive(
        n_rotors=4, tau_up=0.02, tau_down=0.05, max_speed=_WMAX, w0=[0, 0, 800, 800]
    )
    builder = jaxonomy.DiagramBuilder()
    block = builder.add(drive)
    command = builder.add(
        Constant(jnp.array([600.0, 5000.0, 100.0, -50.0]), name="command")
    )
    builder.connect(command.output_ports[0], block.input_ports[0])
    diagram = builder.build()
    t = 0.04
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t),
        options=SimulatorOptions(
            math_backend="jax", ode_solver_method="rk4", max_minor_step_size=1e-3
        ),
    )
    got = np.asarray(res.context[block.system_id].continuous_state)
    want = [
        600.0 * (1 - np.exp(-t / 0.02)),
        _WMAX * (1 - np.exp(-t / 0.02)),  # command clipped to the maximum
        100.0 + 700.0 * np.exp(-t / 0.05),
        800.0 * np.exp(-t / 0.05),  # command clipped to zero
    ]
    np.testing.assert_allclose(got, want, rtol=1e-6)
    speed_port, saturation_port = block.output_ports
    np.testing.assert_allclose(np.asarray(speed_port.eval(res.context)), got)
    assert list(np.asarray(saturation_port.eval(res.context))) == [0, 1, 0, -1]
    assert tuple(drive.parameter_spec()) == ("tau_up", "tau_down", "max_speed")


def _speed_trace(tau_up: float, tau_down: float) -> RotorSpeedTelemetry:
    fs = 400.0
    time = np.arange(400, dtype=np.float64) / fs
    command = np.where((time % 0.5) < 0.25, 700.0, 300.0)
    speed = np.empty_like(command)
    speed[0] = 300.0
    for k in range(1, time.size):
        tau = tau_up if command[k - 1] > speed[k - 1] else tau_down
        speed[k] = command[k - 1] + (speed[k - 1] - command[k - 1]) * np.exp(
            -(1.0 / fs) / tau
        )
    return RotorSpeedTelemetry(
        time=time,
        sample_rate_hz=fs,
        actuator_name="motor1",
        command=command,
        speed=speed,
    )


def test_rotor_drive_validate_passes_the_right_constants_and_flags_wrong_ones():
    trace = _speed_trace(0.0125, 0.025)
    assert RotorDrive(tau_up=0.0125, tau_down=0.025, max_speed=_WMAX).validate(trace).ok
    report = RotorDrive(tau_up=0.08, tau_down=0.025, max_speed=_WMAX).validate(trace)
    assert not report.ok
    assert "speed residual" in report.summary()


# --- refusals --------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(spin=(1, 2, -1, -1)), "spin"),
        (dict(spin=(1, -1)), "spin"),
        (dict(k_f=-1.0), "k_f"),
        (dict(k_m=-1.0), "k_m"),
        (dict(max_speed=0.0), "max_speed"),
        (dict(axis=(0.0, 0.0, 2.0)), "axis"),
        (dict(position=np.zeros((4, 2))), "position"),
    ],
)
def test_bad_rotors_are_refused(kwargs, match):
    base = dict(
        position=np.asarray(_quad().position),
        spin=(1, 1, -1, -1),
        k_f=_KF,
        k_m=_KM,
        max_speed=_WMAX,
    )
    base.update(kwargs)
    position, spin = base.pop("position"), base.pop("spin")
    with pytest.raises(JaxterityError, match=match):
        Rotors(position, spin, **base)


def test_tilted_rotors_have_no_single_collective_thrust():
    s, c = np.sin(0.2), np.cos(0.2)
    axis = [[s, 0, c], [-s, 0, c], [0, s, c], [0, -s, c]]
    tilted = Rotors(
        np.asarray(_quad().position),
        (1, 1, -1, -1),
        k_f=_KF,
        k_m=_KM,
        max_speed=_WMAX,
        axis=axis,
    )
    # The wrench is still defined; the four-component inverse is not.
    assert np.all(np.isfinite(np.asarray(rotor_wrench(tilted, jnp.full(4, 500.0)))))
    with pytest.raises(JaxterityError, match="parallel"):
        allocate(tilted, 10.0, jnp.zeros(3))
