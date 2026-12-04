# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The multirotor cascade: its laws, and the X500 flown by it.

The closed-loop checks are on the nominal X500 with full state feedback:
position steps, hover, a constant side force, a large yaw turn, bit-identical
repeats, forward-mode gradients against finite differences, and the diagram
against the same cascade stepped by hand.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy.framework.leaf_system import LeafSystem

from jaxterity import zoo
from jaxterity.actuators import (
    allocate,
    rotor_generalized_force,
    rotor_speed_derivative,
    thrust_moment_matrix,
)
from jaxterity.errors import JaxterityError
from jaxterity.flight import (
    AttitudeController,
    LoopRates,
    PositionController,
    allocate_yaw_last,
    attitude_and_thrust,
    attitude_rate_setpoint,
    matrix_to_quat,
    quadrotor_diagram,
    rate_law,
    velocity_law,
    velocity_setpoint,
    x500_airframe,
)
from jaxterity.robot._rotation import quat_to_matrix
from jaxterity.testing import tolerances as tol
from jaxterity.testing.determinism import assert_deterministic

pytest.importorskip("mujoco")

_G = 9.81
_OPTS = SimulatorOptions(
    math_backend="jax",
    ode_solver_method="rk4",
    max_minor_step_size=1e-3,
    save_time_series=True,
)
_LEVEL = np.array([1.0, 0.0, 0.0, 0.0])


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


# --- the laws ---------------------------------------------------------------


def test_matrix_to_quat_inverts_the_rotation_matrix_at_any_attitude():
    quats = np.asarray(jax.random.normal(jax.random.PRNGKey(0), (200, 4)))
    # Half turns about each axis, where the trace formula alone would fail.
    quats = np.concatenate([quats, np.eye(4)])
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    back = np.asarray(
        jax.jit(jax.vmap(lambda q: matrix_to_quat(quat_to_matrix(q))))(quats)
    )
    assert np.all(back[:, 0] >= -1e-12)
    # The same rotation: q and -q agree.
    np.testing.assert_allclose(np.abs(np.sum(back * quats, axis=1)), 1.0, atol=1e-12)


def test_position_loop_bounds_the_speed():
    out = velocity_setpoint(
        jnp.array([100.0, 100.0, -50.0]),
        jnp.zeros(3),
        kp=jnp.ones(3),
        v_xy_max=5.0,
        v_up_max=3.0,
        v_down_max=1.5,
    )
    assert float(jnp.linalg.norm(out[:2])) == pytest.approx(5.0)
    assert float(out[0]) == pytest.approx(float(out[1]))
    assert float(out[2]) == -1.5


def test_velocity_integrator_holds_while_the_acceleration_is_bounded():
    kwargs = dict(
        kp=3.0,
        ki=1.0,
        kd=0.0,
        dt=0.02,
        integral_max=5.0,
        a_xy_max=5.0,
        a_up_max=4.0,
        a_down_max=3.0,
    )
    zero = jnp.zeros(3)
    far = velocity_law(jnp.array([10.0, 0.0, 10.0]), zero, zero, zero, **kwargs)
    assert bool(far.saturated)
    np.testing.assert_allclose(np.asarray(far.integral), 0.0)
    np.testing.assert_allclose(np.asarray(far.acceleration), [5.0, 0.0, 4.0])
    near = velocity_law(jnp.array([1.0, 0.0, 0.5]), zero, zero, zero, **kwargs)
    assert not bool(near.saturated)
    np.testing.assert_allclose(np.asarray(near.integral), [0.02, 0.0, 0.01])


def test_attitude_and_thrust_give_the_acceleration_asked_for():
    mass = 2.0
    for accel, yaw in [((0, 0, 0), 0.0), ((2.0, -1.0, 1.0), 0.7), ((0, 3, -2), -2.9)]:
        quat, thrust = attitude_and_thrust(
            jnp.asarray(accel, dtype=float),
            yaw,
            mass=mass,
            gravity=_G,
            tilt_max=np.radians(45),
        )
        r = np.asarray(quat_to_matrix(quat))
        got = float(thrust) * r[:, 2] / mass - np.array([0, 0, _G])
        np.testing.assert_allclose(got, accel, atol=1e-12)
        # Body x keeps the heading: it lies in the vertical plane through yaw.
        assert abs(np.dot(r[:, 0], [-np.sin(yaw), np.cos(yaw), 0.0])) < 1e-12
        assert np.dot(r[:, 0], [np.cos(yaw), np.sin(yaw), 0.0]) > 0


def test_attitude_and_thrust_limit_the_tilt_and_keep_the_vertical_demand():
    quat, thrust = attitude_and_thrust(
        jnp.array([30.0, 0.0, 1.0]),
        0.0,
        mass=2.0,
        gravity=_G,
        tilt_max=np.radians(30),
    )
    r = np.asarray(quat_to_matrix(quat))
    assert np.degrees(np.arccos(r[2, 2])) == pytest.approx(30.0)
    assert float(thrust) * r[2, 2] == pytest.approx(2.0 * (_G + 1.0))


def _rate_for(quat_sp, quat=_LEVEL, weight=0.4):
    return np.asarray(
        attitude_rate_setpoint(
            jnp.asarray(quat_sp),
            jnp.asarray(quat),
            kp=jnp.array([6.0, 6.0, 2.0]),
            yaw_weight=weight,
            rate_max=jnp.full(3, 100.0),
        )
    )


def test_attitude_error_turns_the_short_way():
    np.testing.assert_allclose(_rate_for(_LEVEL), 0.0, atol=1e-12)
    assert _rate_for(_yaw_quat(np.radians(170)))[2] > 0
    assert _rate_for(_yaw_quat(np.radians(-170)))[2] < 0
    # q and -q are one rotation: the same command.
    np.testing.assert_allclose(
        _rate_for(-_yaw_quat(np.radians(170))),
        _rate_for(_yaw_quat(np.radians(170))),
        atol=1e-12,
    )
    # From +170° to -170° is 20° on through 180°, not 340° back.
    across = _rate_for(_yaw_quat(np.radians(-170)), quat=_yaw_quat(np.radians(170)))
    assert across[2] > 0


def test_attitude_gains_are_the_small_error_gains_and_yaw_is_weighted():
    small = 1e-4
    tilt = np.array([np.cos(small / 2), np.sin(small / 2), 0.0, 0.0])
    assert _rate_for(tilt)[0] == pytest.approx(6.0 * small, rel=1e-4)
    for weight in (0.4, 1.0):
        rate = _rate_for(_yaw_quat(small), weight=weight)
        assert rate[2] == pytest.approx(2.0 * small, rel=1e-4)


def test_attitude_error_is_finite_when_the_vehicle_is_upside_down():
    inverted = np.array([0.0, 1.0, 0.0, 0.0])
    rate = _rate_for(_LEVEL, quat=inverted)
    assert np.all(np.isfinite(rate)) and np.abs(rate).max() > 1.0
    grad = jax.jacfwd(
        lambda q: attitude_rate_setpoint(
            jnp.asarray(_LEVEL),
            q,
            kp=jnp.ones(3),
            yaw_weight=0.4,
            rate_max=jnp.full(3, 100.0),
        )
    )(jnp.asarray(inverted))
    assert np.all(np.isfinite(np.asarray(grad)))


def test_rate_law_adds_the_gyroscopic_moment_and_bounds_the_acceleration():
    inertia = jnp.array([0.02, 0.03, 0.05])
    omega = jnp.array([1.0, 2.0, 3.0])
    out = rate_law(
        omega,
        omega,
        jnp.zeros(3),
        jnp.zeros(3),
        kp=jnp.full(3, 20.0),
        ki=jnp.full(3, 5.0),
        kd=jnp.zeros(3),
        dt=0.001,
        integral_max=3.0,
        alpha_max=jnp.full(3, 40.0),
        inertia=inertia,
    )
    np.testing.assert_allclose(
        np.asarray(out.moment), np.cross(omega, inertia * omega), atol=1e-15
    )
    big = rate_law(
        jnp.full(3, 10.0),
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.zeros(3),
        kp=jnp.full(3, 20.0),
        ki=jnp.full(3, 5.0),
        kd=jnp.zeros(3),
        dt=0.001,
        integral_max=3.0,
        alpha_max=jnp.array([40.0, 40.0, 3.0]),
        inertia=inertia,
    )
    assert bool(big.saturated)
    np.testing.assert_allclose(np.asarray(big.moment), inertia * np.array([40, 40, 3]))
    np.testing.assert_allclose(np.asarray(big.integral), 0.0)


def test_allocation_gives_up_yaw_before_roll_pitch_and_thrust():
    rotors = zoo.x500.rotors()
    thrust, moment = 20.0, jnp.array([0.3, -0.2, 2.0])
    out, share = allocate_yaw_last(rotors, thrust, moment)
    assert 0.0 < float(share) < 1.0 and not bool(out.saturated)
    np.testing.assert_allclose(
        np.asarray(out.wrench),
        [thrust, 0.3, -0.2, float(share) * 2.0],
        atol=1e-9,
    )
    # Plain allocation clips instead, and roll and pitch suffer.
    assert bool(allocate(rotors, thrust, moment).saturated)
    kept, full = allocate_yaw_last(rotors, thrust, jnp.array([0.3, -0.2, 0.05]))
    assert float(full) == 1.0
    np.testing.assert_allclose(
        np.asarray(kept.wrench),
        np.asarray(thrust_moment_matrix(rotors) @ kept.speeds**2),
        atol=1e-9,
    )
    # A demand no yaw share can save is still clipped and said so.
    over, none = allocate_yaw_last(rotors, 100.0, jnp.zeros(3))
    assert bool(over.saturated) and np.all(np.asarray(over.saturation) == 1)


def test_the_cascade_laws_are_jit_and_vmap_safe():
    quats = jax.random.normal(jax.random.PRNGKey(1), (32, 4))
    accels = jax.random.uniform(jax.random.PRNGKey(2), (32, 3), minval=-3, maxval=3)

    def one(q, a):
        q_sp, thrust = attitude_and_thrust(a, 0.3, mass=2.0, gravity=_G, tilt_max=0.7)
        rate = attitude_rate_setpoint(
            q_sp, q, kp=jnp.ones(3), yaw_weight=0.4, rate_max=jnp.full(3, 4.0)
        )
        return thrust, rate

    thrust, rate = jax.jit(jax.vmap(one))(quats, accels)
    assert thrust.shape == (32,) and rate.shape == (32, 3)
    assert np.all(np.isfinite(np.asarray(rate)))


def test_loop_rates_are_parameters_and_bad_ones_are_refused():
    _, blocks = quadrotor_diagram(
        x500_airframe(),
        position_setpoint=[0, 0, 0],
        rates=LoopRates(position=25.0, velocity=100.0, attitude=500.0, rate=2000.0),
    )
    assert [blocks.position.dt, blocks.velocity.dt] == [0.04, 0.01]
    assert [blocks.attitude.dt, blocks.rate.dt] == [0.002, 0.0005]
    assert LoopRates() == (50.0, 50.0, 250.0, 1000.0)
    with pytest.raises(JaxterityError, match="rate_hz"):
        PositionController(rate_hz=0.0)
    with pytest.raises(JaxterityError, match="yaw_weight"):
        AttitudeController(yaw_weight=0.0)


# --- the X500 in closed loop -------------------------------------------------


@pytest.fixture(scope="module")
def vehicle():
    diagram, blocks = quadrotor_diagram(x500_airframe(), position_setpoint=[0, 0, 0])
    return diagram, blocks


def _fly(
    vehicle,
    t_end,
    *,
    setpoint=(0.0, 0.0, 0.0),
    yaw=0.0,
    force=(0.0, 0.0, 0.0),
    quat0=None,
):
    """Fly from rest at the origin; returns time and ``q``, rotor saturation."""
    diagram, blocks = vehicle
    context = diagram.create_context()
    for block, value in (
        (blocks.position_setpoint, jnp.asarray(setpoint, dtype=float)),
        (blocks.yaw_setpoint, jnp.asarray(float(yaw))),
        (blocks.disturbance, jnp.asarray([*force, 0.0, 0.0, 0.0], dtype=float)),
    ):
        sub = context[block.system_id].with_parameter("value", value)
        context = context.with_subcontext(block.system_id, sub)
    if quat0 is not None:
        sub = context[blocks.body.system_id]
        state = sub.continuous_state.at[3:7].set(jnp.asarray(quat0))
        context = context.with_subcontext(
            blocks.body.system_id, sub.with_continuous_state(state)
        )
    result = jaxonomy.simulate(
        diagram,
        context,
        (0.0, t_end),
        options=_OPTS,
        recorded_signals={
            "q": blocks.body.output_ports[0],
            "saturation": blocks.allocator.output_ports[1],
        },
    )
    time = np.asarray(result.time)
    assert time[-1] == pytest.approx(t_end)
    return time, np.asarray(result.outputs["q"]), result.outputs["saturation"]


@pytest.mark.parametrize(
    "axis,sign", [(0, 1), (1, -1), (2, 1), (2, -1)], ids=["x", "-y", "up", "down"]
)
def test_a_one_metre_step_settles_within_three_seconds(vehicle, axis, sign):
    target = np.zeros(3)
    target[axis] = sign
    time, q, saturation = _fly(vehicle, 5.0, setpoint=target)
    along = sign * q[:, axis]
    assert along.max() - 1.0 < 0.15  # overshoot
    outside = time[np.abs(along - 1.0) > 0.02]
    assert outside.max() < 3.0  # inside 2 % from here on
    off_axis = np.delete(q[:, :3], axis, axis=1)
    assert np.abs(off_axis).max() < 0.05
    assert not np.any(np.asarray(saturation))


def test_hover_holds_altitude_within_five_millimetres(vehicle):
    time, q, _ = _fly(vehicle, 5.0)
    assert np.abs(q[:, 2]).max() < 5e-3
    assert np.abs(q[:, :2]).max() < 5e-3


def test_a_constant_side_force_leaves_no_position_error(vehicle):
    """5 N sideways: the velocity integrator takes it up, and the error goes to
    zero (a proportional loop alone would hold about 0.6 m off)."""
    time, q, saturation = _fly(vehicle, 30.0, force=(5.0, 0.0, 0.0))
    error = np.linalg.norm(q[:, :3], axis=1)
    assert error.max() > 0.3  # it is pushed off first
    at_20 = error[np.searchsorted(time, 20.0)]
    assert error[-1] < 2e-4 and error[-1] < at_20 / 10.0
    # Leaning into the force: thrust's side part balances 5 N.
    z_body = np.asarray(quat_to_matrix(jnp.asarray(q[-1, 3:7])))[:, 2]
    lean = np.arctan2(-z_body[0], z_body[2])
    assert lean == pytest.approx(np.arctan(5.0 / (zoo.x500.MASS * _G)), rel=1e-2)
    assert not np.any(np.asarray(saturation))


def _heading(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 3:7].T
    return np.degrees(
        np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    )


@pytest.mark.parametrize(
    "start,target,end", [(0, 170, 170), (170, -170, 190), (0, -170, -170)]
)
def test_a_large_yaw_command_takes_the_short_way(vehicle, start, target, end):
    time, q, saturation = _fly(
        vehicle, 5.0, yaw=np.radians(target), quat0=_yaw_quat(np.radians(start))
    )
    heading = _heading(q)
    direction = np.sign(end - start)
    turned = (heading - heading[0]) * direction
    assert turned.min() > -0.5  # never the other way
    assert turned.max() < abs(end - start) + 2.0
    assert np.abs(heading[time > 3.0] - end).max() < 2.0
    assert np.abs(q[:, :3]).max() < 0.05
    assert not np.any(np.asarray(saturation))


def test_two_runs_are_bit_identical(vehicle):
    def run():
        return _fly(vehicle, 1.0, setpoint=(0.5, -0.3, 0.2), yaw=0.5)[1]

    assert_deterministic(run, label="X500 cascade")


class _SquaredError(LeafSystem):
    """The tracking cost: the integral of the squared position error."""

    def __init__(self, target):
        super().__init__(name="tracking_cost")
        self.declare_input_port(name="q")
        self.declare_continuous_state(
            default_value=jnp.zeros(()),
            ode=lambda time, state, q: jnp.sum((q[:3] - jnp.asarray(target)) ** 2),
        )
        self.declare_continuous_state_output(name="cost")


def test_tracking_cost_gradients_match_finite_differences():
    """Forward-mode through the whole cascade, in one position gain and in the
    vehicle's mass (the controller keeps its own), on a 0.37 m step that touches
    no bound."""
    target = [0.3, 0.2, 0.1]
    air = x500_airframe()
    quad, blocks = quadrotor_diagram(air, position_setpoint=target)
    builder = jaxonomy.DiagramBuilder()
    inner = builder.add(quad)
    cost = builder.add(_SquaredError(target))
    builder.connect(inner.output_ports[0], cost.input_ports[0])
    diagram = builder.build()
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        enable_autodiff=False,
    )

    def run(gain, mass, **record):
        context = diagram.create_context()
        for block, name, value in (
            (blocks.position, "kp", jnp.array([gain, 1.2, 1.0])),
            (blocks.body, "x500.mass", mass),
        ):
            sub = context[block.system_id].with_parameter(name, value)
            context = context.with_subcontext(block.system_id, sub)
        result = jaxonomy.simulate(
            diagram, context, (0.0, 1.0), options=options, **record
        )
        if record:
            return result.outputs["saturation"]
        return result.context[cost.system_id].continuous_state

    at = (1.2, float(air.mass))
    analytic = [float(g) for g in jax.jacfwd(run, argnums=(0, 1))(*at)]
    h = 1e-5
    numeric = [
        float(run(at[0] + h, at[1]) - run(at[0] - h, at[1])) / (2 * h),
        float(run(at[0], at[1] + h) - run(at[0], at[1] - h)) / (2 * h),
    ]
    assert min(abs(g) for g in analytic) > 1e-3  # both matter
    np.testing.assert_allclose(
        analytic,
        numeric,
        rtol=tol.gradient_rtol("float64"),
        atol=tol.gradient_atol("float64"),
    )
    # No rotor reached a bound on this flight.
    saturation = run(
        *at, recorded_signals={"saturation": blocks.allocator.output_ports[1]}
    )
    assert not np.any(np.asarray(saturation))


def test_a_flight_in_wind_matches_its_golden(vehicle):
    """The golden scenario: three seconds from hover to a position and heading
    in a steady wind; vehicle state and rotor speeds at the end."""
    diagram, blocks = vehicle
    context = diagram.create_context()
    for block, value in (
        (blocks.position_setpoint, [1.0, -0.5, 0.3]),
        (blocks.yaw_setpoint, np.radians(60.0)),
        (blocks.wind, [2.0, 1.0, 0.0]),
    ):
        sub = context[block.system_id].with_parameter("value", jnp.asarray(value))
        context = context.with_subcontext(block.system_id, sub)
    result = jaxonomy.simulate(diagram, context, (0.0, 3.0), options=_OPTS)
    state = np.asarray(result.context[blocks.body.system_id].continuous_state)
    speeds = np.asarray(result.context[blocks.drive.system_id].continuous_state)
    path = Path(__file__).with_name("golden_x500_flight.npz")
    if os.environ.get("JAXTERITY_REGEN_GOLDEN"):
        np.savez(path, state=state, rotor_speeds=speeds)
        pytest.skip("regenerated the flight golden")
    golden = np.load(path)
    for got, want, quantity in (
        (state[:7], golden["state"][:7], "joint_position"),
        (state[7:], golden["state"][7:], "joint_velocity"),
        (speeds, golden["rotor_speeds"], "joint_velocity"),
    ):
        np.testing.assert_allclose(
            got,
            want,
            atol=tol.atol(quantity, "rk4", str(got.dtype)),
            rtol=tol.rtol(quantity, "rk4", str(got.dtype)),
        )


def test_the_diagram_is_the_cascade_stepped_by_hand(vehicle):
    """The same laws called in loop order at their own ticks, with one RK4 step
    of rotors and body per millisecond, land where the diagram does: no loop
    sees another's output a step late."""
    diagram, blocks = vehicle
    air = x500_airframe()
    target = np.array([0.4, -0.2, 0.15])
    gains = lambda block: {  # noqa: E731 - each block's own parameter values
        name: p.get() for name, p in block.dynamic_parameters.items()
    }
    pos, vel = gains(blocks.position), gains(blocks.velocity)
    att, rat = gains(blocks.attitude), gains(blocks.rate)
    mass, tilt, gravity = vel.pop("mass"), vel.pop("tilt_max"), vel.pop("gravity")
    inertia = rat.pop("inertia")
    body = air.robot.functional_dynamics()

    def ode(x, command):
        speeds, state = x[:4], x[4:]
        force = rotor_generalized_force(
            air.rotors,
            speeds,
            state[:7],
            state[7:],
            drag_coefficient=air.drag_coefficient,
        )
        lag = rotor_speed_derivative(
            speeds,
            jnp.clip(command, 0.0, air.rotors.max_speed),
            tau_up=air.tau_up,
            tau_down=air.tau_down,
        )
        return jnp.concatenate([lag, body(state, force)])

    @jax.jit
    def step(x, command):
        h = 1e-3
        k1 = ode(x, command)
        k2 = ode(x + 0.5 * h * k1, command)
        k3 = ode(x + 0.5 * h * k2, command)
        k4 = ode(x + h * k3, command)
        return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    outer = jax.jit(
        lambda p, v, integral, derivative: velocity_law(
            velocity_setpoint(jnp.asarray(target), p, **pos),
            v,
            integral,
            derivative,
            dt=0.02,
            **vel,
        )
    )
    inner = jax.jit(
        lambda rate_sp, omega, integral, derivative: rate_law(
            rate_sp,
            omega,
            integral,
            derivative,
            dt=0.001,
            inertia=inertia,
            **rat,
        )
    )
    mix = jax.jit(
        lambda thrust, moment: allocate_yaw_last(air.rotors, thrust, moment)[0].speeds
    )

    x = jnp.concatenate(
        [air.hover_speeds(), jnp.array([0, 0, 0, 1.0, 0, 0, 0]), jnp.zeros(6)]
    )
    v_integral, w_integral = jnp.zeros(3), jnp.zeros(3)
    v_last = w_last = None
    n_ticks = 400
    for k in range(n_ticks):
        q, qd = x[4:11], x[11:]
        if k % 20 == 0:
            derivative = jnp.zeros(3) if v_last is None else (qd[:3] - v_last) / 0.02
            law = outer(q[:3], qd[:3], v_integral, derivative)
            att_sp, thrust = attitude_and_thrust(
                law.acceleration, 0.0, mass=mass, gravity=gravity, tilt_max=tilt
            )
            v_integral, v_last = law.integral, qd[:3]
        if k % 4 == 0:
            rate_sp = attitude_rate_setpoint(att_sp, q[3:7], **att)
        derivative = jnp.zeros(3) if w_last is None else (qd[3:] - w_last) / 0.001
        law_w = inner(rate_sp, qd[3:], w_integral, derivative)
        w_integral, w_last = law_w.integral, qd[3:]
        x = step(x, mix(thrust, law_w.moment))

    context = diagram.create_context()
    sub = context[blocks.position_setpoint.system_id].with_parameter(
        "value", jnp.asarray(target)
    )
    context = context.with_subcontext(blocks.position_setpoint.system_id, sub)
    result = jaxonomy.simulate(diagram, context, (0.0, n_ticks * 1e-3), options=_OPTS)
    flown = np.asarray(result.context[blocks.body.system_id].continuous_state)
    speeds = np.asarray(result.context[blocks.drive.system_id].continuous_state)
    assert np.abs(flown[:3]).max() > 0.02  # it moved
    np.testing.assert_allclose(flown, np.asarray(x[4:]), atol=1e-8)
    np.testing.assert_allclose(speeds, np.asarray(x[:4]), atol=1e-6)
