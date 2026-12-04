# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Flying the electric X500 on its sensors and a state estimator.

Bounds are on the true state, which the controllers never see, and hold for the
default ``SensorSettings`` — illustrative sensor errors, in simulation.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import LeafSystem, SimulatorOptions
from jaxonomy.library import Constant
from jaxonomy.simulation.types import ResultsMode, ResultsOptions

from jaxterity.errors import JaxterityError
from jaxterity.flight import (
    SensorSettings,
    quadrotor_system,
    x500_airframe,
)
from jaxterity.flight.navigation import (
    MeasurementStack,
    SensorTruth,
    attitude_covariance,
    attitude_error,
    strapdown,
)
from jaxterity.robot._rotation import quat_to_matrix
from jaxterity.sensors import GNSS, Barometer
from jaxterity.testing.determinism import assert_deterministic
from jaxterity.zoo import x500

pytest.importorskip("mujoco")

_HEIGHT = 10.0
_HOVER = np.array([0.0, 0.0, _HEIGHT])
_G = 9.81


def _options(t_end, **kwargs):
    return SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=int(t_end * 1000) + 10,
        **kwargs,
    )


def _system(settings=SensorSettings(), setpoint=_HOVER, **kwargs):
    return quadrotor_system(
        x500_airframe(),
        x500.propulsion(),
        x500.battery(),
        position_setpoint=setpoint,
        q0=[*_HOVER, 1.0, 0.0, 0.0, 0.0],
        sensors=settings,
        **kwargs,
    )


def _fly(system, t_end, key=None, signals=None):
    nav = system.navigation
    recorded = {
        "q": system.body.output_ports[0],
        "qd": system.body.output_ports[1],
        "x": nav.estimator.output_ports[0],
        "covariance": nav.estimator.output_ports[1],
        "saturation": system.allocator.output_ports[1],
        **(signals or {}),
    }
    result = jaxonomy.simulate(
        system.diagram,
        system.context(key),
        (0.0, t_end),
        options=_options(t_end, buffer_length=80_000),
        recorded_signals=recorded,
    )
    assert np.asarray(result.time)[-1] == pytest.approx(t_end)
    return np.asarray(result.time), {
        k: np.asarray(v) for k, v in result.outputs.items()
    }


def _sweep(system, t_end, n_keys=16):
    """True positions ``(n_keys, steps, 3)`` every 20 ms, one flight per key."""
    contexts = [system.context(jax.random.PRNGKey(seed)) for seed in range(n_keys)]
    batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *contexts)

    def run(context):
        result = jaxonomy.simulate(
            system.diagram,
            context,
            (0.0, t_end),
            options=_options(t_end),
            recorded_signals={"q": system.body.output_ports[0]},
            results_options=ResultsOptions(
                mode=ResultsMode.fixed_interval, fixed_results_interval=0.02
            ),
            postprocess=False,
        )
        return result.time, result.outputs["q"]

    time, q = map(np.asarray, jax.jit(jax.vmap(run))(batch))
    np.testing.assert_allclose(time[:, -1], t_end)
    assert len({row.tobytes() for row in q}) == n_keys
    return time[0], q[:, :, :3]


# --- the parts ----------------------------------------------------------------


def test_the_ideal_sensor_values_of_a_tilted_vehicle():
    half = math.radians(30.0) / 2.0
    q = jnp.array([1.0, 2.0, 3.0, math.cos(half), math.sin(half), 0.0, 0.0])
    qd = jnp.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    field = jnp.array([2e-5, 0.0, -4e-5])
    truth = SensorTruth(2.0, field)
    builder = jaxonomy.DiagramBuilder()
    builder.add(truth)
    for value, port in zip(
        (q, qd, jnp.array([0.0, 0.0, 2.0 * _G, 0.0, 0.0, 0.0])), truth.input_ports
    ):
        source = builder.add(Constant(value, name=f"in_{port.name}"))
        builder.connect(source.output_ports[0], port)
    context = builder.build().create_context()
    read = {p.name: np.asarray(p.eval(context)) for p in truth.output_ports}
    rotation = np.asarray(quat_to_matrix(q[3:]))
    # Thrust m·g straight up in the world: an accelerometer reads g, tilted.
    np.testing.assert_allclose(read["specific_force"], rotation.T @ [0, 0, _G])
    np.testing.assert_allclose(read["field"], rotation.T @ np.asarray(field))
    np.testing.assert_allclose(read["rate"], qd[3:])
    np.testing.assert_allclose(read["position"], q[:3])
    np.testing.assert_allclose(read["velocity"], qd[:3])
    assert read["altitude"] == 3.0
    for port in truth.input_ports + truth.output_ports:
        if port.name not in ("q", "qd", "force"):
            assert port.units is not None, port.name


def test_the_accelerometer_truth_is_the_acceleration_that_happens():
    """In a manoeuvre, the specific force agrees with the derivative of the true
    velocity plus gravity, turned into the body."""
    system = _system(setpoint=_HOVER + [2.0, -1.0, 0.5])
    time, out = _fly(
        system,
        2.0,
        signals={"f": system.navigation.truth.output_ports[0]},
    )
    grid = np.arange(0.2, 1.9, 0.05)
    step = 0.01

    def at(values, moments):
        return np.stack(
            [np.interp(moments, time, values[:, i]) for i in range(values.shape[1])], 1
        )

    acceleration = (
        at(out["qd"][:, :3], grid + step) - at(out["qd"][:, :3], grid - step)
    ) / (2 * step)
    attitude = at(out["q"][:, 3:7], grid)
    expected = np.stack(
        [
            np.asarray(quat_to_matrix(jnp.asarray(quat / np.linalg.norm(quat)))).T
            @ (a + [0.0, 0.0, _G])
            for quat, a in zip(attitude, acceleration)
        ]
    )
    got = at(out["f"], grid)
    assert np.abs(got - expected).max() < 0.15
    assert np.ptp(got[:, 2]) > 0.5  # there was something to measure


def test_the_process_model_is_the_strapdown_equations():
    x = jnp.zeros(17).at[6].set(1.0)
    still = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, _G])
    np.testing.assert_allclose(strapdown(x, still, 0.1), x, atol=1e-15)
    # A yaw rate turns the quaternion by rate·dt; the bias is taken off first.
    biased = x.at[10:13].set(jnp.array([0.0, 0.0, 0.5]))
    turned = strapdown(biased, still.at[2].set(1.5), 0.1)
    np.testing.assert_allclose(
        turned[6:10], [math.cos(0.05), 0.0, 0.0, math.sin(0.05)], atol=1e-12
    )
    # A forward specific force accelerates; the accel bias is taken off first.
    pushed = strapdown(x.at[13].set(1.0), still.at[3].set(3.0), 0.1)
    np.testing.assert_allclose(pushed[3:6], [0.2, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(pushed[0:3], [0.01, 0.0, 0.0], atol=1e-12)


class _Log(LeafSystem):
    """Keeps what a block updating at the filter's rate sees of the stack."""

    def __init__(self, dt, steps):
        super().__init__(name="log")
        self.declare_input_port(name="y")
        self.declare_input_port(name="valid")
        self.declare_discrete_state(default_value=jnp.full((steps, 3), jnp.nan))
        self.declare_periodic_update(self._update, period=dt, offset=0.0)
        self.dt = dt

    def _update(self, time, state, y, valid, **params):
        step = jnp.round(time / self.dt).astype(jnp.int32)
        row = jnp.where(valid[jnp.array([0, 6, 7])], y[jnp.array([0, 6, 7])], jnp.nan)
        return state.discrete_state.at[step].set(row)


class _Clock(LeafSystem):
    """Three signals that are all the time, as position, velocity and field."""

    def __init__(self):
        super().__init__(name="clock")
        self.declare_output_port(
            lambda t, s, **p: jnp.full(3, t),
            default_value=jnp.zeros(3),
            requires_inputs=False,
        )


def test_each_sample_is_used_once_at_the_first_step_that_sees_it():
    """GNSS, barometer and magnetometer sampling a ramp: the filter's inputs
    carry every sample exactly once."""
    from jaxterity.flight.navigation import SampledNoise

    settings = SensorSettings()
    dt = 1.0 / settings.imu_rate_hz
    t_end = 0.5
    steps = int(round(t_end / dt)) + 1
    builder = jaxonomy.DiagramBuilder()
    clock = builder.add(_Clock())
    height = builder.add(_First(name="height"))
    gnss = builder.add(GNSS(dt=0.1, dropouts=[(0.25, 0.35)]))
    baro = builder.add(Barometer(dt=0.02))
    mag = builder.add(SampledNoise(3, 0.02, 0.0, unit="T", name="mag_noise"))
    stack = builder.add(MeasurementStack(settings))
    log = builder.add(_Log(dt, steps))
    ramp = clock.output_ports[0]
    for source, destination in (
        (ramp, gnss.input_ports[0]),
        (ramp, gnss.input_ports[1]),
        (ramp, height.input_ports[0]),
        (height.output_ports[0], baro.input_ports[0]),
        (ramp, mag.input_ports[0]),
        (gnss.output_ports[0], stack.input_ports[0]),
        (gnss.output_ports[1], stack.input_ports[1]),
        (gnss.output_ports[2], stack.input_ports[2]),
        (baro.output_ports[0], stack.input_ports[3]),
        (mag.output_ports[0], stack.input_ports[4]),
        (stack.output_ports[0], log.input_ports[0]),
        (stack.output_ports[1], log.input_ports[1]),
    ):
        builder.connect(source, destination)
    diagram = builder.build()
    result = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end + dt / 2),
        options=_options(t_end + dt, return_context=True),
    )
    seen = np.asarray(result.context[log.system_id].discrete_state)

    def used(column):
        """The values consumed, and how old each was when consumed."""
        taken = ~np.isnan(seen[:, column])
        return seen[taken, column], np.flatnonzero(taken) * dt - seen[taken, column]

    # GNSS at 10 Hz, the sample at 0.3 s lost in the dropout; each fix is used
    # one filter step after it was measured, as soon as it can be seen.
    values, age = used(0)
    np.testing.assert_allclose(values, [0.0, 0.1, 0.2, 0.4], atol=1e-9)
    np.testing.assert_allclose(age, dt, atol=1e-9)
    # The barometer likewise; the magnetometer's sample is used at once. The
    # last samples may fall on the last step.
    for column, delay in ((1, dt), (2, 0.0)):
        values, age = used(column)
        np.testing.assert_allclose(values[:24], np.arange(24) * 0.02, atol=1e-9)
        np.testing.assert_allclose(age[:24], delay, atol=1e-9)


class _First(LeafSystem):
    def __init__(self, *, name):
        super().__init__(name=name)
        self.declare_input_port(name="vector")
        self.declare_output_port(
            lambda t, s, u, **p: u[0], default_value=jnp.asarray(0.0)
        )


def test_the_sampled_noise_has_its_stated_size_and_follows_the_key():
    from jaxterity.flight.navigation import SampledNoise
    from jaxterity.sensors._noise import block_key

    builder = jaxonomy.DiagramBuilder()
    still = builder.add(Constant(jnp.array([1.0, -2.0, 0.5])))
    sampled = builder.add(SampledNoise(3, 0.004, 0.005, unit="rad/s"))
    builder.connect(still.output_ports[0], sampled.input_ports[0])
    diagram = builder.build()

    def readings(seed):
        context = diagram.create_context()
        block = context[sampled.system_id].with_parameter(
            "noise_key", block_key(jax.random.PRNGKey(seed), sampled.name)
        )
        result = jaxonomy.simulate(
            diagram,
            context.with_subcontext(sampled.system_id, block),
            (0.0, 8.0),
            options=_options(8.0),
            recorded_signals={"r": sampled.output_ports[0]},
            results_options=ResultsOptions(
                mode=ResultsMode.fixed_interval, fixed_results_interval=0.004
            ),
        )
        return np.asarray(result.outputs["r"])

    error = readings(0) - np.array([1.0, -2.0, 0.5])
    assert error.shape == (2001, 3)
    np.testing.assert_allclose(error.std(axis=0), 0.005, rtol=0.05)
    np.testing.assert_allclose(error.mean(axis=0), 0.0, atol=5e-4)
    assert np.abs(np.corrcoef(error[1:, 0], error[:-1, 0])[0, 1]) < 0.1  # white
    np.testing.assert_array_equal(readings(0), readings(0))
    assert not np.array_equal(readings(0), readings(1))


def test_settings_whose_rates_do_not_divide_are_refused():
    with pytest.raises(JaxterityError, match="gnss_rate_hz"):
        SensorSettings(gnss_rate_hz=7.0)
    with pytest.raises(JaxterityError, match="baro_noise"):
        SensorSettings(baro_noise=-1.0)


@pytest.mark.parametrize(
    "change",
    [
        {"imu_rate_hz": 0.0},
        {"gnss_rate_hz": 0.0},
        {"baro_noise": math.inf},
        {"gyro_bias": (math.nan, 0.0, 0.0)},
        {"magnetic_field": (math.inf, 0.0, 0.0)},
        {"baro_bias": math.nan},
        {"gnss_latency": -0.1},
    ],
)
def test_settings_out_of_range_are_refused(change):
    with pytest.raises(JaxterityError, match=next(iter(change))):
        SensorSettings(**change)


def test_a_typed_run_key_seeds_the_sensors_as_its_raw_key_does(estimated):
    def seeds(key):
        context = estimated.context(key)
        blocks = estimated.navigation
        return [
            np.asarray(context[block.system_id].parameters["noise_key"])
            for block in (blocks.gyro, blocks.gnss, blocks.barometer)
        ]

    np.testing.assert_array_equal(
        seeds(jax.random.key(5)), seeds(jax.random.PRNGKey(5))
    )
    with pytest.raises(JaxterityError, match="key"):
        estimated.context(jax.random.key(5, impl="rbg"))


def test_every_port_of_the_sensor_blocks_has_a_unit(estimated):
    blocks = estimated.navigation
    mixed = {"q", "qd", "force", "x", "y"}  # more than one unit in one vector
    for block in (
        blocks.truth,
        blocks.gyro,
        blocks.accel,
        blocks.mag,
        blocks.measurements,
        blocks.estimate,
    ):
        for port in (*block.input_ports, *block.output_ports):
            if port.name not in mixed:
                assert port.units is not None, (block.name, port.name)


# --- flying on the estimate ---------------------------------------------------


@pytest.fixture(scope="module")
def estimated():
    return _system()


def test_hover_on_the_estimate_across_16_keys(estimated):
    """20 s: within 0.6 m of the setpoint, rms under 0.3 m."""
    _, p = _sweep(estimated, 20.0)
    error = np.linalg.norm(p - _HOVER, axis=2)
    assert error.max() < 0.6
    assert np.sqrt(np.mean(error**2, axis=1)).max() < 0.3
    assert error.max() > 0.15  # it flies on noisy estimates, not on the truth


def test_a_one_metre_step_on_the_estimate_across_16_keys():
    """Overshoot under 0.35 m and, after 6 s, within 0.4 m of the target."""
    target = _HOVER + [1.0, 0.0, 0.0]
    time, p = _sweep(_system(setpoint=target), 15.0)
    assert (p[:, :, 0] - target[0]).max() < 0.35
    assert np.linalg.norm(p[:, time > 6.0] - target, axis=2).max() < 0.4


def test_a_five_second_gnss_dropout_is_flown_through_across_16_keys():
    """Fixes lost from 10 s to 15 s: while they are, the vehicle stays within
    1.2 m horizontally and 0.3 m vertically of its setpoint."""
    time, p = _sweep(_system(SensorSettings(gnss_dropouts=[(10.0, 15.0)])), 20.0)
    lost = (time >= 10.0) & (time <= 15.2)
    error = p[:, lost] - _HOVER
    assert np.linalg.norm(error[:, :, :2], axis=2).max() < 1.2
    assert np.abs(error[:, :, 2]).max() < 0.3
    assert np.linalg.norm(p - _HOVER, axis=2).max() < 1.2


def test_the_estimate_stays_inside_its_three_sigma_band():
    """A seeded flight through a 5 s dropout: position, velocity and attitude
    errors inside three standard deviations in at least 99 % of samples, with a
    band that is not vacuous and grows while the fixes are lost."""
    system = _system(SensorSettings(gnss_dropouts=[(10.0, 15.0)]))
    time, out = _fly(system, 20.0, jax.random.PRNGKey(1))
    x, covariance = out["x"], out["covariance"]
    variance = np.stack([covariance[:, i, i] for i in range(6)], axis=1)
    errors = {
        "position": (x[:, 0:3] - out["q"][:, 0:3], 3 * np.sqrt(variance[:, 0:3])),
        "velocity": (x[:, 3:6] - out["qd"][:, 0:3], 3 * np.sqrt(variance[:, 3:6])),
    }
    rows = slice(None, None, 10)
    error = jax.vmap(attitude_error)(jnp.asarray(x[rows]), out["q"][rows, 3:7])
    spread = jax.vmap(attitude_covariance)(
        jnp.asarray(x[rows]), jnp.asarray(covariance[rows])
    )
    errors["attitude"] = (
        np.asarray(error),
        3 * np.sqrt(np.stack([np.asarray(spread)[:, i, i] for i in range(3)], 1)),
    )
    for name, (error, band) in errors.items():
        inside = np.mean(np.abs(error) < band, axis=0)
        assert inside.min() > 0.99, (name, inside)
        # Some of the band is used: it is not just very wide.
        assert np.max(np.abs(error) / band) > 0.4, name
    band = errors["position"][1]
    assert np.all(band[-1] < 0.4)  # m
    assert np.all(errors["velocity"][1][-1] < 0.15)  # m/s
    assert np.degrees(errors["attitude"][1][-1]).max() < 5.0
    horizontal = np.interp([9.9, 15.0], time, band[:, 0])
    assert horizontal[1] > 2 * horizontal[0]
    # And it learnt the biases it can observe.
    np.testing.assert_allclose(x[-1, 10:13], SensorSettings().gyro_bias, atol=2e-3)
    assert x[-1, 16] == pytest.approx(SensorSettings().baro_bias, abs=0.2)
    assert not np.any(out["saturation"])


def test_one_key_gives_one_flight_on_the_sensors(estimated):
    def run(seed):
        return _fly(estimated, 1.0, jax.random.PRNGKey(seed))[1]["q"]

    assert_deterministic(lambda: run(3), label="X500 on its sensors")
    assert not np.array_equal(run(3)[-1], run(4)[-1])


def test_flying_on_the_sensors_with_wind_holds_across_16_keys():
    from jaxterity.flight import Wind

    wind = Wind(speed=5.0, from_direction=math.pi / 4)
    _, p = _sweep(_system(wind=wind), 20.0)
    error = np.linalg.norm(p - _HOVER, axis=2)
    assert error.max() < 0.7
    assert np.sqrt(np.mean(error**2, axis=1)).max() < 0.35
