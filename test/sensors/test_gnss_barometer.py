# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""GNSS receiver and barometric altimeter.

Timing is checked on truth that ramps with time, so a reading says which
instant it was measured at. Noise statistics are checked on still truth over
long seeded runs, against the configured values.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy.library import Constant, FeedthroughBlock, Integrator, Ramp

from jaxterity.data import BarometerTelemetry, GNSSTelemetry
from jaxterity.errors import CalibrationError
from jaxterity.sensors import GNSS, Barometer
from jaxterity.testing import tolerances as tol
from jaxterity.testing.determinism import assert_deterministic

POSITION = np.array([10.0, -4.0, 25.0])
VELOCITY = np.array([1.0, 0.5, -0.25])


def _run(sensors, stop_time, *, start_time=0.0, moving=False, integrator=False):
    """Feed every sensor still or ramping truth; return times and outputs.

    ``moving`` makes position ``POSITION + t·VELOCITY`` and altitude follow its
    third component.
    """
    builder = jaxonomy.DiagramBuilder()
    velocity = builder.add(Constant(jnp.asarray(VELOCITY), name="true_velocity"))
    if moving:
        clock = builder.add(
            Ramp(start_value=0.0, slope=1.0, start_time=0.0, name="clock")
        )
        position = builder.add(
            FeedthroughBlock(
                lambda t: jnp.asarray(POSITION) + t * jnp.asarray(VELOCITY),
                name="true_position",
            )
        )
        builder.connect(clock.output_ports[0], position.input_ports[0])
    else:
        position = builder.add(Constant(jnp.asarray(POSITION), name="true_position"))
    altitude = builder.add(FeedthroughBlock(lambda p: p[2], name="true_altitude"))
    builder.connect(position.output_ports[0], altitude.input_ports[0])
    if integrator:
        # A fast continuous state, so the solver takes steps between samples.
        rate = builder.add(Constant(1.0, name="rate"))
        spin = builder.add(Integrator(0.0, name="spin"))
        builder.connect(rate.output_ports[0], spin.input_ports[0])

    recorded = {}
    for sensor in sensors:
        block = builder.add(sensor)
        if isinstance(sensor, GNSS):
            builder.connect(position.output_ports[0], block.input_ports[0])
            builder.connect(velocity.output_ports[0], block.input_ports[1])
        else:
            builder.connect(altitude.output_ports[0], block.input_ports[0])
        for port in block.output_ports:
            recorded[f"{block.name}.{port.name}"] = port
    diagram = builder.build()
    result = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (start_time, stop_time),
        recorded_signals=recorded,
    )
    outputs = {name: np.asarray(value) for name, value in result.outputs.items()}
    return np.asarray(result.time), outputs


def _at_samples(time, values, dt):
    """The recorded value at each sample instant ``k·dt`` (the last, if repeated)."""
    index = np.round(time / dt)
    on_grid = np.abs(time - index * dt) < 1e-9
    chosen = {int(k): i for i, k in enumerate(index) if on_grid[i]}
    assert sorted(chosen) == list(range(len(chosen))), "a sample instant is missing"
    return values[[chosen[k] for k in range(len(chosen))]]


def test_fix_arrives_latency_after_it_was_measured():
    dt = 0.1
    time, out = _run([GNSS(dt=dt, latency_s=0.2)], 1.0, moving=True)
    position = _at_samples(time, out["gnss.position_reading"], dt)
    velocity = _at_samples(time, out["gnss.velocity_reading"], dt)
    valid = _at_samples(time, out["gnss.valid"], dt)

    np.testing.assert_array_equal(valid[:2], 0.0)  # nothing has arrived yet
    np.testing.assert_array_equal(valid[2:], 1.0)
    measured_at = dt * (np.arange(2, len(position)) - 2)
    atol = tol.atol("sensor_reading", "rk4", "float64")
    np.testing.assert_allclose(
        position[2:], POSITION + measured_at[:, None] * VELOCITY, atol=atol
    )
    np.testing.assert_allclose(velocity[2:] - VELOCITY, 0.0, atol=atol)


def test_dropout_holds_the_last_fix_and_flags_it():
    dt = 0.1
    time, out = _run(
        [GNSS(dt=dt, latency_s=0.2, dropouts=[(0.5, 0.8)])], 1.5, moving=True
    )
    position = _at_samples(time, out["gnss.position_reading"], dt)
    valid = _at_samples(time, out["gnss.valid"], dt)

    # Fixes measured at 0.5, 0.6 and 0.7 s are lost: they would have arrived at
    # samples 7, 8 and 9. The one measured at 0.4 s stays on the output.
    np.testing.assert_array_equal(valid[2:7], 1.0)
    np.testing.assert_array_equal(valid[7:10], 0.0)
    np.testing.assert_array_equal(valid[10:], 1.0)
    for k in (7, 8, 9):
        np.testing.assert_array_equal(position[k], position[6])
    atol = tol.atol("sensor_reading", "rk4", "float64")
    np.testing.assert_allclose(position[6], POSITION + 0.4 * VELOCITY, atol=atol)
    np.testing.assert_allclose(position[10], POSITION + 0.8 * VELOCITY, atol=atol)


def test_an_outage_may_last_for_the_rest_of_the_run():
    time, out = _run([GNSS(dt=0.1, dropouts=[(0.5, float("inf"))])], 1.0, moving=True)
    valid = _at_samples(time, out["gnss.valid"], 0.1)
    np.testing.assert_array_equal(valid[:5], 1.0)
    np.testing.assert_array_equal(valid[5:], 0.0)


def test_a_run_that_starts_late_starts_the_sensors_there():
    dt = 0.1
    time, out = _run(
        [GNSS(dt=dt, latency_s=0.2, bias_position=3.0), Barometer(dt=dt, bias=2.0)],
        6.0,
        start_time=5.0,
        moving=True,
    )
    index = np.round((time - 5.0) / dt).astype(int)
    first = {int(k): i for i, k in enumerate(index)}
    rows = [first[k] for k in range(len(first))]
    valid = out["gnss.valid"][rows]
    position = out["gnss.position_reading"][rows]
    altitude = out["barometer.altitude_reading"][rows]
    atol = tol.atol("sensor_reading", "rk4", "float64")

    # Nothing measured before the run began can arrive, and the bias is there.
    np.testing.assert_array_equal(valid[:2], 0.0)
    np.testing.assert_array_equal(valid[2:], 1.0)
    np.testing.assert_allclose(position[2], POSITION + 5.0 * VELOCITY + 3.0, atol=atol)
    np.testing.assert_allclose(
        altitude[0], POSITION[2] + 5.0 * VELOCITY[2] + 2.0, atol=atol
    )


def test_gnss_noise_matches_what_was_configured():
    dt, n = 0.1, 5000
    sigma_p = np.array([0.8, 0.8, 1.5])
    sigma_v = np.array([0.1, 0.1, 0.2])
    bias = np.array([0.5, -0.3, 1.0])
    gnss = GNSS(
        dt=dt,
        noise_std_position=sigma_p,
        noise_std_velocity=sigma_v,
        bias_position=bias,
        key=jax.random.PRNGKey(7),
    )
    time, out = _run([gnss], dt * (n - 1))
    position = _at_samples(time, out["gnss.position_reading"], dt) - POSITION
    velocity = _at_samples(time, out["gnss.velocity_reading"], dt) - VELOCITY
    assert len(position) == n

    # Four standard errors: σ/√n for a mean, σ/√(2n) for a standard deviation.
    mean_bound = 4.0 / np.sqrt(n)
    std_bound = 4.0 / np.sqrt(2 * n)
    assert np.all(np.abs(position.mean(axis=0) - bias) < mean_bound * sigma_p)
    assert np.all(np.abs(velocity.mean(axis=0)) < mean_bound * sigma_v)
    assert np.all(np.abs(position.std(axis=0) / sigma_p - 1.0) < std_bound)
    assert np.all(np.abs(velocity.std(axis=0) / sigma_v - 1.0) < std_bound)
    # White: neighbouring samples are uncorrelated.
    residual = position - position.mean(axis=0)
    lag_one = (residual[1:] * residual[:-1]).mean(axis=0) / residual.var(axis=0)
    assert np.all(np.abs(lag_one) < mean_bound)


def test_biases_walk_at_the_configured_density():
    dt, n = 0.1, 5000
    gnss_walk, baro_walk = np.array([0.05, 0.05, 0.1]), 0.02
    time, out = _run(
        [
            GNSS(dt=dt, bias_position=1.0, bias_walk_position=gnss_walk),
            Barometer(dt=dt, bias=2.0, bias_walk=baro_walk),
        ],
        dt * (n - 1),
    )
    position = _at_samples(time, out["gnss.position_reading"], dt) - POSITION
    altitude = _at_samples(time, out["barometer.altitude_reading"], dt) - POSITION[2]
    atol = tol.atol("sensor_reading", "rk4", "float64")

    np.testing.assert_allclose(position[0], 1.0, atol=atol)  # starts at the bias
    np.testing.assert_allclose(altitude[0], 2.0, atol=atol)
    std_bound = 4.0 / np.sqrt(2 * (n - 1))
    steps = np.diff(position, axis=0)
    assert np.all(np.abs(steps.std(axis=0) / (gnss_walk * np.sqrt(dt)) - 1) < std_bound)
    assert abs(np.diff(altitude).std() / (baro_walk * np.sqrt(dt)) - 1) < std_bound


def test_barometer_noise_matches_what_was_configured():
    dt, n, sigma = 0.02, 5000, 0.2
    time, out = _run(
        [Barometer(dt=dt, noise_std=sigma, bias=-1.5, key=jax.random.PRNGKey(3))],
        dt * (n - 1),
    )
    error = _at_samples(time, out["barometer.altitude_reading"], dt) - POSITION[2]
    assert len(error) == n
    assert abs(error.mean() - (-1.5)) < 4.0 * sigma / np.sqrt(n)
    assert abs(error.std() / sigma - 1.0) < 4.0 / np.sqrt(2 * n)


def _noisy(seed, **names):
    key = jax.random.PRNGKey(seed)
    return [
        GNSS(
            dt=0.1,
            noise_std_position=1.0,
            noise_std_velocity=0.1,
            bias_walk_position=0.1,
            latency_s=0.1,
            key=key,
            name=names.get("gnss", "gnss"),
        ),
        Barometer(
            dt=0.1,
            noise_std=0.2,
            bias_walk=0.05,
            key=key,
            name=names.get("barometer", "barometer"),
        ),
    ]


def _trace(sensors, **kwargs):
    time, out = _run(sensors, 4.0, **kwargs)
    columns = [_at_samples(time, value, 0.1) for value in out.values()]
    return np.column_stack(columns)


def test_same_seed_gives_identical_output():
    first = assert_deterministic(lambda: _trace(_noisy(11)), label="gnss+baro")
    assert not np.array_equal(first, _trace(_noisy(12)))


def test_noise_does_not_depend_on_how_the_solver_stepped():
    atol = tol.atol("sensor_reading", "rk4", "float64")
    np.testing.assert_allclose(
        _trace(_noisy(11), integrator=True), _trace(_noisy(11)), atol=atol
    )


def test_two_sensors_on_one_key_draw_independently():
    n = 2000
    key = jax.random.PRNGKey(0)
    time, out = _run(
        [
            Barometer(dt=0.1, noise_std=1.0, key=key, name="left"),
            Barometer(dt=0.1, noise_std=1.0, key=key, name="right"),
        ],
        0.1 * (n - 1),
    )
    left = _at_samples(time, out["left.altitude_reading"], 0.1)
    right = _at_samples(time, out["right.altitude_reading"], 0.1)
    assert abs(np.corrcoef(left, right)[0, 1]) < 4.0 / np.sqrt(n)


def test_seeded_run_matches_its_golden():
    trace = _trace(_noisy(2024), moving=True)
    path = Path(__file__).with_name("golden_gnss_barometer.npz")
    if os.environ.get("JAXTERITY_REGEN_GOLDEN"):
        np.savez(path, trace=trace)
        pytest.skip("regenerated the GNSS and barometer golden")
    np.testing.assert_allclose(
        trace,
        np.load(path)["trace"],
        atol=tol.atol("sensor_reading", "rk4", "float64"),
    )


def _still(n, rate, **channels):
    return dict(time=np.arange(n) / rate, sample_rate_hz=rate, **channels)


def test_validate_accepts_a_matching_trace_and_flags_a_wrong_one():
    rng = np.random.default_rng(0)
    n = 4000
    trace = GNSSTelemetry(
        **_still(
            n,
            10.0,
            frame="world",
            position=POSITION + rng.normal(0.0, 0.8, (n, 3)),
            velocity=rng.normal(0.0, 0.1, (n, 3)),
        )
    )
    assert GNSS(noise_std_position=0.8, noise_std_velocity=0.1).validate(trace).ok
    noisy = GNSS(noise_std_position=3.0, noise_std_velocity=0.1).validate(trace)
    assert [w.split(":")[0] for w in noisy.warnings] == ["position noise"]
    quiet = GNSS(noise_std_position=0.8).validate(trace)
    assert [w.split(":")[0] for w in quiet.warnings] == ["velocity noise"]

    moving = trace.model_copy(update={"velocity": trace.velocity + 0.5})
    report = GNSS(noise_std_position=0.8, noise_std_velocity=0.1).validate(moving)
    assert any("mean velocity" in w for w in report.warnings)

    altitude = BarometerTelemetry(
        **_still(n, 50.0, altitude=25.0 + rng.normal(0.0, 0.2, n))
    )
    assert Barometer(noise_std=0.2).validate(altitude).ok
    assert not Barometer(noise_std=1.0).validate(altitude).ok
    short = BarometerTelemetry(**_still(20, 50.0, altitude=rng.normal(0.0, 0.2, 20)))
    assert "too few" in Barometer(noise_std=0.2).validate(short).warnings[0]


@pytest.mark.parametrize(
    "build",
    [
        lambda: GNSS(dt=0.0),
        lambda: Barometer(dt=-0.1),
        lambda: GNSS(latency_s=-0.1),
        lambda: GNSS(latency_s=float("inf")),
        lambda: GNSS(dropouts=[(2.0, 1.0)]),
        lambda: GNSS(dropouts=[(-1.0, 1.0)]),
    ],
)
def test_impossible_timing_is_refused(build):
    with pytest.raises(CalibrationError):
        build()


def test_sensors_declare_their_parameters():
    assert GNSS.uncalibrated().parameter_spec().identifiable == (
        "noise_std_position",
        "noise_std_velocity",
        "bias_position",
        "bias_walk_position",
    )
    assert Barometer.uncalibrated().parameter_spec().identifiable == (
        "noise_std",
        "bias",
        "bias_walk",
    )


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg"])
@pytest.mark.parametrize("sensor", [GNSS, Barometer])
def test_a_typed_key_is_taken(sensor, impl):
    def readings(key):
        noise = {"noise_std_position" if sensor is GNSS else "noise_std": 1.0}
        block = sensor(key=key, **noise)
        port = "position_reading" if sensor is GNSS else "altitude_reading"
        return _run([block], 1.0)[1][f"{block.name}.{port}"]

    typed = readings(jax.random.key(3, impl=impl))
    np.testing.assert_array_equal(typed, readings(jax.random.key(3, impl=impl)))
    assert not np.array_equal(typed, readings(jax.random.key(4, impl=impl)))
    if impl == "threefry2x32":  # the stream of the raw key of the same seed
        np.testing.assert_array_equal(typed, readings(jax.random.PRNGKey(3)))
