# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Calibrating a multirotor from its own flight, on planted truths.

The X500 flies the identification plan in simulation with its true parameters
planted away from the nominal ones its controllers use, on its sensors, away
from the default start: another place, heading, charge and field elevation.
The recipe must recover what was planted. Simulation only.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("mujoco")

from jaxterity.actuators.rotor import (  # noqa: E402
    rotor_drag_wrench,
    rotor_wrench,
)
from jaxterity.calibrate import (  # noqa: E402
    PX4_TOPICS,
    EscNoise,
    multirotor_prediction_error,
    px4_telemetry,
    read_ulog,
    simulate_identification_flight,
)
from jaxterity.data import GNSSTelemetry, MultirotorTelemetry  # noqa: E402
from jaxterity.errors import (  # noqa: E402
    CalibrationError,
    JaxterityError,
    SchemaError,
)
from jaxterity.flight import (  # noqa: E402
    ExcitationSource,
    ManoeuvrePlan,
    SensorSettings,
    identification_plan,
    quadrotor_system,
    validation_plan,
    x500_airframe,
)
from jaxterity.flight.environment import (  # noqa: E402
    frd_to_body,
    ned_to_world,
    px4_attitude_to_world,
)
from jaxterity.flight.propulsion import open_circuit_voltage  # noqa: E402
from jaxterity.robot._rotation import quat_to_matrix  # noqa: E402
from jaxterity.sysid import (  # noqa: E402
    INFORMED_BELOW,
    MULTIROTOR_PARAMETERS,
    MultirotorRecipe,
    SysidResult,
    _multirotor,
    fitted_multirotor,
)
from jaxterity.zoo import x500  # noqa: E402

AIR, UNIT, PACK = x500_airframe(), x500.propulsion(), x500.battery()
RECIPE = MultirotorRecipe(AIR, UNIT, PACK)

# Away from every default.
START = dict(start=(5.0, -3.0, 40.0), yaw0=0.7, soc0=0.9, field_elevation=300.0)
SEEDS = range(16)

NOMINAL = {
    "thrust_constant": float(np.mean(np.asarray(AIR.rotors.k_f))),
    "torque_constant": float(np.mean(np.asarray(AIR.rotors.k_m))),
    "motor_inertia": float(UNIT.inertia),
    "drag_coefficient": float(AIR.drag_coefficient),
    "inertia_xx": float(AIR.inertia[0]),
    "inertia_yy": float(AIR.inertia[1]),
    "inertia_zz": float(AIR.inertia[2]),
    "pack_resistance": float(PACK.resistance),
}
PLANTED = {
    "thrust_constant": 0.92,
    "torque_constant": 1.10,
    "motor_inertia": 1.40,
    "drag_coefficient": 2.00,
    "inertia_xx": 1.15,
    "inertia_yy": 1.15,
    "inertia_zz": 1.15,
    "pack_resistance": 1.30,
}
TRUTH = {name: NOMINAL[name] * PLANTED[name] for name in NOMINAL}
# The stated recovery tolerance, a share of the true value, on every seed.
TOLERANCE = {name: 0.015 for name in NOMINAL} | {"inertia_zz": 0.03}
# A 95 % interval may be no wider than this share of the value either side.
HALF_WIDTH = 0.025


def _vehicle(values):
    result = SysidResult(fitted={k: jnp.asarray(v) for k, v in values.items()})
    return fitted_multirotor(result, AIR, UNIT, PACK)


def _fly(values, seed, **kwargs):
    airframe, propulsion, battery = _vehicle(values)
    return simulate_identification_flight(
        AIR,
        UNIT,
        PACK,
        plant=airframe,
        plant_propulsion=propulsion,
        plant_battery=battery,
        key=jax.random.PRNGKey(seed),
        **(START | kwargs),
    )


@pytest.fixture(scope="module")
def planted():
    return [_fly(TRUTH, seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def fits(planted):
    return [RECIPE(telemetry, AIR.robot) for telemetry in planted]


@pytest.fixture(scope="module")
def on_nominal():
    return _fly(NOMINAL, 100)


def _errors(result, truth):
    return {k: float(v) / truth[k] - 1.0 for k, v in result.fitted.items()}


# -- the manoeuvres ------------------------------------------------------


def _within_bounds(telemetry, home):
    up = jax.vmap(quat_to_matrix)(jnp.asarray(telemetry.attitude))[:, 2, 2]
    tilt = np.degrees(np.arccos(np.clip(np.asarray(up), -1.0, 1.0)))
    offset = telemetry.position - np.asarray(home)
    for name, t0, t1 in identification_plan().segments:
        part = (telemetry.time >= t0) & (telemetry.time < t1)
        assert tilt[part].max() < 35.0, name
        assert np.linalg.norm(telemetry.velocity[part], axis=1).max() < 8.0, name
        assert 450.0 < telemetry.rotor_speed[part].min(), name
        assert telemetry.rotor_speed[part].max() < 960.0, name
        assert -1.0 < offset[part, 0].min() and offset[part, 0].max() < 30.0, name
        assert np.abs(offset[part, 1]).max() < 1.0, name
        assert -1.0 < offset[part, 2].min() and offset[part, 2].max() < 9.0, name
    return tilt


def test_every_manoeuvre_stays_inside_the_stated_bounds(on_nominal):
    tilt = _within_bounds(on_nominal, START["start"])
    # They are manoeuvres, not a hover: each bound is approached.
    assert tilt.max() > 20.0
    assert np.linalg.norm(on_nominal.velocity, axis=1).max() > 4.0
    assert np.ptp(on_nominal.rotor_speed) > 250.0


def test_the_excitation_is_a_function_of_time():
    plan = ManoeuvrePlan(
        positions=((0.0, 0.0, 0.0, 0.0), (2.0, 4.0, 0.0, 1.0)),
        yaw=((0.0, 0.0), (2.0, 1.0)),
        doublets=((0.5, 1, 2.0, 0.2),),
    )
    source = ExcitationSource(plan, home=(1.0, 2.0, 3.0), yaw0=0.5)
    context = source.create_context()

    def at(time):
        ctx = context.with_time(time)
        return [np.asarray(port.eval(ctx)) for port in source.output_ports]

    position, heading, rate = at(1.0)
    np.testing.assert_allclose(position, [3.0, 2.0, 3.5])
    assert float(heading) == pytest.approx(1.0)
    np.testing.assert_allclose(rate, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(at(0.6)[2], [0.0, 2.0, 0.0])
    np.testing.assert_allclose(at(0.8)[2], [0.0, -2.0, 0.0])
    np.testing.assert_allclose(at(0.45)[2], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(at(3.0)[0], [5.0, 2.0, 4.0])  # held after the end
    assert plan.duration == 2.0
    assert identification_plan().duration == 45.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(positions=()),
        dict(positions=((0.0, 0.0, 0.0),)),
        dict(positions=((0.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0))),
        dict(positions=((0.0, np.nan, 0.0, 0.0),)),
        dict(positions=((0.0, 0.0, 0.0, 0.0),), yaw=((1.0, 0.0), (0.0, 0.0))),
        dict(positions=((0.0, 0.0, 0.0, 0.0),), doublets=((0.0, 3, 1.0, 0.1),)),
        dict(positions=((0.0, 0.0, 0.0, 0.0),), doublets=((0.0, 0, 1.0, 0.0),)),
        dict(positions=((0.0, 0.0, 0.0, 0.0),), doublets=((0.0, 0, np.inf, 0.1),)),
    ],
)
def test_a_bad_plan_is_refused(kwargs):
    with pytest.raises(JaxterityError):
        ManoeuvrePlan(**kwargs)


def test_an_excitation_is_not_flown_with_a_mission():
    from jaxterity.flight import Mission

    with pytest.raises(JaxterityError, match="one flight mode"):
        quadrotor_system(
            AIR,
            UNIT,
            PACK,
            excitation=identification_plan(),
            mission=Mission(waypoints=((5.0, 0.0, 5.0),)),
        )


# -- recovery -------------------------------------------------------------


def test_planted_values_are_recovered_on_every_seed(fits):
    assert len(fits) == 16
    for seed, result in zip(SEEDS, fits):
        assert set(result.fitted) == set(MULTIROTOR_PARAMETERS)
        assert result.warnings == ()
        assert result.identifiability.identifiable
        for name, error in _errors(result, TRUTH).items():
            assert abs(error) < TOLERANCE[name], (seed, name, error)


def test_the_tolerances_are_far_inside_what_was_planted():
    for name, factor in PLANTED.items():
        assert abs(1.0 / factor - 1.0) > 4.0 * TOLERANCE[name]


def test_the_fit_has_no_bias_to_speak_of(fits):
    # The mean over the seeds is far tighter than any one fit: a bias that the
    # tolerance and the intervals would swallow shows here.
    mean = {name: np.mean([_errors(r, TRUTH)[name] for r in fits]) for name in TRUTH}
    for name, value in mean.items():
        assert abs(value) < (0.006 if name == "inertia_zz" else 0.003), (name, mean)


def test_the_fit_counts_errors_that_correlate(planted, monkeypatch):
    # The estimator's velocity errors last, so the drag is known less well than
    # independent rows would say.
    bare = MultirotorRecipe(AIR, UNIT, PACK, model_error=0.0)
    counted = bare(planted[0], AIR.robot).std_error()["drag_coefficient"]
    monkeypatch.setattr(
        _multirotor,
        "_clustered_covariance",
        lambda residual, jac, clusters: np.zeros((jac.shape[1], jac.shape[1])),
    )
    textbook = bare(planted[0], AIR.robot).std_error()["drag_coefficient"]
    assert textbook > 0.0  # the textbook variance is never given up
    assert counted > 1.4 * textbook


def test_errors_that_correlate_widen_the_covariance():
    # One mean measured by 400 rows whose noise is the same within each block of
    # 20: only 20 of them are independent.
    rng = np.random.default_rng(0)
    jac = np.ones((400, 1))
    clusters = np.repeat(np.arange(20), 20)
    shared = rng.normal(size=20)[clusters]
    clustered = _multirotor._clustered_covariance(shared - shared.mean(), jac, clusters)
    textbook = np.var(shared) / 400
    assert clustered[0, 0] > 10.0 * textbook
    np.testing.assert_allclose(clustered[0, 0], np.var(shared) / 19, rtol=0.05)


def test_the_stated_intervals_cover_the_truth(fits):
    covered = {name: 0 for name in TRUTH}
    for result in fits:
        for name, (low, high) in result.interval(0.95).items():
            covered[name] += low <= TRUTH[name] <= high
            assert (high - low) / 2.0 < HALF_WIDTH * TRUTH[name], name
    assert sum(covered.values()) >= 0.95 * len(fits) * len(TRUTH), covered
    assert min(covered.values()) >= len(fits) - 2, covered


def test_the_intervals_are_not_the_model_error_allowance_alone(planted):
    bare = MultirotorRecipe(AIR, UNIT, PACK, model_error=0.0)
    wide = RECIPE(planted[0], AIR.robot).std_error()
    narrow = bare(planted[0], AIR.robot).std_error()
    for name, value in narrow.items():
        assert 0.0 < value
        np.testing.assert_allclose(
            wide[name] ** 2 - value**2, (0.005 * TRUTH[name]) ** 2, rtol=0.05
        )


def test_a_nominal_truth_stays_nominal(on_nominal):
    result = RECIPE(on_nominal, AIR.robot)
    assert set(result.fitted) == set(MULTIROTOR_PARAMETERS)
    for name, error in _errors(result, NOMINAL).items():
        assert abs(error) < TOLERANCE[name], (name, error)


def test_without_noise_the_values_are_the_truth():
    telemetry = _fly(
        TRUTH,
        0,
        noise=EscNoise(0.0, 0.0, 0.0, 0.0),
        sensors=SensorSettings(
            gyro_noise=0.0,
            accel_noise=0.0,
            gyro_bias=(0.0, 0.0, 0.0),
            accel_bias=(0.0, 0.0, 0.0),
        ),
    )
    errors = _errors(RECIPE(telemetry, AIR.robot), TRUTH)
    for name, error in errors.items():
        assert abs(error) < 0.005, (name, error)


def test_the_mass_is_an_input(planted):
    heavier = RECIPE(planted[0], AIR.robot, {"mass": 1.1 * AIR.mass})
    usual = RECIPE(planted[0], AIR.robot)
    ratio = heavier.fitted["thrust_constant"] / usual.fitted["thrust_constant"]
    assert float(ratio) == pytest.approx(1.1, rel=0.002)


def test_the_result_is_a_sysid_result(planted):
    telemetry = planted[0]
    result = RECIPE(telemetry, AIR.robot)
    assert result.recipe_name == "multirotor" and result.recipe_version == "1"
    assert result.telemetry_hash == telemetry.hash().hex()
    assert result.bounds["inertia_zz"] == (0.0, np.inf)
    assert set(result.residuals) == {
        "force_rms",
        "rate_rms",
        "speed_rms",
        "voltage_rms",
        "mass_kg",
    }
    assert result.residuals["mass_kg"] == pytest.approx(AIR.mass)
    again = RECIPE(telemetry, AIR.robot)
    for name in result.fitted:
        assert float(result.fitted[name]) == float(again.fitted[name])
    assert RECIPE.protocol.required_columns[-2:] == ("rotor_speed", "motor_current")


# -- what the signals cannot tell apart ----------------------------------


def test_each_manoeuvre_informs_what_it_says(planted):
    table = RECIPE.by_segment(planted[0], AIR.robot, identification_plan().segments)
    informs = {
        segment: {n for n, std in values.items() if std <= INFORMED_BELOW}
        for segment, values in table.items()
    }
    always = {
        "thrust_constant",
        "torque_constant",
        "motor_inertia",
        "inertia_xx",
        "inertia_yy",
        "pack_resistance",
    }
    assert informs == {
        "hover": always,
        "vertical steps": always,
        "roll and pitch doublets": always,
        "yaw doublets": always | {"inertia_zz"},
        "forward flight": always | {"drag_coefficient"},
        "climb": always | {"drag_coefficient"},
    }
    # The manoeuvre meant for a parameter says the most about it.
    best = {n: min(table, key=lambda s: table[s][n]) for n in MULTIROTOR_PARAMETERS}
    assert best["drag_coefficient"] == "forward flight"
    assert best["inertia_zz"] == "yaw doublets"
    assert best["thrust_constant"] == "climb"
    assert best["pack_resistance"] == "climb"


def test_without_winding_currents_the_yaw_is_not_fitted(planted):
    result = RECIPE(planted[0].model_copy(update={"motor_current": None}), AIR.robot)
    assert set(result.fitted) == {
        "thrust_constant",
        "drag_coefficient",
        "inertia_xx",
        "inertia_yy",
        "pack_resistance",
    }
    for name, error in _errors(result, TRUTH).items():
        assert abs(error) < TOLERANCE[name], (name, error)
    report = result.identifiability
    assert not report.identifiable and report.rank == 6
    unseen = [dict(direction) for direction in report.null_space]
    assert {"motor_inertia"} in [set(d) for d in unseen]
    ratio = next(d for d in unseen if "inertia_zz" in d)
    assert set(ratio) == {"torque_constant", "inertia_zz"}
    assert ratio["inertia_zz"] == pytest.approx(1.0, rel=1e-6)  # both, together
    assert "winding currents" in " ".join(result.warnings)
    assert "thrust stand" in " ".join(result.warnings)


def test_without_shaft_speeds_only_the_pack_is_fitted(planted):
    gone = {"rotor_speed": None, "motor_current": None}
    result = RECIPE(planted[0].model_copy(update=gone), AIR.robot)
    assert set(result.fitted) == {"pack_resistance"}
    assert abs(_errors(result, TRUTH)["pack_resistance"]) < 0.015
    assert result.identifiability.rank == 1
    assert len(result.identifiability.null_space) == 7
    assert "ESC rpm" in " ".join(result.warnings)


def test_a_flight_that_does_not_excite_a_parameter_leaves_it_out(planted):
    telemetry = planted[0]
    part = (telemetry.time >= 9.0) & (telemetry.time < 15.5)  # roll and pitch
    cut = type(telemetry)(
        time=telemetry.time[part],
        sample_rate_hz=telemetry.sample_rate_hz,
        **{k: v[part] for k, v in telemetry.channel_arrays().items()},
    )
    result = RECIPE(cut, AIR.robot)
    assert "inertia_zz" not in result.fitted
    assert "inertia_xx" in result.fitted
    assert any("inertia_zz is not fitted" in w for w in result.warnings)


def test_a_missing_air_density_is_said(planted):
    result = RECIPE(planted[0].model_copy(update={"air_density": None}), AIR.robot)
    assert any("air density" in w for w in result.warnings)
    # 300 m up the air is about 3 % thinner than the reference: k_f absorbs it.
    error = _errors(result, TRUTH)["thrust_constant"]
    assert -0.04 < error < -0.02


# -- records that are not clean flight -------------------------------------


def _rebuild(telemetry, rows=slice(None), rate=None, **channels):
    arrays = telemetry.channel_arrays() | channels
    return MultirotorTelemetry(
        time=telemetry.time[rows],
        sample_rate_hz=rate or telemetry.sample_rate_hz,
        **{name: array[rows] for name, array in arrays.items()},
    )


def _grounded(telemetry, before, after):
    """``telemetry`` with a stretch at rest on the ground at either end, given as
    ``(seconds, share of the hover speed the rotors turn at)``."""
    hover = np.sqrt(AIR.mass * 9.80665 / (4.0 * float(np.mean(AIR.rotors.k_f))))
    arrays = telemetry.channel_arrays()
    parts = {name: [array] for name, array in arrays.items()}
    for end, (seconds, share) in enumerate((before, after)):
        rows = int(seconds * telemetry.sample_rate_hz)
        speed = share * hover
        torque = float(np.mean(AIR.rotors.k_m)) * speed**2
        at_rest = {
            "accel": [0.0, 0.0, 9.80665],
            "gyro": [0.0, 0.0, 0.0],
            "velocity": [0.0, 0.0, 0.0],
            "rotor_speed": [speed] * 4,
            "motor_current": [torque / float(UNIT.motor_constant)] * 4,
        }
        for name, array in arrays.items():
            held = np.asarray(at_rest.get(name, array[-end]))
            block = np.repeat(held[None], rows, 0)
            parts[name].insert(0 if end == 0 else len(parts[name]), block)
    joined = {name: np.concatenate(blocks) for name, blocks in parts.items()}
    rows = len(joined["accel"])
    return MultirotorTelemetry(
        time=np.arange(1, rows + 1) / telemetry.sample_rate_hz,
        sample_rate_hz=telemetry.sample_rate_hz,
        **joined,
    )


def _close(result, factor=2.0):
    assert set(result.fitted) == set(MULTIROTOR_PARAMETERS)
    for name, error in _errors(result, TRUTH).items():
        assert abs(error) < factor * TOLERANCE[name], (name, error)


def test_the_ground_before_and_after_a_flight_is_left_out(planted):
    flight = planted[0]
    # Spinning short of lift-off for 3 s, stopped for 2 s after the landing.
    record = _grounded(flight, (3.0, 0.5), (2.0, 0.0))
    data, said = RECIPE._data(record, AIR.mass)
    assert data["time"][0] == pytest.approx(3.0 + 0.5, abs=0.15)
    assert data["time"][-1] == pytest.approx(3.0 + flight.time[-1] - 0.5, abs=0.15)
    assert data["start"][0] >= data["time"][0]
    assert data["stop"][-1] <= data["time"][-1]
    assert any("left out" in w and "crop" in w for w in said)
    _close(RECIPE(record, AIR.robot))


def test_a_bad_reading_is_left_out(planted):
    flight = planted[0]
    speed, accel = flight.rotor_speed.copy(), flight.accel.copy()
    # One speed controller silent, and the accelerometer too, each for a moment.
    speed[(flight.time > 10.0) & (flight.time < 10.3), 1] = 0.0
    accel[(flight.time > 26.0) & (flight.time < 26.4)] = 0.0
    record = _rebuild(flight, rotor_speed=speed, accel=accel)
    data, _ = RECIPE._data(record, AIR.mass)
    for low, high in ((10.0, 10.3), (26.0, 26.4)):
        near = (data["time"] > low - 0.45) & (data["time"] < high + 0.45)
        assert not near.any()
    left_out = (flight.n_samples - data["time"].size) * 0.004
    assert left_out == pytest.approx(0.3 + 0.4 + 2 * 2 * 0.5, abs=0.4)
    _close(RECIPE(record, AIR.robot))


def test_a_shaking_accelerometer_is_not_taken_for_the_ground(planted):
    flight = planted[0]
    accel = flight.accel.copy()
    accel[:, 2] += np.random.default_rng(0).normal(0.0, 3.0, flight.n_samples)
    data, said = RECIPE._data(_rebuild(flight, accel=accel), AIR.mass)
    assert data["time"].size == flight.n_samples
    assert not any("left out" in w for w in said)


def test_a_record_with_no_flight_in_it_is_refused(planted):
    rpm = planted[0].rotor_speed * 60.0 / (2.0 * np.pi)  # not rad/s
    with pytest.raises(CalibrationError, match="windows of the record are in flight"):
        RECIPE(_rebuild(planted[0], rotor_speed=rpm), AIR.robot)


def test_a_gap_in_the_time_stamps_is_not_integrated_across(planted):
    flight = planted[0]
    kept = ~((flight.time > 11.0) & (flight.time < 12.0))  # in the doublets
    result = RECIPE(_rebuild(flight, kept), AIR.robot)
    assert any("1 gap(s)" in w and "1.0 s" in w for w in result.warnings)
    _close(result)


def test_a_constant_turning_acceleration_is_not_read_as_inertia(planted):
    # The centre of mass is 5 mm from where the recipe takes the rotors to be.
    shifted = AIR.rotors.position - jnp.array([0.004, -0.003, 0.0])
    rotors = eqx.tree_at(lambda r: r.position, AIR.rotors, shifted)
    result = MultirotorRecipe(AIR._replace(rotors=rotors), UNIT, PACK)(
        planted[0], AIR.robot
    )
    for name in ("inertia_xx", "inertia_yy"):
        assert abs(_errors(result, TRUTH)[name]) < TOLERANCE[name], name
    # About the vertical: one arm bent so that its rotor leans half a degree.
    arm = AIR.rotors.position[0] / jnp.linalg.norm(AIR.rotors.position[0])
    across = jnp.cross(jnp.array([0.0, 0.0, 1.0]), arm)
    lean = jnp.radians(0.5)
    leaning = jnp.sin(lean) * across + jnp.array([0.0, 0.0, jnp.cos(lean)])
    axis = jnp.broadcast_to(AIR.rotors.axis, (4, 3)).at[0].set(leaning)
    rotors = eqx.tree_at(lambda r: r.axis, AIR.rotors, axis)
    bent = MultirotorRecipe(AIR._replace(rotors=rotors), UNIT, PACK)(
        planted[0], AIR.robot
    )
    for name in ("inertia_zz", "torque_constant"):
        assert abs(_errors(bent, TRUTH)[name]) < TOLERANCE["inertia_zz"], name


def test_motors_numbered_wrongly_are_said(planted):
    flight = planted[0]
    order = [1, 0, 2, 3]
    record = _rebuild(
        flight,
        rotor_speed=flight.rotor_speed[:, order],
        motor_current=flight.motor_current[:, order],
    )
    result = RECIPE(record, AIR.robot)
    assert not {"inertia_xx", "inertia_yy"} & set(result.fitted)
    said = " ".join(result.warnings)
    assert "rate_rms is" in said and "motor order" in said
    assert "force_rms is" not in said and "voltage_rms is" not in said


def test_a_value_below_zero_is_not_returned(planted):
    accel = planted[0].accel * np.array([-1.0, -1.0, 1.0])  # drag that pushes
    result = RECIPE(_rebuild(planted[0], accel=accel), AIR.robot)
    assert "drag_coefficient" not in result.fitted
    assert any(
        "drag_coefficient is not fitted" in w and "no positive value" in w
        for w in result.warnings
    )


def test_the_stated_variance_decides_what_is_fitted(planted, monkeypatch):
    original = _multirotor._clustered_covariance

    def loose(residual, jac, clusters):
        covariance = original(residual, jac, clusters)
        if jac.shape[1] == 18:  # all parameters still in: the drag is column 3
            covariance[3, 3] = 0.25
        return covariance

    monkeypatch.setattr(_multirotor, "_clustered_covariance", loose)
    result = RECIPE(planted[0], AIR.robot)
    assert set(result.fitted) == set(MULTIROTOR_PARAMETERS) - {"drag_coefficient"}
    assert any("drag_coefficient is not fitted" in w for w in result.warnings)


def test_the_fitted_vehicle_takes_the_weighed_mass(planted):
    weighed = 1.1 * AIR.mass
    result = RECIPE(planted[0], AIR.robot, {"mass": weighed})
    airframe, _, _ = fitted_multirotor(result, AIR, UNIT, PACK)
    assert airframe.mass == pytest.approx(weighed)
    assert float(airframe.robot.parameters()["x500.mass"]) == pytest.approx(weighed)


def test_a_slow_record_is_said(planted):
    slow = _rebuild(planted[0], slice(None, None, 5), rate=50.0)
    result = RECIPE(slow, AIR.robot)
    assert any("sampled at 50 Hz" in w for w in result.warnings)


@pytest.mark.parametrize(
    "channel, shape, match",
    [
        ("motor_current", (-1, 1), "one column per rotor each"),
        ("pack_voltage", (-1, 1), "pack_voltage must have shape"),
        ("rotor_speed", (-1,), "rotor_speed must have shape"),
    ],
)
def test_a_channel_of_the_wrong_shape_is_refused(planted, channel, shape, match):
    array = getattr(planted[0], channel)
    wrong = array[:, 0] if array.ndim == 2 else array
    with pytest.raises(SchemaError, match=match):
        _rebuild(planted[0], **{channel: wrong.reshape(shape)})


def test_a_current_for_too_few_motors_is_refused(planted):
    one = {"motor_current": planted[0].motor_current[:, :1]}
    with pytest.raises(CalibrationError, match="motor_current has shape"):
        RECIPE(planted[0].model_copy(update=one), AIR.robot)


def test_the_prediction_leaves_out_a_stretch_with_a_gap(planted):
    flight = planted[0]
    model = _vehicle(TRUTH)
    full = multirotor_prediction_error(flight, *model)
    kept = ~((flight.time > 10.1) & (flight.time < 12.1))  # in the doublets
    holed = multirotor_prediction_error(_rebuild(flight, kept), *model)
    assert holed.attitude < 1.5 * full.attitude
    assert holed.position < 1.5 * full.position
    every = (flight.time % 0.8) < 0.6
    with pytest.raises(CalibrationError, match="without a gap"):
        multirotor_prediction_error(_rebuild(flight, every), *model)


@pytest.mark.parametrize("rate", [0.0, -250.0, 2000.0])
def test_a_sample_rate_the_simulation_cannot_record_is_refused(rate):
    with pytest.raises(CalibrationError, match="divide 1000"):
        simulate_identification_flight(AIR, UNIT, PACK, sample_rate_hz=rate)


# -- the rigid body's own terms -------------------------------------------


def _tumble(airframe, duration=3.0, dt=0.0005):
    """A body with three unlike inertias, thrown spinning, rotors held at one
    speed: its rates change through the gyroscopic terms, which a flight of
    single-axis doublets barely touches. Integrated here, with RK4."""
    rotors, drag = airframe.rotors, airframe.drag_coefficient
    inertia = np.asarray(airframe.inertia)
    speeds = np.full(4, 700.0)
    gravity = np.array([0.0, 0.0, -9.80665])

    @jax.jit
    def wrench(velocity, rate):
        return rotor_wrench(rotors, speeds) + rotor_drag_wrench(
            rotors, speeds, drag, velocity, body_rate=rate
        )

    def derivative(x):
        velocity, quat, rate = x[3:6], x[6:10], x[10:]
        rotation = np.asarray(quat_to_matrix(jnp.asarray(quat / np.linalg.norm(quat))))
        total = np.asarray(wrench(rotation.T @ velocity, rate))
        a, b = quat[0], quat[1:]
        spin = 0.5 * np.concatenate(
            [[-b @ rate], a * rate + np.cross(b, rate)],
        )
        return np.concatenate(
            [
                velocity,
                rotation @ total[:3] / airframe.mass + gravity,
                spin,
                (total[3:] - np.cross(rate, inertia * rate)) / inertia,
            ]
        )

    x = np.array([0, 0, 50.0, 0, 0, 0, 1.0, 0, 0, 0, 3.0, 2.0, 5.0])
    rows, forces = [x], []
    every = int(round(0.004 / dt))
    for step in range(int(round(duration / dt)) + 1):
        if step % every == 0:
            rotation = np.asarray(quat_to_matrix(jnp.asarray(x[6:10])))
            total = np.asarray(wrench(rotation.T @ x[3:6], x[10:]))
            forces.append(total[:3] / airframe.mass)
        k1 = derivative(x)
        k2 = derivative(x + 0.5 * dt * k1)
        k3 = derivative(x + 0.5 * dt * k2)
        k4 = derivative(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[6:10] /= np.linalg.norm(x[6:10])
        if (step + 1) % every == 0:
            rows.append(x)
    x = np.array(rows[: len(forces)])
    n = len(x)
    time = 0.004 * np.arange(n)
    current = np.full(n, 20.0)
    tau = float(PACK.polarisation_resistance * PACK.polarisation_capacitance)
    lagged = current * (1.0 - np.exp(-time / tau))
    soc = np.full(n, 0.9)
    voltage = (
        np.asarray(open_circuit_voltage(PACK, jnp.asarray(soc)))
        - float(PACK.polarisation_resistance) * lagged
        - float(PACK.resistance) * current
    )
    torque = float(np.mean(np.asarray(rotors.k_m))) * 700.0**2
    return MultirotorTelemetry(
        time=time,
        sample_rate_hz=250.0,
        accel=np.array(forces),
        gyro=x[:, 10:],
        attitude=x[:, 6:10],
        velocity=x[:, 3:6],
        position=x[:, :3],
        pack_voltage=voltage,
        pack_current=current,
        soc=soc,
        rotor_speed=np.full((n, 4), 700.0),
        motor_current=np.full((n, 4), torque / float(UNIT.motor_constant)),
        air_density=np.full(n, 1.225),
    )


def test_the_gyroscopic_terms_are_in_the_fit_and_in_the_prediction():
    unlike = AIR._replace(inertia=(0.02, 0.03, 0.045))
    record = _tumble(unlike)
    assert np.abs(record.gyro[:, 0]).max() > 2.0  # it does tumble
    assert np.ptp(record.gyro[:, 0]) > 2.0
    recipe = MultirotorRecipe(unlike, UNIT, PACK)
    data, _ = recipe._data(record, unlike.mass)
    nominal = np.concatenate([np.ones(8), _multirotor._PRIOR_MEAN])
    blocks = recipe._blocks(data, nominal)
    # rad/s per 0.1 s window; the terms themselves are about 0.2.
    assert np.abs(blocks["rate"]).max() < 1e-3
    assert np.abs(blocks["force"]).max() < 1e-6
    error = multirotor_prediction_error(record, unlike, UNIT, PACK)
    assert error.attitude < 1e-3 and error.position < 1e-3
    assert error.voltage < 2e-3 and error.rotor_speed < 1e-2
    # The same record against a body with other inertias does not fit.
    assert multirotor_prediction_error(record, AIR, UNIT, PACK).attitude > 0.1


# -- the held-out flight --------------------------------------------------


def test_the_fitted_model_predicts_a_flight_it_never_saw(fits):
    held = _fly(
        TRUTH, 200, plan=validation_plan(), start=(-4.0, 6.0, 25.0), yaw0=-2.0,
        soc0=0.75,
    )  # fmt: skip
    nominal = multirotor_prediction_error(held, AIR, UNIT, PACK)
    model = fitted_multirotor(fits[0], AIR, UNIT, PACK)
    fitted = multirotor_prediction_error(held, *model)
    truth = multirotor_prediction_error(held, *_vehicle(TRUTH))
    # The stated factors.
    assert nominal.position > 2.5 * fitted.position
    assert nominal.attitude > 10.0 * fitted.attitude
    assert nominal.voltage > 4.0 * fitted.voltage
    assert nominal.rotor_speed > 10.0 * fitted.rotor_speed
    # And the fit is as good as knowing the truth: what is left is the sensors.
    for got, best in zip(fitted, truth):
        assert got < 1.1 * best
    assert fitted.position < 0.15 and fitted.attitude < 0.025
    assert fitted.voltage < 0.03 and fitted.rotor_speed < 2.0


def test_a_prediction_needs_speeds_currents_and_a_whole_stretch(planted):
    for gone in ("rotor_speed", "motor_current"):
        with pytest.raises(CalibrationError, match="rotor_speed and motor_current"):
            multirotor_prediction_error(
                planted[0].model_copy(update={gone: None}), AIR, UNIT, PACK
            )
    with pytest.raises(CalibrationError, match="no stretch"):
        multirotor_prediction_error(planted[0], AIR, UNIT, PACK, horizon=60.0)


# -- inputs ---------------------------------------------------------------


def test_one_key_gives_one_flight():
    plan = ManoeuvrePlan(positions=((0.0, 0.0, 0.0, 0.0), (1.0, 0.5, 0.0, 0.0)))
    first, again, other = (_fly(TRUTH, seed, plan=plan) for seed in (7, 7, 8))
    assert first.hash() == again.hash()
    for name in ("gyro", "rotor_speed", "motor_current", "pack_voltage"):
        assert not np.array_equal(getattr(first, name), getattr(other, name)), name
    assert first.sample_rate_hz == 250.0
    np.testing.assert_allclose(np.diff(first.time), 0.004, atol=1e-9)
    with pytest.raises(CalibrationError, match="divide 1000"):
        _fly(TRUTH, 7, plan=plan, sample_rate_hz=300.0)


def test_bad_inputs_are_refused(planted):
    telemetry = planted[0]
    gnss = GNSSTelemetry(
        time=np.array([0.0, 1.0]),
        sample_rate_hz=1.0,
        frame="enu",
        position=np.zeros((2, 3)),
        velocity=np.zeros((2, 3)),
    )
    with pytest.raises(CalibrationError, match="requires MultirotorTelemetry"):
        RECIPE(gnss, AIR.robot)
    holed = telemetry.accel.copy()
    holed[10, 1] = np.nan
    with pytest.raises(CalibrationError, match="'accel' has"):
        RECIPE(telemetry.model_copy(update={"accel": holed}), AIR.robot)
    short = type(telemetry)(
        time=telemetry.time[:100],
        sample_rate_hz=telemetry.sample_rate_hz,
        **{k: v[:100] for k, v in telemetry.channel_arrays().items()},
    )
    with pytest.raises(CalibrationError, match="too short"):
        RECIPE(short, AIR.robot)
    three = {"rotor_speed": telemetry.rotor_speed[:, :3]}
    with pytest.raises(CalibrationError, match="4 rotors"):
        RECIPE(telemetry.model_copy(update=three), AIR.robot)
    with pytest.raises(CalibrationError, match="mass"):
        RECIPE(telemetry, AIR.robot, {"mass": 0.0})
    with pytest.raises(CalibrationError, match="window"):
        MultirotorRecipe(AIR, UNIT, PACK, window=0.0)
    with pytest.raises(CalibrationError, match="model_error"):
        MultirotorRecipe(AIR, UNIT, PACK, model_error=-0.1)
    with pytest.raises(CalibrationError, match="drag_coefficient"):
        MultirotorRecipe(AIR._replace(drag_coefficient=0.0), UNIT, PACK)(
            telemetry, AIR.robot
        )
    with pytest.raises(CalibrationError, match="unknown parameters"):
        fitted_multirotor(SysidResult(fitted={"Ks": 1.0}), AIR, UNIT, PACK)
    for field in ("rotor_speed", "motor_current", "pack_voltage", "pack_current"):
        for bad in (-1.0, np.inf):
            with pytest.raises(CalibrationError, match=field):
                EscNoise(**{field: bad})


def test_a_fitted_vehicle_carries_every_value():
    airframe, propulsion, battery = _vehicle(TRUTH)
    assert float(np.mean(airframe.rotors.k_f)) == pytest.approx(
        TRUTH["thrust_constant"]
    )
    assert float(np.mean(airframe.rotors.k_m)) == pytest.approx(
        TRUTH["torque_constant"]
    )
    # The propeller and the airframe's rotor stay one rotor.
    np.testing.assert_allclose(
        propulsion.rotor_constants(),
        (TRUTH["thrust_constant"], TRUTH["torque_constant"]),
        rtol=1e-12,
    )
    assert float(propulsion.inertia) == pytest.approx(TRUTH["motor_inertia"])
    assert airframe.drag_coefficient == pytest.approx(TRUTH["drag_coefficient"])
    assert airframe.tau_up == pytest.approx(1.4 * AIR.tau_up)
    assert airframe.tau_down == pytest.approx(1.4 * AIR.tau_down)
    assert float(battery.resistance) == pytest.approx(TRUTH["pack_resistance"])
    inertia = airframe.robot.parameters()["x500.inertia"]
    expected = [TRUTH[f"inertia_{a}"] for a in ("xx", "yy", "zz")]
    np.testing.assert_allclose(np.diag(inertia), expected)
    np.testing.assert_allclose(airframe.inertia, expected)
    # What was not fitted stays as it was.
    partial, unit, pack = _vehicle({"inertia_xx": 0.03})
    assert partial.inertia[1:] == AIR.inertia[1:]
    assert partial.drag_coefficient == AIR.drag_coefficient
    assert float(unit.inertia) == float(UNIT.inertia)
    assert float(pack.resistance) == float(PACK.resistance)


# -- PX4 logs -------------------------------------------------------------

_FLIP = np.array([1.0, -1.0, -1.0])  # world <-> NED, body <-> front-right-down


def _period_means(time, values, rate):
    """Means over periods of ``1/rate`` of values that are 4 ms means."""
    edges = np.concatenate([time - 0.002, [time[-1] + 0.002]])
    flat = values.reshape(len(time), -1)
    total = np.concatenate([np.zeros((1, flat.shape[1])), np.cumsum(flat * 0.004, 0)])
    at = np.arange(time[0] + 0.5 / rate, time[-1] - 0.5 / rate, 1.0 / rate)

    def integral(t):
        return np.stack([np.interp(t, edges, column) for column in total.T], 1)

    means = (integral(at + 0.5 / rate) - integral(at - 0.5 / rate)) * rate
    return at, means.reshape((len(at),) + values.shape[1:])


def _px4_topics(telemetry, boot=12.3):
    """A simulated flight laid out as PX4 logs it: its frames, its units, each
    topic at its own rate, one attitude sign or the other, motors reported out
    of order and some turning backwards."""

    def us(t):
        return np.round((t + boot) * 1e6).astype(np.int64)

    def every(rate):
        return slice(None, None, int(round(250 / rate)))

    time = telemetry.time
    gyro, accel = telemetry.gyro * _FLIP, telemetry.accel * _FLIP
    topics = {
        "sensor_combined": {
            "timestamp": us(time),
            "accelerometer_timestamp_relative": np.zeros(len(time), np.int32),
            **{f"gyro_rad[{i}]": gyro[:, i] for i in range(3)},
            **{f"accelerometer_m_s2[{i}]": accel[:, i] for i in range(3)},
        }
    }
    s = every(125)
    quat = telemetry.attitude[s] * np.array([1.0, 1.0, -1.0, -1.0])
    quat = quat * np.where(np.arange(len(quat)) % 7 < 3, -1.0, 1.0)[:, None]
    topics["vehicle_attitude"] = {
        "timestamp": us(time[s]),
        **{f"q[{i}]": quat[:, i] for i in range(4)},
    }
    s = every(50)
    position, velocity = telemetry.position[s] * _FLIP, telemetry.velocity[s] * _FLIP
    flags = ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")
    topics["vehicle_local_position"] = {
        "timestamp": us(time[s]),
        **dict(zip(("x", "y", "z"), position.T)),
        **dict(zip(("vx", "vy", "vz"), velocity.T)),
        **{flag: np.ones(len(position), bool) for flag in flags},
    }
    pack = np.stack([telemetry.pack_voltage, telemetry.pack_current], 1)
    at, pack = _period_means(time, pack, 50)
    topics["battery_status"] = {
        "timestamp": us(at),
        "voltage_v": pack[:, 0],
        "current_a": pack[:, 1],
        "remaining": np.interp(at, time, telemetry.soc),
    }
    at, amps = _period_means(time, telemetry.motor_current, 100)
    rpm = np.stack([np.interp(at, time, w) for w in telemetry.rotor_speed.T], 1) * (
        60.0 / (2.0 * np.pi)
    )
    esc = {"timestamp": us(at), "esc_count": np.full(len(at), 4)}
    for entry, motor in enumerate((2, 0, 3, 1)):
        esc[f"esc[{entry}].actuator_function"] = np.full(len(at), 101 + motor)
        sign = -1 if motor % 2 else 1
        esc[f"esc[{entry}].esc_rpm"] = np.round(sign * rpm[:, motor]).astype(np.int32)
        esc[f"esc[{entry}].esc_current"] = amps[:, motor]
    topics["esc_status"] = esc
    s = every(25)
    topics["vehicle_air_data"] = {
        "timestamp": us(time[s]),
        "rho": telemetry.air_density[s],
    }
    return topics


def test_the_planted_values_are_recovered_from_px4_topics(planted):
    covered, mean = 0, {name: 0.0 for name in TRUTH}
    for seed, telemetry in zip(SEEDS, planted):
        imported = px4_telemetry(_px4_topics(telemetry), winding_current=True)
        result = RECIPE(imported, AIR.robot)
        assert set(result.fitted) == set(MULTIROTOR_PARAMETERS)
        for name, error in _errors(result, TRUTH).items():
            assert abs(error) < TOLERANCE[name], (seed, name, error)
            mean[name] += error / len(planted)
        for name, (low, high) in result.interval(0.95).items():
            covered += low <= TRUTH[name] <= high
    assert covered >= 0.95 * len(planted) * len(TRUTH)
    assert max(abs(v) for v in mean.values()) < 0.01, mean


def test_the_rates_px4_logs_the_slow_topics_at_will_do(planted):
    # Its high-rate profile still has position at 10 Hz, the battery and the air
    # at 5 Hz.
    covered = 0
    for telemetry in planted:
        topics = _px4_topics(telemetry)
        every = slice(None, None, 5)  # from 50 Hz
        position = topics["vehicle_local_position"]
        topics["vehicle_local_position"] = {k: v[every] for k, v in position.items()}
        every = slice(None, None, 5)  # from 25 Hz
        air = topics["vehicle_air_data"]
        topics["vehicle_air_data"] = {k: v[every] for k, v in air.items()}
        pack = np.stack([telemetry.pack_voltage, telemetry.pack_current], 1)
        at, pack = _period_means(telemetry.time, pack, 5)
        topics["battery_status"] = {
            "timestamp": np.round((at + 12.3) * 1e6).astype(np.int64),
            "voltage_v": pack[:, 0],
            "current_a": pack[:, 1],
            "remaining": np.interp(at, telemetry.time, telemetry.soc),
        }
        result = RECIPE(px4_telemetry(topics, winding_current=True), AIR.robot)
        _close(result, factor=1.0)
        for name, (low, high) in result.interval(0.95).items():
            covered += low <= TRUTH[name] <= high
    assert covered >= 0.95 * len(planted) * len(TRUTH)


def test_px4_frames_become_the_airframes_one_way(planted):
    np.testing.assert_allclose(ned_to_world(jnp.array([1.0, 2.0, 3.0])), [1, -2, -3])
    np.testing.assert_allclose(frd_to_body(jnp.array([1.0, 2.0, 3.0])), [1, -2, -3])
    # A heading of east is a quarter turn to the right of north.
    east = jnp.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    turned = quat_to_matrix(px4_attitude_to_world(east)) @ jnp.array([1.0, 0, 0])
    np.testing.assert_allclose(turned, [0.0, -1.0, 0.0], atol=1e-12)
    # For any attitude: rotate in PX4's frames then convert, or convert first.
    quat = np.array([0.7, -0.2, 0.5, 0.3])
    quat /= np.linalg.norm(quat)
    vector = np.array([0.4, -1.0, 2.0])
    theirs = np.asarray(quat_to_matrix(jnp.asarray(quat))) @ vector
    ours = quat_to_matrix(px4_attitude_to_world(jnp.asarray(quat)))
    np.testing.assert_allclose(ours @ (vector * _FLIP), theirs * _FLIP, atol=1e-12)


def test_the_import_gives_back_the_flight_it_was_made_from(planted):
    telemetry = planted[0]
    imported = px4_telemetry(_px4_topics(telemetry), winding_current=True)
    # One clock, the gyro's, from zero, over what every topic covers.
    assert imported.time[0] == 0.0 and imported.sample_rate_hz == pytest.approx(250)
    # The pack's first 20 ms mean is centred 10 ms in: nothing earlier is covered.
    offset = np.searchsorted(telemetry.time, telemetry.time[0] + 0.01)
    rows = slice(offset, offset + len(imported.time))
    np.testing.assert_allclose(
        imported.time, telemetry.time[rows] - telemetry.time[offset], atol=2e-6
    )
    np.testing.assert_allclose(imported.gyro, telemetry.gyro[rows], atol=1e-9)
    np.testing.assert_allclose(imported.accel, telemetry.accel[rows], atol=1e-9)
    # The estimate steps at each GNSS fix, which 50 Hz logging blurs.
    assert np.mean(np.abs(imported.position - telemetry.position[rows])) < 0.003
    assert np.mean(np.abs(imported.velocity - telemetry.velocity[rows])) < 0.01
    same = np.abs(np.sum(imported.attitude * telemetry.attitude[rows], axis=1))
    assert same.min() > 1.0 - 1e-4
    np.testing.assert_allclose(
        imported.rotor_speed, telemetry.rotor_speed[rows], atol=8.0
    )
    assert np.mean(np.abs(imported.motor_current - telemetry.motor_current[rows])) < 0.4
    np.testing.assert_allclose(imported.soc, telemetry.soc[rows], atol=1e-5)
    np.testing.assert_allclose(
        imported.air_density, telemetry.air_density[rows], atol=1e-4
    )


def test_the_currents_are_left_out_unless_they_are_winding_currents(planted):
    imported = px4_telemetry(_px4_topics(planted[0]))
    assert imported.motor_current is None and imported.rotor_speed is not None
    result = RECIPE(imported, AIR.robot)
    assert "torque_constant" not in result.fitted
    assert "winding currents" in " ".join(result.warnings)


def _small_topics():
    """0.8 s of a vehicle at rest, as PX4 topics at 250 Hz."""
    time = (1_000_000 + 4_000 * np.arange(200)).astype(np.int64)
    zero, one = np.zeros(200), np.ones(200)
    topics = {
        "sensor_combined": {
            "timestamp": time,
            **{f"gyro_rad[{i}]": zero for i in range(3)},
            **{f"accelerometer_m_s2[{i}]": zero for i in range(3)},
        },
        "vehicle_attitude": {
            "timestamp": time,
            "q[0]": one,
            "q[1]": zero,
            "q[2]": zero,
            "q[3]": zero,
        },
        "vehicle_local_position": {
            "timestamp": time,
            **{name: zero for name in ("x", "y", "z", "vx", "vy", "vz")},
        },
        "battery_status": {
            "timestamp": time,
            "voltage_v": 16.0 * one,
            "current_a": 10.0 * one,
            "remaining": 0.5 * one,
        },
        "esc_status": {
            "timestamp": time,
            **{f"esc[{i}].esc_rpm": (600 + i) * one for i in range(4)},
            **{f"esc[{i}].esc_current": (1.0 + i) * one for i in range(4)},
        },
        "vehicle_air_data": {"timestamp": time, "rho": 1.1 * one},
    }
    return {k: dict(v) for k, v in topics.items()}


def test_units_and_motor_order_without_actuator_functions():
    telemetry = px4_telemetry(_small_topics(), winding_current=True)
    np.testing.assert_allclose(
        telemetry.rotor_speed[0], (600 + np.arange(4)) * 2 * np.pi / 60
    )
    np.testing.assert_allclose(telemetry.motor_current[0], [1.0, 2.0, 3.0, 4.0])
    assert telemetry.sample_rate_hz == pytest.approx(250.0)
    assert telemetry.n_samples == 200


def test_samples_px4_marks_as_unknown_or_invalid_are_dropped():
    topics = _small_topics()
    battery = topics["battery_status"]
    for field, mark, at in (
        ("voltage_v", 0.0, 5),
        ("current_a", -1.0, 7),
        ("remaining", -1.0, 9),
    ):
        battery[field] = battery[field].copy()
        battery[field][at] = mark
    position = topics["vehicle_local_position"]
    flags = ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")
    for name, flag, at in (
        ("x", "xy_valid", 11),
        ("z", "z_valid", 13),
        ("vx", "v_xy_valid", 15),
        ("vz", "v_z_valid", 17),
    ):
        for other in flags:
            position.setdefault(other, np.ones(200, bool))
        position[name] = position[name].copy()
        position[name][at] = 1e6
        position[flag] = position[flag].copy()
        position[flag][at] = False
    topics["vehicle_air_data"]["rho"] = topics["vehicle_air_data"]["rho"].copy()
    topics["vehicle_air_data"]["rho"][19] = 0.0
    telemetry = px4_telemetry(topics)
    np.testing.assert_allclose(telemetry.pack_voltage, 16.0)
    np.testing.assert_allclose(telemetry.pack_current, 10.0)
    np.testing.assert_allclose(telemetry.soc, 0.5)
    np.testing.assert_allclose(telemetry.position, 0.0)
    np.testing.assert_allclose(telemetry.velocity, 0.0)
    np.testing.assert_allclose(telemetry.air_density, 1.1)
    battery["remaining"] = -np.ones(200)
    with pytest.raises(CalibrationError, match="'battery_status' has fewer than 2"):
        px4_telemetry(topics)


def test_the_accelerometers_own_time_is_used():
    topics = _small_topics()
    imu = topics["sensor_combined"]
    relative = np.full(200, 5_000, np.int32)
    relative[3] = 2147483647  # PX4's mark for no accelerometer sample
    imu["accelerometer_timestamp_relative"] = relative
    # The reading is the accelerometer's own time, in seconds.
    imu["accelerometer_m_s2[0]"] = (imu["timestamp"] + 5_000) * 1e-6
    imu["accelerometer_m_s2[0]"][3] = 1e6
    telemetry = px4_telemetry(topics)
    clock = telemetry.time + 1.008  # the first gyro sample every topic covers
    np.testing.assert_allclose(telemetry.accel[:, 0], clock, atol=1e-9)


def test_the_time_base_is_what_every_topic_covers():
    topics = _small_topics()
    late = {k: v[50:] for k, v in topics["battery_status"].items()}
    early = {k: v[:150] for k, v in topics["esc_status"].items()}
    telemetry = px4_telemetry(topics | {"battery_status": late, "esc_status": early})
    assert telemetry.time[0] == 0.0
    assert telemetry.time[-1] == pytest.approx(0.396)
    never = {k: v[160:] for k, v in topics["battery_status"].items()}
    with pytest.raises(CalibrationError, match="share no stretch of time"):
        px4_telemetry(topics | {"battery_status": never, "esc_status": early})


def test_a_span_crops_the_log_to_the_flight(planted):
    flight = planted[0]
    imported = px4_telemetry(
        _px4_topics(flight), winding_current=True, span=(5.0, 20.0)
    )
    # Seconds from the log's first IMU sample, wherever its clock starts.
    assert imported.time[0] == 0.0
    assert imported.time[-1] == pytest.approx(15.0, abs=0.005)
    np.testing.assert_allclose(imported.gyro[0], flight.gyro[1250], atol=1e-9)
    with pytest.raises(CalibrationError, match="start < end"):
        px4_telemetry(_small_topics(), span=(0.5, 0.5))
    with pytest.raises(CalibrationError, match="share no stretch of time"):
        px4_telemetry(_small_topics(), span=(5.0, 6.0))


def _every(topics, name, step):
    return topics | {name: {k: v[::step] for k, v in topics[name].items()}}


def test_a_topic_logged_too_slowly_is_refused_or_left_out():
    topics = _small_topics()
    with pytest.raises(CalibrationError, match="'sensor_combined' is logged at 125 Hz"):
        px4_telemetry(_every(topics, "sensor_combined", 2))
    # PX4's default log has esc_status at 10 Hz.
    with pytest.raises(CalibrationError, match="'esc_status' is logged at 10 Hz"):
        px4_telemetry(_every(topics, "esc_status", 25))
    with pytest.warns(UserWarning, match="62 Hz, below the 100 Hz winding"):
        telemetry = px4_telemetry(_every(topics, "esc_status", 4), winding_current=True)
    assert telemetry.motor_current is None and telemetry.rotor_speed is not None
    # Exactly the floors are taken: 200 Hz for the IMU, 50 Hz for the ESCs.
    slower = {
        name: {
            k: (1_000_000 + 5_000 * np.arange(200)) if k == "timestamp" else v
            for k, v in fields.items()
        }
        for name, fields in topics.items()
    }
    telemetry = px4_telemetry(_every(slower, "esc_status", 4))
    assert telemetry.sample_rate_hz == pytest.approx(200.0)


def test_a_gap_in_a_topic_is_not_interpolated_across(planted):
    topics = _px4_topics(planted[0])
    when = topics["esc_status"]["timestamp"] * 1e-6 - 12.3
    kept = ~((when > 10.0) & (when < 12.0))
    topics["esc_status"] = {k: v[kept] for k, v in topics["esc_status"].items()}
    with pytest.warns(UserWarning, match="2.0 s left out where a topic has a gap"):
        imported = px4_telemetry(topics, winding_current=True)
    assert np.diff(imported.time).max() == pytest.approx(2.0, abs=0.05)
    result = RECIPE(imported, AIR.robot)
    assert any("gap(s) in the time stamps" in w for w in result.warnings)
    _close(result)
    # One message lost is not a gap.
    topics = _px4_topics(planted[0])
    topics["esc_status"] = {
        k: np.delete(v, 500, axis=0) for k, v in topics["esc_status"].items()
    }
    imported = px4_telemetry(topics, winding_current=True)
    assert np.diff(imported.time).max() < 0.0041


@pytest.mark.parametrize(
    "topic",
    ["sensor_combined", "vehicle_attitude", "vehicle_local_position", "battery_status"],
)
def test_a_missing_topic_is_named(topic):
    topics = _small_topics()
    del topics[topic]
    with pytest.raises(CalibrationError, match=f"no '{topic}' topic, needed for"):
        px4_telemetry(topics)


def test_a_missing_field_or_motor_is_named_and_an_optional_topic_warned_of():
    topics = _small_topics()
    del topics["battery_status"]["remaining"]
    with pytest.raises(CalibrationError, match="'battery_status' has no field"):
        px4_telemetry(topics)
    topics = _small_topics()
    del topics["esc_status"]["esc[2].esc_rpm"]
    with pytest.raises(CalibrationError, match="reports no motor 3"):
        px4_telemetry(topics)
    topics = _small_topics()
    del topics["esc_status"], topics["vehicle_air_data"]
    with pytest.warns(UserWarning) as seen:
        telemetry = px4_telemetry(topics)
    said = " ".join(str(w.message) for w in seen)
    assert "'esc_status'" in said and "'vehicle_air_data'" in said
    assert telemetry.rotor_speed is None and telemetry.air_density is None
    assert set(PX4_TOPICS) == set(_small_topics())


def test_read_ulog_hands_over_the_first_instance_of_each_topic(monkeypatch):
    asked = {}

    class Data:
        def __init__(self, name, multi_id, data):
            self.name, self.multi_id, self.data = name, multi_id, data

    class ULog:
        def __init__(self, path, message_name_filter_list=None):
            asked.update(path=path, topics=message_name_filter_list)
            self.data_list = [
                Data("battery_status", 0, {"voltage_v": [1.0]}),
                Data("battery_status", 1, {"voltage_v": [2.0]}),
            ]

    stand_in = types.ModuleType("pyulog")
    stand_in.ULog = ULog
    monkeypatch.setitem(sys.modules, "pyulog", stand_in)
    assert read_ulog("flight.ulg") == {"battery_status": {"voltage_v": [1.0]}}
    assert asked == {"path": "flight.ulg", "topics": list(PX4_TOPICS)}
    monkeypatch.setitem(sys.modules, "pyulog", None)
    with pytest.raises(CalibrationError, match=r"jaxterity\[ulog\]"):
        read_ulog("flight.ulg")


# -- golden ---------------------------------------------------------------

_GOLDEN = Path(__file__).with_name("golden_x500_calibration.json")


def test_the_golden_calibration(fits):
    # The first planted flight's fit. The tolerance is a tenth of the recovery
    # tolerance: it catches a change of the model or the fit, not of a machine.
    got = {name: float(value) for name, value in fits[0].fitted.items()}
    if os.environ.get("JAXTERITY_REGEN_GOLDEN"):
        _GOLDEN.write_text(json.dumps(got, indent=2) + "\n")
    expected = json.loads(_GOLDEN.read_text())
    assert set(got) == set(expected)
    for name, value in expected.items():
        assert got[name] == pytest.approx(value, rel=0.0015), name
