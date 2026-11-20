# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""An identification that weighs the replay's error, on the field log.

:func:`jaxterity.calibrate.identify_closed_loop` fits damping and friction to
the torque equation's residual. A unit's twin is judged differently: its log's
servo effort drives the joint open loop through the twin
(:func:`jaxterity.calibrate.replay_commanded_capture`), and the position and
velocity it gives are held to a band (:func:`jaxterity.calibrate.replay_parity`).
On the SO-101's field log (``validation_shoulder_pan.json``, the unit's twin from
its commissioning checkup on ``commanded_shoulder_pan.json``) the torque fit
lowers the held-out torque error and leaves the position band;
:func:`jaxterity.calibrate.identify_simulation_error` fits the replay itself and
never leaves either band, and its result says what that costs in torque error.
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.calibrate import (
    compare_fits,
    identify_closed_loop,
    identify_simulation_error,
    load_commanded_capture,
    replay_commanded_capture,
    replay_parity,
    simulate_commanded_capture,
)
from jaxterity.checkup import run_checkup
from jaxterity.sysid import IdentifiabilityReport

_DATA = pathlib.Path(__file__).with_name("data") / "lekiwi"
_CALIB = _DATA / "calibration_final.json"
_JOINT = "shoulder_pan"


@pytest.fixture(scope="module")
def field():
    """The unit's twin from its commissioning checkup, and its field log."""
    baseline = zoo.load("so100")
    card = run_checkup(
        [_DATA / f"commanded_{_JOINT}.json"], serial="LK-0001", calibration=_CALIB
    )
    row = next(j for j in card.joints if j.joint == _JOINT)
    standing = card.apply_to(baseline)
    log = load_commanded_capture(
        _DATA / f"validation_{_JOINT}.json", baseline, calibration=_CALIB
    )
    return baseline, card, row, standing, log


def test_a_replay_is_the_open_loop_response_to_the_logged_effort():
    """The effort a unit's own inverse dynamics logged drives it back along its path."""
    unit = zoo.load("so100").with_parameters(
        {f"{_JOINT}.damping": 0.4, f"{_JOINT}.friction": 0.01}
    )
    shape = simulate_commanded_capture(unit, _JOINT, amp_rad=0.3, duration_s=6.0)
    q, qd = replay_commanded_capture(unit, shape, K_t=1.0, load_offset=0.0)
    assert q.shape == shape.t.shape and qd.shape == shape.t.shape
    assert q[0] == shape.q[0] and np.all(np.isfinite(q)) and np.all(np.isfinite(qd))
    # Open loop, the replay follows the commanded path to within 2 % of its range
    # (the capture's torque is the smoothed-friction inverse dynamics; the replay
    # steps MuJoCo's own friction).
    assert np.sqrt(np.mean((q - shape.q) ** 2)) < 0.02 * np.ptp(shape.q)
    again, _ = replay_commanded_capture(unit, shape, K_t=1.0, load_offset=0.0)
    np.testing.assert_array_equal(again, q)
    # A log that is the unit's own replay is inside both bands. Not to the
    # sample: a replay starts at the slope of the log's first 50 ms.
    log = dataclasses.replace(shape, q=q, qd_measured=qd)
    report = replay_parity(unit, log, K_t=1.0, load_offset=0.0)
    assert report.within_band() == {"q": True, "qd": True}
    assert report.rms["q"] < 1e-3 and report.parted_at is None


def test_the_held_joints_are_locked_so_the_joint_moves_with_its_locked_inertia(
    field,
):
    """From rest, a constant torque accelerates the joint by tau / M_jj, not by
    the free chain's larger 1 / (M^-1)_jj, and the other joints do not move."""
    import mujoco

    _baseline, _card, _row, standing, log = field
    model = mujoco.MjModel.from_xml_string(standing.to_mjcf())
    data = mujoco.MjData(model)
    for name, value in zip(log.dof_names, log.pose_rad):
        data.qpos[int(model.joint(name).qposadr[0])] = float(value)
    mujoco.mj_forward(model, data)
    inertia = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, inertia)
    dof = int(model.joint(_JOINT).dofadr[0])
    locked = inertia[dof, dof]
    free = 1.0 / np.linalg.inv(inertia)[dof, dof]
    assert free < 0.99 * locked  # the two differ enough to tell apart

    # A still joint, pushed for 20 ms by 0.05 N·m over its gravity and friction.
    still = zoo.load("so100")
    tau = 0.05
    n = 3
    push = dataclasses.replace(
        log,
        t=np.arange(n) * 0.01,
        q=np.full(n, float(log.pose_rad[log.dof_names.index(_JOINT)])),
        load_proxy=np.full(n, tau),
        qd_measured=np.zeros(n),
    )
    q, qd = replay_commanded_capture(still, push, K_t=1.0, load_offset=0.0)
    accel = qd[-1] / (push.t[-1] - push.t[0])
    bias = float(data.qfrc_bias[dof])  # gravity on the joint at rest
    assert accel == pytest.approx((tau - bias) / locked, rel=2e-3)
    assert abs(accel - (tau - bias) / free) > 0.01 * abs(accel)


def test_a_compiled_model_replays_as_its_robot_and_is_not_changed(field):
    import mujoco

    _baseline, _card, row, standing, log = field
    model = mujoco.MjModel.from_xml_string(standing.to_mjcf())
    armature = model.dof_armature.copy()
    from_robot = replay_commanded_capture(
        standing, log, K_t=row.K_t, load_offset=row.load_offset
    )
    from_model = replay_commanded_capture(
        model, log, K_t=row.K_t, load_offset=row.load_offset
    )
    np.testing.assert_array_equal(from_model[0], from_robot[0])
    np.testing.assert_array_equal(from_model[1], from_robot[1])
    np.testing.assert_array_equal(model.dof_armature, armature)
    report = replay_parity(model, log, K_t=row.K_t, load_offset=row.load_offset)
    assert (
        report.rms
        == replay_parity(standing, log, K_t=row.K_t, load_offset=row.load_offset).rms
    )


def test_a_replay_fit_recovers_the_unit_that_made_the_log():
    """The fit's round trip: a log replayed from known friction is fitted back to it.

    Up to the replay's start: it takes its initial velocity from the log's first
    50 ms, which a replayed log does not reproduce exactly, so the friction comes
    back within 5 % and the damping within 0.1 %.
    """
    unit = zoo.load("so100").with_parameters(
        {f"{_JOINT}.damping": 0.4, f"{_JOINT}.friction": 0.01}
    )
    shape = simulate_commanded_capture(unit, _JOINT, amp_rad=0.3, duration_s=8.0)
    q, qd = replay_commanded_capture(unit, shape, K_t=1.0, load_offset=0.0)
    log = dataclasses.replace(shape, q=q, qd_measured=qd)
    start = zoo.load("so100").with_parameters(
        {f"{_JOINT}.damping": 0.2, f"{_JOINT}.friction": 0.03}
    )
    fit = identify_simulation_error(start, log, K_t=1.0, load_offset=0.0)
    assert float(fit.fitted[f"{_JOINT}.damping"]) == pytest.approx(0.4, rel=1e-3)
    assert float(fit.fitted[f"{_JOINT}.friction"]) == pytest.approx(0.01, rel=5e-2)
    assert fit.warnings == ()
    assert fit.recipe_name == "active.simulation_error"
    assert isinstance(fit.identifiability, IdentifiabilityReport)
    assert fit.identifiability.names == (f"{_JOINT}.damping", f"{_JOINT}.friction")
    assert fit.identifiability.identifiable
    assert set(fit.interval()) == {f"{_JOINT}.damping", f"{_JOINT}.friction"}
    assert fit.bounds == {
        f"{_JOINT}.damping": (0.0, float("inf")),
        f"{_JOINT}.friction": (0.0, float("inf")),
    }


def test_on_the_field_log_the_torque_fit_leaves_the_band_and_the_replay_fit_meets_it(
    field,
):
    baseline, card, row, standing, log = field
    calibration = {"K_t": row.K_t, "load_offset": row.load_offset}
    torque = identify_closed_loop(baseline, log, train_frac=0.7)
    replayed = identify_simulation_error(standing, log, train_frac=0.7, **calibration)

    # The unit's current fit is inside its bands; the torque fit leaves the
    # position band within the first second; the replay fit never leaves either.
    current = replay_parity(standing, log, **calibration)
    by_torque = replay_parity(torque.apply_to(standing), log, **calibration)
    by_replay = replay_parity(replayed.apply_to(standing), log, **calibration)
    assert current.within_band() == {"q": True, "qd": True}
    assert by_torque.within_band() == {"q": False, "qd": False}
    assert by_torque.rms["q"] > 1.5 * by_torque.bands["q"]
    assert by_torque.first_exceedance["q"] < 1.0
    assert by_replay.within_band() == {"q": True, "qd": True}
    assert by_replay.parted_at is None
    assert by_replay.rms["q"] < current.rms["q"]

    # The replay fit says what it scored, both ways: its replay on the whole log
    # and its held-out torque error, scored as compare_fits scores any fit.
    res = replayed.residuals
    assert res["replay_rms_q"] == pytest.approx(by_replay.rms["q"], rel=1e-9)
    assert res["replay_band_q"] == pytest.approx(by_replay.bands["q"], rel=1e-9)
    assert res["replay_rms_qd"] == pytest.approx(by_replay.rms["qd"], rel=1e-9)
    assert res["replay_within_band"] == 1.0
    review = compare_fits(
        standing, {"current": card, "torque": torque, "replay": replayed}, log
    )
    assert res["held_out_rms_fitted"] == pytest.approx(
        review.rms["replay"][_JOINT], rel=1e-9
    )
    assert res["held_out_rms_baseline"] == pytest.approx(
        review.rms_baseline[_JOINT], rel=1e-9
    )
    # The trade-off on this log: the torque fit has the lowest torque error and
    # leaves the band; the replay fit meets the band at a higher torque error,
    # still below the frictionless model's.
    assert review.best[_JOINT] == "torque"
    assert review.rms["torque"][_JOINT] < review.rms["replay"][_JOINT]
    assert 0.0 < res["held_out_reduction"]
    # Both of its parameters are told apart by the replay, inside their bounds.
    assert replayed.warnings == ()
    assert replayed.identifiability.identifiable
    assert replayed.clipped() == {}


def test_a_parameter_the_replay_takes_below_zero_stays_at_zero_and_is_named():
    """A log driven with more effort than the twin's: its friction would be negative."""
    unit = zoo.load("so100").with_parameters(
        {f"{_JOINT}.damping": 0.4, f"{_JOINT}.friction": 0.0}
    )
    shape = simulate_commanded_capture(unit, _JOINT, amp_rad=0.3, duration_s=8.0)
    speed = np.gradient(shape.q, shape.t)
    # the unit moved under an extra push along its motion the log does not carry
    pushed = dataclasses.replace(
        shape, load_proxy=shape.load_proxy + 0.02 * np.tanh(speed / 0.05)
    )
    q, qd = replay_commanded_capture(unit, pushed, K_t=1.0, load_offset=0.0)
    log = dataclasses.replace(shape, q=q, qd_measured=qd)
    fit = identify_simulation_error(unit, log, K_t=1.0, load_offset=0.0)
    assert float(fit.fitted[f"{_JOINT}.friction"]) == 0.0
    assert float(fit.fitted[f"{_JOINT}.damping"]) > 0.0
    assert any(f"{_JOINT}.friction is on its bound" in w for w in fit.warnings)
    low, high = fit.interval(bounded=True)[f"{_JOINT}.friction"]
    assert low == 0.0 and high > 0.0
    assert set(fit.clipped()) == {f"{_JOINT}.friction"}


def test_a_replay_needs_a_capture_long_enough_to_split(field):
    _baseline, _card, row, standing, log = field
    short = dataclasses.replace(
        log,
        t=log.t[:15],
        q=log.q[:15],
        load_proxy=log.load_proxy[:15],
        qd_measured=log.qd_measured[:15],
    )
    from jaxterity.errors import CalibrationError

    with pytest.raises(CalibrationError, match="samples"):
        identify_simulation_error(
            standing, short, K_t=row.K_t, load_offset=row.load_offset
        )
