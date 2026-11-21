# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A gravity-loaded joint's holding torque taken from the model, not the duty proxy.

A geared servo holds its arm against gravity, but its duty-cycle ``load`` proxy
shows that holding torque poorly. With ``gravity="proxy"`` (the default) the
proxy's scale and offset must carry it, and an offset fitted at one pose is
wrong at another. With ``gravity="model"`` the robot's own gravity torque at
each logged pose (MuJoCo's bias force at rest) is part of the servo's torque,
in the fit and in the replay, and the proxy carries what is left.

On the SO-101's elbow field log (``validation_elbow_flex.json``, the twin of
its commissioning checkup on ``commanded_elbow_flex.json``), every fit leaves
the position band at 0.26 s when the proxy carries the gravity, and every fit
stays inside it when the model does.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.calibrate import (
    compare_fits,
    cross_trajectory_validation,
    identify_closed_loop,
    identify_simulation_error,
    load_commanded_capture,
    replay_commanded_capture,
    replay_parity,
    simulate_commanded_capture,
)
from jaxterity.checkup import CheckupReport, run_checkup
from jaxterity.errors import CalibrationError

_DATA = pathlib.Path(__file__).with_name("data") / "lekiwi"
_CALIB = _DATA / "calibration_final.json"
_ELBOW = "elbow_flex"


def _twin(joint: str, gravity: str):
    """The unit's twin from its commissioning checkup of ``joint``, and its log."""
    baseline = zoo.load("so100")
    card = run_checkup(
        [_DATA / f"commanded_{joint}.json"],
        serial="LK-0001",
        calibration=_CALIB,
        gravity=gravity,
    )
    row = next(j for j in card.joints if j.joint == joint)
    log = load_commanded_capture(
        _DATA / f"validation_{joint}.json", baseline, calibration=_CALIB
    )
    return baseline, card, row, card.apply_to(baseline), log


@pytest.fixture(scope="module")
def elbow_by_proxy():
    return _twin(_ELBOW, "proxy")


@pytest.fixture(scope="module")
def elbow_by_model():
    return _twin(_ELBOW, "model")


@pytest.fixture(scope="module")
def loaded_pose():
    """The elbow field log's held pose, by joint name: a gravity-loaded elbow."""
    log = load_commanded_capture(
        _DATA / f"validation_{_ELBOW}.json", zoo.load("so100"), calibration=_CALIB
    )
    return {n: float(v) for n, v in zip(log.dof_names, log.pose_rad)}


def test_a_servo_whose_duty_hides_its_holding_torque_is_fitted_with_the_model_gravity(
    loaded_pose,
):
    """A simulated unit whose proxy shows only what is left over its gravity torque.

    The fit given the model's gravity recovers its friction exactly, and the
    replay given it follows the commanded path. The fit that leaves the gravity
    to the proxy's scale and offset does neither.
    """
    unit = zoo.load("so100").with_parameters(
        {f"{_ELBOW}.damping": 0.1, f"{_ELBOW}.friction": 0.01}
    )
    log = simulate_commanded_capture(
        unit, _ELBOW, amp_rad=0.3, pose_rad=loaded_pose, gravity="model"
    )
    assert log.meta["gravity"] == "model"
    by_model = identify_closed_loop(zoo.load("so100"), log, gravity="model")
    assert float(by_model.fitted[f"{_ELBOW}.damping"]) == pytest.approx(0.1, rel=1e-6)
    assert float(by_model.fitted[f"{_ELBOW}.friction"]) == pytest.approx(0.01, rel=1e-5)
    assert by_model.residuals["K_t"] == pytest.approx(1.0, rel=1e-6)
    assert by_model.residuals["load_offset"] == pytest.approx(0.0, abs=1e-6)
    assert by_model.residuals["gravity_from_model"] == 1.0

    by_proxy = identify_closed_loop(zoo.load("so100"), log)
    assert by_proxy.residuals["gravity_from_model"] == 0.0
    assert by_proxy.residuals["train_rms"] > 1e3 * by_model.residuals["train_rms"]

    q, _ = replay_commanded_capture(
        unit, log, K_t=1.0, load_offset=0.0, gravity="model"
    )
    assert np.sqrt(np.mean((q - log.q) ** 2)) < 0.02 * np.ptp(log.q)
    drifted, _ = replay_commanded_capture(unit, log, K_t=1.0, load_offset=0.0)
    assert np.sqrt(np.mean((drifted - log.q) ** 2)) > 0.5 * np.ptp(log.q)


def test_a_gravity_neutral_joint_fits_and_replays_alike_either_way():
    """The shoulder pan turns about a vertical axis: no gravity torque to carry."""
    baseline, _card, row, standing, log = _twin("shoulder_pan", "proxy")
    _, _, by_model, _, _ = _twin("shoulder_pan", "model")
    assert by_model.gravity == "model" and row.gravity == "proxy"
    # Its gravity torque in the model is not exactly zero (under 2e-6 N·m on
    # the field log), so the two agree to a part in 10^5, not to rounding, and
    # a 12 s open-loop replay, which amplifies it, to a part in 10^3.
    assert by_model.K_t == pytest.approx(row.K_t, rel=1e-5)
    assert by_model.load_offset == pytest.approx(row.load_offset, abs=1e-5)
    assert by_model.damping == pytest.approx(row.damping, rel=1e-5)
    calibration = {"K_t": row.K_t, "load_offset": row.load_offset}
    proxy = replay_parity(standing, log, **calibration)
    model = replay_parity(standing, log, **calibration, gravity="model")
    assert model.rms["q"] == pytest.approx(proxy.rms["q"], rel=1e-3)
    assert model.within_band() == proxy.within_band() == {"q": True, "qd": True}


def test_on_the_elbow_field_log_no_fit_meets_the_band_when_the_proxy_carries_gravity(
    elbow_by_proxy,
):
    """The record of the gap: whatever the friction, the replay drifts at 0.26 s."""
    baseline, _card, row, standing, log = elbow_by_proxy
    calibration = {"K_t": row.K_t, "load_offset": row.load_offset}
    torque = identify_closed_loop(baseline, log)
    replayed = identify_simulation_error(standing, log, **calibration)
    for robot in (standing, torque.apply_to(standing), replayed.apply_to(standing)):
        report = replay_parity(robot, log, **calibration)
        assert report.within_band()["q"] is False
        assert report.rms["q"] > 2.5 * report.bands["q"]
        assert report.first_exceedance["q"] == pytest.approx(0.26, abs=0.01)


def test_on_the_elbow_field_log_every_fit_meets_the_band_with_the_model_gravity(
    elbow_by_model,
):
    baseline, card, row, standing, log = elbow_by_model
    assert row.gravity == "model" and row.held == ()
    calibration = {"K_t": row.K_t, "load_offset": row.load_offset, "gravity": "model"}
    torque = identify_closed_loop(baseline, log, gravity="model")
    replayed = identify_simulation_error(standing, log, **calibration)

    # The unit's current fit, the torque fit on the log and the fit to the
    # log's replay all replay it inside both bands, and none ever leaves them.
    current = replay_parity(standing, log, **calibration)
    by_torque = replay_parity(torque.apply_to(standing), log, **calibration)
    by_replay = replay_parity(replayed.apply_to(standing), log, **calibration)
    for report in (current, by_torque, by_replay):
        assert report.within_band() == {"q": True, "qd": True}
        assert report.parted_at is None
        assert report.rms["q"] < 0.6 * report.bands["q"]

    # The fit to the replay says it was given the model's gravity, and scores
    # its held-out torque error the same way compare_fits does in that mode.
    res = replayed.residuals
    assert res["gravity_from_model"] == 1.0
    assert res["replay_within_band"] == 1.0
    assert res["replay_rms_q"] == pytest.approx(by_replay.rms["q"], rel=1e-9)
    review = compare_fits(
        standing,
        {"current": card, "torque": torque, "replay": replayed},
        log,
        gravity="model",
    )
    assert res["held_out_rms_fitted"] == pytest.approx(
        review.rms["replay"][_ELBOW], rel=1e-9
    )
    # Every fit lowers the frictionless model's held-out torque error.
    for label in ("current", "torque", "replay"):
        assert review.reduction[label][_ELBOW] > 0.0


def test_with_the_model_gravity_the_elbow_coulomb_friction_comes_out_positive(
    elbow_by_proxy, elbow_by_model
):
    """Leaving the gravity to the proxy pins the elbow's Coulomb friction at zero;
    given the model's gravity, both logs fit it positive, clear of zero."""
    baseline, _, by_proxy, _, log = elbow_by_proxy
    _, _, by_model, _, _ = elbow_by_model
    assert "friction" not in by_proxy.held and by_proxy.friction < 0.01
    assert by_model.friction > 2.0 * by_proxy.friction

    torque = identify_closed_loop(baseline, log)
    assert f"{_ELBOW}.friction" not in torque.fitted
    assert torque.residuals["coulomb_friction"] < 0.0
    given = identify_closed_loop(baseline, log, gravity="model")
    low, high = given.interval()[f"{_ELBOW}.friction"]
    assert low > 0.0 and float(given.fitted[f"{_ELBOW}.friction"]) > 0.005

    # The fit to the log's replay: on its bound at zero with the proxy's
    # gravity, inside the box and clear of zero with the model's.
    _, _, row, standing, _ = elbow_by_proxy
    pinned = identify_simulation_error(
        standing, log, K_t=row.K_t, load_offset=row.load_offset
    )
    assert float(pinned.fitted[f"{_ELBOW}.friction"]) == 0.0
    assert any("on its bound" in w for w in pinned.warnings)
    _, _, row, standing, _ = elbow_by_model
    free = identify_simulation_error(
        standing, log, K_t=row.K_t, load_offset=row.load_offset, gravity="model"
    )
    assert free.warnings == () and free.identifiability.identifiable
    assert free.clipped() == {}
    assert float(free.fitted[f"{_ELBOW}.friction"]) > 0.01


def test_a_closed_loop_fit_says_which_channel_it_held_and_why(elbow_by_proxy):
    """A friction channel that fits non-positive is held, and the result says so."""
    baseline, _card, _row, _standing, log = elbow_by_proxy
    fit = identify_closed_loop(baseline, log)
    assert fit.residuals["n_held_channels"] == 1.0
    held = [w for w in fit.warnings if "held" in w]
    assert len(held) == 1
    assert f"{_ELBOW}.friction" in held[0] and "not positive" in held[0]
    assert "standard error" in held[0]
    given = identify_closed_loop(baseline, log, gravity="model")
    assert not any("held" in w for w in given.warnings)


def test_a_checkup_records_how_its_gravity_was_carried(elbow_by_model):
    _baseline, card, row, _standing, _log = elbow_by_model
    again = CheckupReport.from_dict(card.to_dict())
    assert again.joints[0].gravity == "model"
    legacy = card.to_dict()
    for joint in legacy["joints"]:
        del joint["gravity"]
    assert CheckupReport.from_dict(legacy).joints[0].gravity == "proxy"


def test_the_two_ways_score_a_second_capture_alike_only_when_told(elbow_by_model):
    """The held-out torque score takes the mode the fit was made in."""
    baseline, card, _row, _standing, log = elbow_by_model
    by_model = cross_trajectory_validation(baseline, card, log, gravity="model")
    by_proxy = cross_trajectory_validation(baseline, card, log)
    assert by_model["rms_baseline"] != pytest.approx(by_proxy["rms_baseline"])


def test_an_unknown_gravity_mode_is_refused():
    log = simulate_commanded_capture(
        zoo.load("so100"), "shoulder_pan", amp_rad=0.2, duration_s=4.0
    )
    for call in (
        lambda: identify_closed_loop(zoo.load("so100"), log, gravity="none"),
        lambda: replay_commanded_capture(
            zoo.load("so100"), log, K_t=1.0, load_offset=0.0, gravity="servo"
        ),
        lambda: simulate_commanded_capture(
            zoo.load("so100"), "shoulder_pan", amp_rad=0.2, gravity=True
        ),
    ):
        with pytest.raises(CalibrationError, match="gravity"):
            call()


def test_the_elbow_log_holds_a_pose_its_offset_does_not_carry(elbow_by_proxy):
    """Why the proxy's replay drifts: the field log sits where gravity needs more
    holding torque than the scale and offset fitted at the commissioning pose give."""
    import mujoco

    from jaxterity.calibrate.closed_loop import _gravity_torque

    baseline, _card, row, _standing, log = elbow_by_proxy
    model = mujoco.MjModel.from_xml_string(baseline.to_mjcf())
    held = _gravity_torque(model, log)
    effort = row.K_t * log.load_proxy + row.load_offset
    assert float(np.mean(held)) == pytest.approx(-0.2245, abs=5e-4)
    assert float(np.mean(effort)) == pytest.approx(-0.1777, abs=5e-4)


def test_how_much_holding_torque_the_duty_shows_is_not_identified():
    """A free share of the model's gravity torque, fitted beside the proxy, comes
    out differently on the elbow's two captures: neither 0 nor 1, and not one
    value. So ``gravity="model"`` takes the model's gravity whole."""
    import mujoco

    from jaxterity.calibrate.closed_loop import (
        _filtered_derivatives,
        _gravity_torque,
        _rigid_body_torque,
    )

    baseline = zoo.load("so100")
    model = mujoco.MjModel.from_xml_string(baseline.to_mjcf())
    shares = []
    for kind in ("commanded", "validation"):
        log = load_commanded_capture(
            _DATA / f"{kind}_{_ELBOW}.json", baseline, calibration=_CALIB
        )
        qd, qdd = _filtered_derivatives(log, 6.0)
        tau, _, _ = _rigid_body_torque(baseline, log, qd, qdd)
        design = np.column_stack(
            [
                log.load_proxy,
                np.ones(log.n_samples),
                _gravity_torque(model, log),
                -qd,
                -np.tanh(qd / 0.05),
            ]
        )[: int(0.7 * log.n_samples)]
        target = tau[: design.shape[0]]
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        s2 = float(resid @ resid) / (design.shape[0] - design.shape[1])
        se = float(np.sqrt(s2 * np.linalg.pinv(design.T @ design)[2, 2]))
        shares.append((float(coef[2]), se))
    (commissioning, se_c), (field, se_f) = shares
    assert commissioning == pytest.approx(0.65, abs=0.01)
    assert field == pytest.approx(0.49, abs=0.01)
    assert commissioning - field > 3.0 * np.hypot(se_c, se_f)


def test_on_the_elbow_field_log_the_model_gravity_costs_held_out_torque_error(
    elbow_by_proxy, elbow_by_model
):
    """The trade: the replay holds the pose, but on the log's held-out tail, where
    the torque score refits the proxy's scale and offset, the fits given the
    model's gravity predict the servo's torque worse than the proxy's."""
    scores = {}
    for gravity, (baseline, card, row, standing, log) in (
        ("proxy", elbow_by_proxy),
        ("model", elbow_by_model),
    ):
        calibration = {"K_t": row.K_t, "load_offset": row.load_offset}
        fits = {
            "current": card,
            "torque": identify_closed_loop(baseline, log, gravity=gravity),
            "replay": identify_simulation_error(
                standing, log, **calibration, gravity=gravity
            ),
        }
        review = compare_fits(standing, fits, log, gravity=gravity)
        scores[gravity] = {label: review.rms[label][_ELBOW] for label in fits}
    for label in ("current", "torque", "replay"):
        assert 0.055 <= scores["proxy"][label] <= 0.057
        assert 0.062 <= scores["model"][label] <= 0.065
