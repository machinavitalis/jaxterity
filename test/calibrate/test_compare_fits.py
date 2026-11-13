# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Two fits of one unit scored on the same held-out window, in one call.

Reviewing a recalibration on real LeKiwi data: the standing fit is a checkup of
the six commanded captures; the recalibration fits the separately captured
``validation_<joint>`` trajectories. Both are scored on the last 30 % of the new
captures, which the recalibration did not see and the standing fit never saw.
"""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from jaxterity import zoo
from jaxterity.calibrate import (
    compare_fits,
    cross_trajectory_validation,
    held_out_window,
    identify_closed_loop,
    load_commanded_capture,
)
from jaxterity.checkup import run_checkup

_DATA = pathlib.Path(__file__).with_name("data") / "lekiwi"
_CALIB = _DATA / "calibration_final.json"
_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


@pytest.fixture(scope="module")
def review():
    standing = run_checkup(
        [_DATA / f"commanded_{j}.json" for j in _JOINTS],
        serial="LK-0001",
        calibration=_CALIB,
        now="2026-07-28T00:00:00+00:00",
        total_uncertainty=False,
    )
    unit = standing.apply_to(zoo.load("so100"))
    field = {
        j: load_commanded_capture(
            _DATA / f"validation_{j}.json", unit, calibration=_CALIB
        )
        for j in ("shoulder_pan", "elbow_flex")
    }
    study = {j: identify_closed_loop(unit, cap) for j, cap in field.items()}
    return standing, unit, field, study


def test_held_out_window_is_the_tail_the_fit_did_not_see(review):
    _standing, _unit, field, _study = review
    cap = field["shoulder_pan"]
    tail = held_out_window(cap, 0.3)
    k = int(0.7 * cap.n_samples)
    assert tail.n_samples == cap.n_samples - k
    assert tail.t[0] == cap.t[k] and tail.q[-1] == cap.q[-1]
    assert tail.qd_measured is not None and tail.qd_measured.shape == tail.t.shape
    with pytest.raises(Exception, match="held_out"):
        held_out_window(cap, 1.5)


def test_two_fits_are_scored_on_the_same_held_out_window(review):
    standing, unit, field, study = review
    for joint, cap in field.items():
        cmp = compare_fits(
            unit,
            {"standing": standing, "recalibration": study[joint]},
            cap,
            held_out=0.3,
        )
        tail = held_out_window(cap, 0.3)
        by_hand = {
            "standing": cross_trajectory_validation(unit, standing, tail),
            "recalibration": cross_trajectory_validation(unit, study[joint], tail),
        }
        assert cmp.labels == ("standing", "recalibration")
        assert cmp.joints == (joint,)
        assert cmp.window[joint] == (float(tail.t[0]), float(tail.t[-1]))
        for label, result in by_hand.items():
            assert cmp.rms[label][joint] == result["rms_fitted"]
            assert cmp.reduction[label][joint] == result["reduction"]
        assert cmp.rms_baseline[joint] == by_hand["standing"]["rms_baseline"]
        lower = min(by_hand, key=lambda label: by_hand[label]["rms_fitted"])
        assert cmp.best[joint] == lower
        gain = (
            1.0
            - by_hand["recalibration"]["rms_fitted"] / by_hand["standing"]["rms_fitted"]
        )
        assert cmp.improvement("recalibration", "standing")[joint] == pytest.approx(
            gain
        )
    # on this unit, the pan's recalibration in the new pose predicts the new pose better
    pan = compare_fits(
        unit,
        {"standing": standing, "recalibration": study["shoulder_pan"]},
        field["shoulder_pan"],
    )
    assert pan.best["shoulder_pan"] == "recalibration"


def test_several_captures_and_unnamed_fits(review):
    standing, unit, field, study = review
    cmp = compare_fits(unit, [standing, study["shoulder_pan"]], list(field.values()))
    assert cmp.labels == ("fit 1", "fit 2")
    assert cmp.joints == ("shoulder_pan", "elbow_flex")
    assert set(cmp.best) == {"shoulder_pan", "elbow_flex"}
    # a capture reused verbatim scores identically
    same = compare_fits(unit, {"a": standing}, dataclasses.replace(field["elbow_flex"]))
    assert same.rms["a"]["elbow_flex"] == cmp.rms["fit 1"]["elbow_flex"]
