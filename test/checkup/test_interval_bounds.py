# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A checkup's intervals stay physical: a friction interval that reached below
zero on the committed real capture is clipped there, and the card says so."""

from __future__ import annotations

import dataclasses
import math
import pathlib

import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.calibrate import identify_closed_loop, load_commanded_capture
from jaxterity.checkup import CheckupReport, render_report_html, run_checkup
from jaxterity.sysid import SysidResult

_DATA = pathlib.Path(__file__).parents[1] / "calibrate" / "data" / "lekiwi"
_CALIB = _DATA / "calibration_final.json"
_NOW = "2026-07-28T00:00:00+00:00"


@pytest.fixture(scope="module")
def pan_card():
    report = run_checkup(
        [_DATA / "commanded_shoulder_pan.json"],
        serial="LK-TEST-BOUNDS",
        calibration=_CALIB,
        now=_NOW,
    )
    return report, report.joints[0]


def test_the_pan_friction_interval_stays_at_or_above_zero(pan_card):
    _, pan = pan_card
    lo, hi = pan.friction_ci95
    assert lo == 0.0 and hi > pan.friction > 0.0
    raw_lo, raw_hi = pan.clipped["friction_ci95"]
    assert raw_lo < 0.0  # the Wald interval this capture gives: [-0.0013, 0.0307]
    assert raw_hi == pytest.approx(hi)
    assert raw_lo == pytest.approx(2 * pan.friction - raw_hi)  # symmetric before
    assert set(pan.clipped) == {"friction_ci95"}  # damping stays above zero


def test_the_card_says_how_the_interval_was_bounded(pan_card):
    report, pan = pan_card
    note = pan.interval_note("friction_ci95")
    assert note.startswith("[0, 0.0307], clipped at 0 (its physical bound)")
    assert "[-0.00129, 0.0307] reaches below it" in note
    assert f"friction interval {note}" in report.summary()
    assert pan.interval_note("damping_ci95") == ""
    assert "clipped at its physical bound 0" in render_report_html(report)


def test_a_clipped_interval_survives_the_reports_json(pan_card):
    report, pan = pan_card
    again = CheckupReport.from_dict(report.to_dict()).joints[0]
    assert again.friction_ci95 == pytest.approx(pan.friction_ci95)
    assert again.clipped["friction_ci95"] == pytest.approx(pan.clipped["friction_ci95"])
    assert again.interval_note("friction_ci95") == pan.interval_note("friction_ci95")


def test_the_confidence_gate_judges_the_width_before_clipping(pan_card):
    """Clipping narrows what is quoted, not what the confidence gate reads."""
    from jaxterity.checkup.report import _joint_gates

    _, pan = pan_card
    wide = (pan.damping * -1.5, pan.damping * 3.5)  # past the gate's ~2x line
    clipped = dataclasses.replace(
        pan,
        damping_total_ci95=(0.0, wide[1]),
        clipped={"damping_total_ci95": wide},
        damping_bias_fraction=0.99,
    )
    unclipped = dataclasses.replace(clipped, damping_total_ci95=wide, clipped=None)

    def confidence(joint):
        return [g.detail for g in _joint_gates(joint, None) if g.gate == "confidence"]

    assert confidence(clipped) == confidence(unclipped) != []
    assert clipped.interval_note("damping_total_ci95").startswith("[0, ")


@pytest.mark.parametrize("joint", ["shoulder_pan", "elbow_flex"])
def test_a_fits_bounded_interval_keeps_to_its_physical_bound(joint):
    robot = zoo.load("so100")
    capture = load_commanded_capture(
        _DATA / f"commanded_{joint}.json", robot, calibration=_CALIB
    )
    fit = identify_closed_loop(robot, capture)
    key = f"{joint}.friction"
    assert fit.bounds == {
        f"{joint}.damping": (0.0, math.inf),
        f"{joint}.friction": (0.0, math.inf),
    }
    wald, bounded = fit.interval(0.95), fit.interval(0.95, bounded=True)
    assert wald[key][0] < 0.0 <= bounded[key][0] == 0.0
    assert bounded[key][1] == wald[key][1]
    assert fit.clipped(0.95) == {key: wald[key]}
    assert bounded[f"{joint}.damping"] == wald[f"{joint}.damping"]


def test_a_fit_without_bounds_quotes_its_wald_interval():
    fit = SysidResult(
        fitted={"j.friction": np.asarray(0.0147)}, covariance={"j.friction": 0.008**2}
    )
    assert fit.interval(0.95, bounded=True) == fit.interval(0.95)
    assert fit.interval(0.95)["j.friction"][0] < 0.0
    assert fit.clipped(0.95) == {}


def test_an_upper_bound_clips_too():
    fit = SysidResult(
        fitted={"j.ratio": np.asarray(0.98)},
        covariance={"j.ratio": 0.02**2},
        bounds={"j.ratio": (0.0, 1.0)},
    )
    lo, hi = fit.interval(0.95, bounded=True)["j.ratio"]
    assert hi == 1.0 and lo == pytest.approx(0.98 - 1.959964 * 0.02)
    assert fit.clipped(0.95)["j.ratio"][1] > 1.0
