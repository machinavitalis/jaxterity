# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""What a closed-loop fit's own regression can tell apart, on its result.

:func:`jaxterity.calibrate.identify_closed_loop` solves a linear least squares
whose design is the duty-proxy load, a constant, the joint's speed and its
smoothed sign. Whether that design separates the four parameters is a property
of the fit itself, so the fit reports it: ``SysidResult.identifiability`` is the
:class:`~jaxterity.sysid.IdentifiabilityReport` of the design on the samples
the fit saw. These tests read it on a real capture (all four told apart) and on
the same capture with the joint held still (the speed never moves, so damping
and friction are not told apart, and the result says so in its warnings).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.calibrate import identify_closed_loop, load_commanded_capture
from jaxterity.sysid import IdentifiabilityReport, identifiability_from_jacobian

_DATA = pathlib.Path(__file__).with_name("data") / "lekiwi"
_CALIB = _DATA / "calibration_final.json"


@pytest.fixture(scope="module")
def robot():
    return zoo.load("so100")


def _held_still(name: str) -> dict:
    """The capture with every position sample at its first: the joint never moves."""
    capture = json.loads((_DATA / name).read_text())
    capture["pos_ticks"] = [capture["pos_ticks"][0]] * len(capture["pos_ticks"])
    return capture


def test_a_fit_reports_what_its_regression_tells_apart(robot):
    cap = load_commanded_capture(
        _DATA / "commanded_shoulder_pan.json", robot, calibration=_CALIB
    )
    fit = identify_closed_loop(robot, cap)
    report = fit.identifiability
    assert isinstance(report, IdentifiabilityReport)
    assert report.names == (
        "shoulder_pan.K_t",
        "shoulder_pan.load_offset",
        "shoulder_pan.damping",
        "shoulder_pan.friction",
    )
    assert report.identifiable and report.rank == 4 and report.null_space == ()
    assert np.isfinite(report.condition_number)
    assert not any("identif" in w for w in fit.warnings)


def test_the_report_is_the_design_on_the_samples_the_fit_saw(robot):
    """The report is the fit's own design on its training window, not a rebuilt one."""
    from jaxterity.calibrate.closed_loop import _filtered_derivatives

    cap = load_commanded_capture(
        _DATA / "commanded_elbow_flex.json", robot, calibration=_CALIB
    )
    fit = identify_closed_loop(robot, cap, train_frac=0.6, fc=5.0, eps=0.08)
    qd, _ = _filtered_derivatives(cap, 5.0)
    n = cap.n_samples
    ntr = int(0.6 * n)
    design = np.column_stack([cap.load_proxy, np.ones(n), -qd, -np.tanh(qd / 0.08)])[
        :ntr
    ]
    expected = identifiability_from_jacobian(design, fit.identifiability.names)
    assert fit.identifiability.singular_values == pytest.approx(
        expected.singular_values, rel=1e-12
    )
    assert fit.identifiability.condition_number == pytest.approx(
        expected.condition_number, rel=1e-12
    )


def test_a_joint_held_still_names_the_pair_it_cannot_tell_apart(robot):
    cap = load_commanded_capture(
        _held_still("commanded_shoulder_pan.json"), robot, calibration=_CALIB
    )
    fit = identify_closed_loop(robot, cap)
    report = fit.identifiability
    assert not report.identifiable and report.rank < 4
    named = {name for direction in report.null_space for name, _ in direction}
    assert named == {"shoulder_pan.damping", "shoulder_pan.friction"}
    # The result says so where the fit is made, not only in the report.
    assert any(
        "not identifiable" in w and "shoulder_pan.damping" in w for w in fit.warnings
    ), fit.warnings


def test_a_channel_held_because_the_data_cannot_see_it_says_so(robot):
    """Held still, the elbow's least squares picks both channels from the
    regression's null space, non-positive, with a meaningless standard error;
    each held channel's warning says the capture cannot tell it apart, never
    that it asks for a value below its bound."""
    cap = load_commanded_capture(
        _held_still("commanded_elbow_flex.json"), robot, calibration=_CALIB
    )
    fit = identify_closed_loop(robot, cap)
    held = [w for w in fit.warnings if "so it is held" in w]
    assert len(held) == fit.residuals["n_held_channels"] == 2
    for w in held:
        assert "the capture cannot tell it apart" in w and "not identifiable" in w, w
        assert "below its physical bound" not in w and "standard error" not in w, w
