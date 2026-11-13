# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Cross-trajectory generalization of the closed-loop fit, real LeKiwi.

An earlier check showed the fit beats the frictionless baseline on a held-out
*tail* of the same excitation. This is the stronger gate check: the plant friction
identified on one real capture must predict the joint torque of a **separately
captured, different trajectory** better than the frictionless URDF model. Three
joints are exercised —
two with a paired train/validation excitation (different center/amplitude/duration),
plus shoulder_lift (the heavy gravity joint) on a held-out split.

All telemetry is committed under ``test/calibrate/data/lekiwi/`` (``synthetic:false``),
so these run in CI without hardware.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.calibrate import (
    cross_trajectory_validation,
    identify_closed_loop,
    load_commanded_capture,
)
from jaxterity.sysid import SysidResult

_DATA = pathlib.Path(__file__).with_name("data") / "lekiwi"
_CALIB = _DATA / "calibration_final.json"


@pytest.fixture(scope="module")
def robot():
    # Uncalibrated URDF = the frictionless datasheet baseline the fit improves on
    # (zoo.calibrated now carries the real fit).
    return zoo.load("so100")


def _load(name, robot):
    return load_commanded_capture(_DATA / name, robot, calibration=_CALIB)


# (train capture, validation capture, joint, min cross-trajectory reduction)
_PAIRS = [
    (
        "commanded_shoulder_pan.json",
        "validation_shoulder_pan.json",
        "shoulder_pan",
        0.20,
    ),
    ("commanded_elbow_flex.json", "validation_elbow_flex.json", "elbow_flex", 0.10),
]


@pytest.mark.parametrize("train,val,joint,min_reduction", _PAIRS)
def test_fit_generalizes_to_a_different_real_trajectory(
    robot, train, val, joint, min_reduction
):
    fit = identify_closed_loop(robot, _load(train, robot))
    report = cross_trajectory_validation(robot, fit, _load(val, robot))
    # The plant friction identified on one trajectory predicts a *different* real
    # trajectory's torque better than the frictionless model.
    assert report["reduction"] >= min_reduction
    assert report["rms_fitted"] < report["rms_baseline"]


def test_shoulder_lift_heavy_gravity_joint_identifies(robot):
    # The heaviest arm joint (lifts the whole arm) — strong dynamic signal.
    fit = identify_closed_loop(robot, _load("commanded_shoulder_lift.json", robot))
    assert fit.residuals["held_out_reduction"] >= 0.25
    assert float(fit.fitted["shoulder_lift.damping"]) > 0.0


def test_measurement_calibration_is_not_transferred(robot):
    # cross_trajectory_validation refits K_t/c0 per capture (measurement-side), so a
    # joint's own validation set is at least as good as the frictionless baseline —
    # the friction can only help once the duty-proxy calibration is fair.
    fit = identify_closed_loop(robot, _load("commanded_shoulder_pan.json", robot))
    same = cross_trajectory_validation(
        robot, fit, _load("commanded_shoulder_pan.json", robot)
    )
    assert same["reduction"] > 0.0


def test_cross_validation_counts_a_calibrated_robots_friction_once(robot):
    # Scoring a fit against the robot it was applied to gives the same report as
    # scoring it against the frictionless robot: the robot's own friction is not
    # added on top of the fit's.
    fit = identify_closed_loop(robot, _load("commanded_shoulder_pan.json", robot))
    val = _load("validation_shoulder_pan.json", robot)
    on_frictionless = cross_trajectory_validation(robot, fit, val)
    on_calibrated = cross_trajectory_validation(fit.apply_to(robot), fit, val)
    assert on_calibrated == pytest.approx(on_frictionless, rel=1e-9)


def test_cross_validation_keeps_the_robots_value_for_a_held_channel(robot):
    # A channel the fit held is left at the robot's own value by apply_to, so the
    # cross-validation scores that value for it, as if the fit had carried it.
    full = identify_closed_loop(robot, _load("commanded_shoulder_pan.json", robot))
    damping = float(full.fitted["shoulder_pan.damping"])
    friction = float(full.fitted["shoulder_pan.friction"])
    held = SysidResult(fitted={"shoulder_pan.damping": np.asarray(damping)})
    carrying = robot.with_parameters({"shoulder_pan.friction": friction})
    val = _load("validation_shoulder_pan.json", robot)
    both = SysidResult(
        fitted={
            "shoulder_pan.damping": np.asarray(damping),
            "shoulder_pan.friction": np.asarray(friction),
        }
    )
    assert cross_trajectory_validation(carrying, held, val) == pytest.approx(
        cross_trajectory_validation(robot, both, val), rel=1e-9
    )


def test_a_checkup_report_is_scored_like_the_fit_it_stores(robot):
    """A stored checkup report and a ``SysidResult`` of the same fit score alike."""
    from jaxterity.checkup import run_checkup

    card = run_checkup(
        [_DATA / "commanded_shoulder_pan.json"],
        serial="SN-1",
        calibration=_CALIB,
        now="2026-07-28T00:00:00+00:00",
        total_uncertainty=False,
    )
    fit = identify_closed_loop(robot, _load("commanded_shoulder_pan.json", robot))
    capture = _load("validation_shoulder_pan.json", robot)
    from_card = cross_trajectory_validation(robot, card, capture)
    from_fit = cross_trajectory_validation(robot, fit, capture)
    assert from_card == from_fit
    assert from_card["reduction"] > 0.20
