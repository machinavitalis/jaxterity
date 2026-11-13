# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A capture plan predicts the confidence interval each capture will give.

Each joint entry carries the predicted 95 % half-width of the damping and the
Coulomb friction its excitation identifies, for a torque-noise level the caller
gives or the reference unit's measured one. The prediction is checked against
the spread of closed-loop fits of simulated captures of that very entry at that
noise (``simulate_commanded_capture``, 40 seeds a joint).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.calibrate import (
    identify_closed_loop,
    load_commanded_capture,
    simulate_commanded_capture,
)
from jaxterity.checkup import (
    REFERENCE_TORQUE_NOISE_NM,
    build_capture_plan,
    predicted_half_width,
)
from jaxterity.checkup.stability import LEKIWI_BASE

_DATA = pathlib.Path(__file__).parents[1] / "calibrate" / "data" / "lekiwi"
_CALIB = _DATA / "calibration_final.json"
_HOME = {
    "shoulder_pan": 1.916,
    "shoulder_lift": -0.8311,
    "elbow_flex": -1.5417,
    "wrist_flex": 0.1449,
    "wrist_roll": -0.5704,
}
#: The stated factor: the predicted half-width is within it of the simulated
#: fits' 1.96-sigma spread wherever the fit is unbiased at that noise.
_FACTOR = 1.5
_SEEDS = 40


@pytest.fixture(scope="module")
def plan():
    return build_capture_plan(
        zoo.load("so100"),
        str(_CALIB),
        serial="LK-TEST",
        base=LEKIWI_BASE,
        pose_rad=_HOME,
    )


def test_each_plan_entry_carries_its_predicted_interval_widths():
    cal = {
        "calibrations": [
            {
                "joint": "shoulder_lift",
                "servo_id": 2,
                "sign": -1,
                "ticks_per_rad": 651.9,
                "offset_ticks": 1982.5,
                "range_min_ticks": 845,
                "range_max_ticks": 3120,
            }
        ]
    }
    plan = build_capture_plan(
        zoo.load("so100"),
        cal,
        serial="U",
        base=LEKIWI_BASE,
        pose_rad={"shoulder_lift": -0.83, "elbow_flex": -1.54, "shoulder_pan": 1.9},
    )
    entry = plan.entries[0].to_dict()
    assert set(entry["predicted_half_width"]) == {
        "shoulder_lift.damping",
        "shoulder_lift.friction",
    }
    assert all(w > 0 for w in entry["predicted_half_width"].values())
    assert entry["noise_nm"] == REFERENCE_TORQUE_NOISE_NM["shoulder_lift"]
    # the load trace identifies no joint channel: no widths
    assert (
        plan.entries[-1].kind == "load" and plan.entries[-1].predicted_half_width == {}
    )


def test_the_default_noise_is_the_reference_units_fit_residual():
    """Where the default comes from: each joint's closed-loop fit residual (RMS,
    training split) on the committed LeKiwi captures, to two significant figures."""
    robot = zoo.load("so100")
    for joint, noise in REFERENCE_TORQUE_NOISE_NM.items():
        cap = load_commanded_capture(
            _DATA / f"commanded_{joint}.json", robot, calibration=_CALIB
        )
        residual = identify_closed_loop(robot, cap).residuals["train_rms"]
        assert float(f"{residual:.2g}") == noise


def test_widths_scale_with_the_noise_and_round_trip(plan):
    from jaxterity.checkup import CapturePlan

    louder = build_capture_plan(
        zoo.load("so100"),
        str(_CALIB),
        serial="LK-TEST",
        base=LEKIWI_BASE,
        pose_rad=_HOME,
        noise_nm=0.1,
    )
    for e in louder.entries:
        if e.kind == "joint" and e.feasible:
            assert e.noise_nm == 0.1
            joint = e.joints[0]
            ratio = 0.1 / REFERENCE_TORQUE_NOISE_NM[joint]
            mine = next(p for p in plan.entries if p.joints == e.joints)
            for key, width in e.predicted_half_width.items():
                assert width == pytest.approx(ratio * mine.predicted_half_width[key])
    again = CapturePlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert again.entries == plan.entries


def _spread(plan, unit, robot):
    """Per feasible joint entry: (predicted / simulated 1.96-sigma spread, bias)."""
    rows = {r["joint"]: r for r in json.loads(_CALIB.read_text())["calibrations"]}
    out = {}
    for e in plan.entries:
        if e.kind != "joint" or not e.feasible:
            continue
        joint = e.joints[0]
        row = rows[joint]
        tpr = float(row["ticks_per_rad"])
        centre = (
            row["sign"]
            * (e.center_ticks[str(e.servo_ids[0])] - row["offset_ticks"])
            / tpr
        )
        fits = np.asarray(
            [
                [
                    identify_closed_loop(
                        robot,
                        simulate_commanded_capture(
                            unit,
                            joint,
                            amp_rad=e.amp_ticks / tpr,
                            center_rad=centre,
                            pose_rad=_HOME,
                            duration_s=e.duration_s,
                            rate_hz=e.rate_hz,
                            noise_nm=e.noise_nm,
                            seed=seed,
                        ),
                    ).residuals[key]
                    for key in ("viscous_damping", "coulomb_friction")
                ]
                for seed in range(_SEEDS)
            ]
        )
        spread = 1.96 * fits.std(axis=0, ddof=1)
        predicted = np.asarray(
            [e.predicted_half_width[f"{joint}.{c}"] for c in ("damping", "friction")]
        )
        bias = fits[:, 0].mean() / float(unit.joint_map[joint].damping) - 1.0
        out[joint] = (predicted / spread, bias)
    return out


def test_predicted_widths_match_the_spread_of_simulated_fits():
    """At a fiftieth of the reference noise every fit is unbiased (under 5 %),
    and every predicted width is within the factor of the spread."""
    unit = zoo.calibrated("so100")  # the simulated unit, and the plan's stand-in
    quiet = {j: v / 50 for j, v in REFERENCE_TORQUE_NOISE_NM.items()}
    plan = build_capture_plan(
        unit,
        str(_CALIB),
        serial="LK-TEST",
        base=LEKIWI_BASE,
        pose_rad=_HOME,
        noise_nm=quiet,
    )
    measured = _spread(plan, unit, zoo.load("so100"))
    assert len(measured) == 6
    for joint, (ratio, bias) in measured.items():
        assert abs(bias) < 0.05, (joint, bias)
        assert np.all((1 / _FACTOR <= ratio) & (ratio <= _FACTOR)), (joint, ratio)


def test_at_the_reference_noise_the_width_bounds_a_biased_fit_from_above():
    """Where the noise swamps a joint's torque signal the fit is biased toward
    zero and spreads less than predicted: the width is then an upper bound."""
    unit = zoo.calibrated("so100")
    plan = build_capture_plan(
        unit, str(_CALIB), serial="LK-TEST", base=LEKIWI_BASE, pose_rad=_HOME
    )
    measured = _spread(plan, unit, zoo.load("so100"))
    biased = {j for j, (_ratio, bias) in measured.items() if abs(bias) >= 0.15}
    assert "shoulder_pan" in biased  # the yaw joint, tucked: tiny inertia
    for joint, (ratio, bias) in measured.items():
        assert np.all(ratio >= 1 / _FACTOR), (joint, ratio)
        if abs(bias) < 0.15:
            assert np.all(ratio <= _FACTOR), (joint, ratio)


def test_predicted_half_width_is_the_fits_least_squares_interval():
    from jaxterity.calibrate.closed_loop import _filtered_derivatives

    robot = zoo.calibrated("so100")
    args = dict(center_rad=-0.83, pose_rad=_HOME, duration_s=16.0, rate_hz=80.0)
    w = predicted_half_width(robot, "shoulder_lift", 0.3, noise_nm=0.05, **args)
    cap = simulate_commanded_capture(robot, "shoulder_lift", amp_rad=0.3, **args)
    qd, _ = _filtered_derivatives(cap, 6.0)
    n = int(0.7 * cap.n_samples)
    design = np.column_stack(
        [cap.load_proxy, np.ones_like(qd), -qd, -np.tanh(qd / 0.05)]
    )[:n]
    cov = 0.05**2 * np.linalg.inv(design.T @ design)
    assert w["damping"] == pytest.approx(1.96 * np.sqrt(cov[2, 2]))
    assert w["friction"] == pytest.approx(1.96 * np.sqrt(cov[3, 3]))
