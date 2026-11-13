# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A physical unit's life, end to end, on the committed real LeKiwi captures.

One SO-101 arm on a LeKiwi base (serial ``LK-0001``), from its captures to a
drift alert, with no hand code between the library's calls:

1. plan the captures, with the interval each will give;
2. check the unit up against your own pass line, on held-out data and on a
   second, separately captured trajectory;
3. bind the fit to the unit's serial: its twin and its unit handle;
4. compare a log with the model, and name when they part;
5. recalibrate from new captures, review the two fits on the same held-out
   window, keep the old fit;
6. say whether an earlier verdict is still current, and what moved;
7. watch drift, with an alert that knows a pose from wear.

Every capture is a replay of a committed file: nothing drives a servo bus.
Run from a checkout: ``python examples/unit_life_so101.py``.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile

import numpy as np

from jaxterity import zoo
from jaxterity.calibrate import compare_fits, load_commanded_capture
from jaxterity.checkup import (
    CheckupReport,
    CheckupStore,
    build_capture_plan,
    carried_forward,
    run_checkup,
)
from jaxterity.checkup.stability import LEKIWI_BASE
from jaxterity.diagnostics import parity_report
from jaxterity.twin import lekiwi_twin, twin_staleness

HERE = pathlib.Path(__file__).resolve().parents[1]
DATA = HERE / "test" / "calibrate" / "data" / "lekiwi"
SESSIONS = HERE / "test" / "checkup" / "data"
CALIB = DATA / "calibration_final.json"
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
SERIAL = "LK-0001"
HOME = {
    "shoulder_pan": 1.916,
    "shoulder_lift": -0.8311,
    "elbow_flex": -1.5417,
    "wrist_flex": 0.1449,
    "wrist_roll": -0.5704,
}


def replay_pan(log, joint):
    """The user's model of the yaw axis: one inertia driven by the logged servo
    effort, integrated on its own 1 kHz time base (semi-implicit Euler)."""
    t = np.arange(log.t[0], log.t[-1], 1e-3)
    tau_servo = joint.K_t * np.interp(t, log.t, log.load_proxy) + joint.load_offset
    q, qd = np.empty_like(t), np.empty_like(t)
    q[0], qd[0] = log.q[0], 0.0
    for i in range(1, t.size):
        friction = joint.damping * qd[i - 1] + joint.friction * np.tanh(
            qd[i - 1] / 0.05
        )
        qd[i] = qd[i - 1] + 1e-3 * (tau_servo[i - 1] - friction) / joint.pose_feature
        q[i] = q[i - 1] + 1e-3 * qd[i]
    return t, {"q": q, "qd": qd}


def main() -> dict:
    out: dict = {}
    robot = zoo.load("so100")

    # 1. the plan: amplitudes vetted against tip-over, and the interval each gives
    plan = build_capture_plan(
        robot, str(CALIB), serial=SERIAL, base=LEKIWI_BASE, pose_rad=HOME
    )
    out["plan_widths"] = {
        e.joints[0]: e.predicted_half_width for e in plan.entries if e.kind == "joint"
    }

    # 2. the checkup: your pass line, the held-out tail and the second captures
    card = run_checkup(
        [DATA / f"commanded_{j}.json" for j in JOINTS],
        serial=SERIAL,
        calibration=CALIB,
        battery_trace=DATA / "aggregate_load_trace.json",
        now="2026-07-28T00:00:00+00:00",
        requirement=0.10,
        validation=[
            DATA / "validation_shoulder_pan.json",
            DATA / "validation_elbow_flex.json",
        ],
    )
    print(card.summary())
    store = CheckupStore(tempfile.mkdtemp())
    store.save(card)

    # 3. the fit bound to the unit: its twin and its unit handle
    unit = card.twin()
    out["unit_handle"], out["twin_serial"] = card.unit_handle, unit.serial

    # 4. a later log against the model: the error per signal, and when they part
    log = load_commanded_capture(
        DATA / "validation_shoulder_pan.json", robot, calibration=CALIB
    )
    later = run_checkup(
        [DATA / "validation_shoulder_pan.json"],
        serial=SERIAL,
        calibration=CALIB,
        now="2026-07-29T00:00:00+00:00",
    )
    pan = next(j for j in card.joints if j.joint == "shoulder_pan")
    pan = dataclasses.replace(
        pan, pose_feature=later.joints[0].pose_feature
    )  # at the log's own pose
    sim_t, sim = replay_pan(log, pan)
    logged = {"q": log.q, "qd": log.qd_measured}
    bands = {name: 0.10 * float(np.ptp(v)) for name, v in logged.items()}
    parity = parity_report(
        sim, logged, time=log.t, sim_time=sim_t, bands=bands, dwell=0.25
    )
    print(parity.summary())
    out["parted_at"] = parity.parted_at

    # 5. a recalibration from new captures: reviewed on one window, the old fit kept
    new = run_checkup(
        [DATA / "validation_shoulder_pan.json", DATA / "validation_elbow_flex.json"],
        serial=SERIAL,
        calibration=CALIB,
        now="2026-07-29T00:00:00+00:00",
    )
    standing = card.apply_to(robot)
    field = load_commanded_capture(
        DATA / "validation_shoulder_pan.json", standing, calibration=CALIB
    )
    review = compare_fits(standing, {"standing": card, "recalibration": new}, field)
    print(review.summary())
    store.save(new)
    recalibrated = new.apply_to(
        robot, previous=card
    )  # keeps what the new captures could not identify
    out["carried_forward"] = carried_forward(recalibrated)
    out["best"] = review.best

    # 6. is the verdict made on the reference model still current for this unit?
    reference = lekiwi_twin(SERIAL)
    status = twin_staleness(
        reference.attestation_handle, unit, history=[reference], rtol=1e-3
    )
    print(status.summary())
    out["stale"], out["moved"] = status.stale, status.moved

    # 7. drift with an alert, on the committed pair of cards (one protocol, run twice)
    pair = CheckupStore(tempfile.mkdtemp())
    for name in ("a", "b"):
        pair.save(
            CheckupReport.from_dict(
                json.loads((SESSIONS / f"lk0001_v2_session_{name}.json").read_text())
            )
        )
    alerts = pair.alerts(SERIAL, 0.30, calibration=CALIB)
    for alert in alerts:
        print(alert.summary())
    out["alerts"] = alerts
    return out


if __name__ == "__main__":
    main()
