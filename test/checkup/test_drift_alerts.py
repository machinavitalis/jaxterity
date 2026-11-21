# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Drift alerts that know a pose from wear.

The only real drift series is the committed pair of report cards: one protocol,
run twice on LK-0001. ``shoulder_pan``'s damping is up 229 %, which any
threshold flags, and the cause is the arm's pose (the held pose differed by
2,094 ticks on the elbow). An alert must say so. The wear case is planted on the
real baseline: the elbow's damping grows 8 % of its first value per checkup.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from jaxterity.checkup import CheckupReport, CheckupStore, DriftAlert, run_checkup

_HERE = pathlib.Path(__file__).parent
_SESSIONS = [_HERE / "data" / f"lk0001_v2_session_{s}.json" for s in ("a", "b")]
_LEKIWI = _HERE.parents[0] / "calibrate" / "data" / "lekiwi"
_CALIB = _LEKIWI / "calibration_final.json"
_THRESHOLD = 0.30  # twice the unit's measured repeat band (test_paired_sessions)


def _cards():
    return [CheckupReport.from_dict(json.loads(p.read_text())) for p in _SESSIONS]


@pytest.fixture
def pair(tmp_path):
    store = CheckupStore(tmp_path)
    for card in _cards():
        store.save(card)
    return store, "LK-0001"


def _series(
    base: CheckupReport, serial: str, growth: float, n: int
) -> list[CheckupReport]:
    """``n`` checkups of one protocol; the elbow's damping grows ``growth`` per run."""
    elbow = next(j for j in base.joints if j.joint == "elbow_flex").damping
    cards = []
    for k in range(n):
        joints = tuple(
            dataclasses.replace(j, damping=elbow * (1 + growth * k))
            if j.joint == "elbow_flex"
            else j
            for j in base.joints
        )
        cards.append(dataclasses.replace(base, serial=serial, joints=joints))
    return cards


def test_the_real_pair_alerts_on_shoulder_pan_and_says_the_pose_changed(pair):
    store, serial = pair
    alerts = store.alerts(serial, _THRESHOLD)
    assert all(isinstance(a, DriftAlert) for a in alerts)
    pan = next(a for a in alerts if a.series == "shoulder_pan.damping")
    assert pan.run == 2 and pan.change == pytest.approx(2.29, abs=0.01)
    assert pan.threshold == _THRESHOLD
    assert pan.pose_changed
    assert any("shoulder_pan: held pose differs" in w for w in pan.warnings)
    # the cards carry no pose feature: without a calibration it cannot say how much
    assert pan.pose is None and pan.explained_by_pose is None
    assert "pose changed" in pan.summary()
    # every alert on this pair comes with the pose change that applies to it
    assert all(a.pose_changed for a in alerts)


def test_with_the_calibration_the_alert_says_the_pose_explains_it(pair):
    store, serial = pair
    pan = next(
        a
        for a in store.alerts(serial, _THRESHOLD, calibration=_CALIB)
        if a.series == "shoulder_pan.damping"
    )
    assert pan.pose is not None
    assert pan.pose["damping_ratio"] == pytest.approx(3.29, abs=0.01)
    assert pan.pose["feature_ratio"] == pytest.approx(3.42, abs=0.01)
    assert pan.pose["normalized_ratio"] == pytest.approx(0.96, abs=0.01)
    assert pan.explained_by_pose is True
    assert "follows the pose" in pan.summary()


def test_old_cards_are_attributed_when_the_calibration_is_given(pair):
    store, serial = pair
    assert store.pose_attribution(serial) == {}
    attributed = store.pose_attribution(serial, calibration=_CALIB)
    assert attributed["shoulder_pan"]["normalized_ratio"] == pytest.approx(
        0.96, abs=0.01
    )


def test_a_worn_unit_alerts_at_the_first_checkup_past_the_threshold(tmp_path):
    store = CheckupStore(tmp_path)
    base = _cards()[0]
    for card in _series(base, "LK-WORN", 0.08, 8) + _series(base, "LK-HEALTHY", 0.0, 8):
        store.save(card)
    worn = store.alerts("LK-WORN", _THRESHOLD)
    assert [a.series for a in worn] == ["elbow_flex.damping"]
    # 1 + 0.08 k first exceeds 1.30 at k = 4: the fifth checkup
    assert worn[0].run == 5 and worn[0].change == pytest.approx(0.32)
    assert worn[0].warnings == () and not worn[0].pose_changed
    assert store.alerts("LK-HEALTHY", _THRESHOLD) == ()
    # a threshold per parameter: by series name, or by channel for every joint
    assert store.alerts("LK-WORN", {"elbow_flex.damping": 0.5})[0].run == 8
    assert [a.series for a in store.alerts("LK-WORN", {"damping": 0.3})] == [
        "elbow_flex.damping"
    ]
    assert store.alerts("LK-WORN", {"friction": 0.3}) == ()


def test_new_cards_record_the_held_pose_and_attribute_without_a_calibration(tmp_path):
    joints = ("shoulder_pan", "elbow_flex")
    store = CheckupStore(tmp_path)
    for kind, now in (
        ("commanded", "2026-07-28T00:00:00+00:00"),
        ("validation", "2026-07-29T00:00:00+00:00"),
    ):
        card = run_checkup(
            [_LEKIWI / f"{kind}_{j}.json" for j in joints],
            serial="LK-0001",
            calibration=_CALIB,
            now=now,
            total_uncertainty=False,
        )
        assert card.schema == "jaxterity-checkup-v3"
        for j in card.joints:
            assert j.pose_rad is not None and len(j.pose_rad) == 6
            assert j.pose_feature is not None
        store.save(card)
    attributed = store.pose_attribution("LK-0001")
    assert set(attributed) == set(joints)
    restored = store.runs("LK-0001")[-1]
    assert restored.joints[0].pose_rad == card.joints[0].pose_rad


def test_a_card_without_the_new_fields_still_loads():
    card = run_checkup(
        [_LEKIWI / "commanded_shoulder_pan.json"],
        serial="LK-0001",
        calibration=_CALIB,
        now="2026-07-28T00:00:00+00:00",
        total_uncertainty=False,
    )
    doc = card.to_dict()
    for key in ("unit_handle", "unidentified"):
        del doc[key]
    for joint in doc["joints"]:
        for key in ("requirement", "validation", "pose_rad"):
            del joint[key]
    old = CheckupReport.from_dict(doc)
    assert old.schema == "jaxterity-checkup-v3"
    assert old.joints[0].pose_rad is None and old.joints[0].requirement is None
    assert old.joints[0].validation is None
    assert old.unit_handle == card.unit_handle  # derived, so an old card has one


def test_a_series_that_changes_where_its_fit_takes_gravity_from_says_so(tmp_path):
    """The same capture, fitted with the proxy's gravity, then with the model's:
    the elbow's damping moves past any threshold, and that is method, not wear."""
    store = CheckupStore(tmp_path)
    capture = [_LEKIWI / "commanded_elbow_flex.json"]
    for gravity in ("proxy", "model"):
        store.save(
            run_checkup(
                capture,
                serial="LK-0001",
                calibration=_CALIB,
                now="2026-01-01T00:00:00+00:00",
                total_uncertainty=False,
                gravity=gravity,
            )
        )
    alerts = store.alerts("LK-0001", _THRESHOLD)
    (alert,) = (a for a in alerts if a.series == "elbow_flex.damping")
    assert alert.run == 2 and alert.change > _THRESHOLD
    assert alert.warnings == (
        "run 1 → run 2: elbow_flex: the fit took its gravity torque from the proxy, "
        "then from the model",
    )
    assert "the fits took the gravity torque differently" in alert.summary()
    assert "capture protocol" not in alert.summary()
    (line,) = store.drift_warnings("LK-0001")
    assert line.startswith("run 1 → run 2: elbow_flex: the fit took its gravity")
