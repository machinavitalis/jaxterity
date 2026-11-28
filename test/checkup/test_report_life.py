# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A checkup report across a unit's life: recalibration, identity, requirement.

The committed real LeKiwi captures give two checkups of one unit: the six
commanded captures (the standing fit) and the two separately captured
``validation_<joint>`` trajectories (a later recalibration, in another pose). On
the second, ``elbow_flex``'s Coulomb friction comes out non-positive and is held,
which is what makes the carry-forward checkable on real data.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from jaxterity import zoo
from jaxterity.checkup import CheckupReport, run_checkup

_DATA = pathlib.Path(__file__).parents[1] / "calibrate" / "data" / "lekiwi"
_CALIB = _DATA / "calibration_final.json"
_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
_VALIDATED = ("shoulder_pan", "elbow_flex")
_SESSION_A = pathlib.Path(__file__).parent / "data" / "lk0001_v2_session_a.json"


def _checkup(paths, serial="LK-0001", now="2026-07-28T00:00:00+00:00", **kw):
    return run_checkup(
        list(paths),
        serial=serial,
        calibration=_CALIB,
        now=now,
        total_uncertainty=False,
        **kw,
    )


@pytest.fixture(scope="module")
def standing() -> CheckupReport:
    return _checkup(
        [_DATA / f"commanded_{j}.json" for j in _JOINTS],
        battery_trace=_DATA / "aggregate_load_trace.json",
    )


@pytest.fixture(scope="module")
def recalibration() -> CheckupReport:
    return _checkup(
        [_DATA / f"validation_{j}.json" for j in _VALIDATED],
        now="2026-07-29T00:00:00+00:00",
    )


# --- the channels a recalibration could not identify -----------------------------


def test_a_report_lists_the_channels_it_did_not_identify(standing, recalibration):
    assert standing.unidentified() == ()
    assert recalibration.unidentified() == ("elbow_flex.friction",)
    assert "elbow_flex.friction" not in recalibration.fitted()
    assert recalibration.to_dict()["unidentified"] == ["elbow_flex.friction"]


def test_a_recalibration_keeps_the_previous_value_of_what_it_did_not_identify(
    standing, recalibration
):
    from jaxterity.checkup import carried_forward

    baseline = zoo.load("so100")
    previous = {j.joint: j for j in standing.joints}
    unit = recalibration.apply_to(baseline, previous=standing)
    # the channel the new capture could not identify keeps the standing fit ...
    assert (
        float(unit.joint_map["elbow_flex"].friction) == previous["elbow_flex"].friction
    )
    assert previous["elbow_flex"].friction > 0.004
    # ... the channels it did identify take the new fit ...
    for key, value in recalibration.fitted().items():
        joint, _, field = key.partition(".")
        assert float(getattr(unit.joint_map[joint], field)) == value
    # ... and the robot records which value was carried forward, from which fit
    assert carried_forward(unit) == {
        "elbow_flex.friction": previous["elbow_flex"].telemetry_hash
    }
    # without a previous fit the report still builds what it describes
    alone = recalibration.apply_to(baseline)
    assert float(alone.joint_map["elbow_flex"].friction) == 0.0
    assert alone.attestation_handle == recalibration.attestation_handle
    assert carried_forward(alone) == {}
    assert unit.attestation_handle != alone.attestation_handle


# --- the unit's handle --------------------------------------------------------------


def test_two_serials_give_two_unit_handles_and_one_serial_one():
    pan = [_DATA / "commanded_shoulder_pan.json"]
    a = _checkup(pan, serial="SN-A")
    b = _checkup(pan, serial="SN-B")
    again = _checkup(pan, serial="SN-A")
    # the calibrated robot is the same; the unit is not
    assert a.attestation_handle == b.attestation_handle
    assert a.unit_handle != b.unit_handle
    assert again.unit_handle == a.unit_handle


def test_the_battery_fit_is_part_of_the_unit_handle():
    pan = [_DATA / "commanded_shoulder_pan.json"]
    bench = _checkup(pan)
    mobile = _checkup(pan, battery_trace=_DATA / "aggregate_load_trace.json")
    assert bench.attestation_handle == mobile.attestation_handle
    assert bench.unit_handle != mobile.unit_handle
    assert mobile.unit_document()["battery"]["V_oc"] == mobile.battery.V_oc


def test_an_old_report_still_loads_and_gives_its_unit_handle():
    from jaxterity.diagnostics.canonical import canonical_handle

    payload = json.loads(_SESSION_A.read_text())
    assert "unit_handle" not in payload  # written before the field existed
    old = CheckupReport.from_dict(payload)
    assert old.schema == "jaxterity-checkup-v2"
    # a reader recomputes it from the report's own fields
    assert old.unit_handle == canonical_handle(old.unit_document()).split(":", 1)[1]
    assert old.unit_document()["serial"] == old.serial
    assert old.unit_document()["attestation_handle"] == old.attestation_handle
    again = CheckupReport.from_dict(old.to_dict())
    assert again.to_dict()["unit_handle"] == old.unit_handle


# --- the unit's twin, in one call ------------------------------------------------


def test_a_report_builds_the_units_twin_bound_to_its_serial(standing):
    unit = standing.twin()
    assert unit.serial == standing.serial
    assert unit.robot.attestation_handle == standing.attestation_handle
    assert unit.has_battery
    assert float(unit.V_oc) == standing.battery.V_oc
    assert float(unit.R_int) == standing.battery.R_int
    assert unit.provenance == (
        ("battery.thevenin", "1.0", standing.battery.telemetry_hash),
    )
    assert unit.n_servos == len(_JOINTS)
    assert (
        unit.with_serial("LK-SOMEONE-ELSE").attestation_handle
        != unit.attestation_handle
    )


def test_a_reports_twin_reads_its_thermal_parameters_from_the_robot(standing):
    unit = standing.twin()
    for field, value in (("C_th", 15.0), ("R_th", 4.0), ("k_pwr", 6.0)):
        assert getattr(unit, field).tolist() == [value] * len(_JOINTS)


def test_a_bench_report_builds_a_twin_without_a_battery():
    bench = _checkup([_DATA / "commanded_shoulder_pan.json"])
    unit = bench.twin()
    assert not unit.has_battery and unit.provenance == ()


def test_a_recalibrations_twin_keeps_what_it_did_not_identify(standing, recalibration):
    unit = recalibration.twin(previous=standing)
    elbow = next(j for j in standing.joints if j.joint == "elbow_flex")
    assert float(unit.robot.joint_map["elbow_flex"].friction) == elbow.friction


# --- the user's pass line, and the second capture ---------------------------------


def _held_out_levels(report):
    return {g.scope: g.level for g in report.gates if g.gate == "held-out"}


def test_a_stricter_requirement_turns_a_pass_into_a_fail(standing):
    commanded = [_DATA / f"commanded_{j}.json" for j in _JOINTS]
    reductions = {j.joint: j.held_out["reduction"] for j in standing.joints}
    # the built-in pass line (10 %) passes every joint; elbow_flex is at 15.7 %
    assert standing.passed and set(_held_out_levels(standing).values()) == {"pass"}
    assert 0.10 < reductions["elbow_flex"] < 0.20
    strict = _checkup(commanded, requirement=0.20)
    levels = _held_out_levels(strict)
    assert levels["elbow_flex"] == "fail" and not strict.passed
    assert {j for j, lvl in levels.items() if lvl == "fail"} == {
        j for j, r in reductions.items() if r < 0.20
    }
    assert all(j.requirement == 0.20 for j in strict.joints)
    # per joint: only the named joint is held to it
    one = _checkup(commanded, requirement={"elbow_flex": 0.20})
    assert [s for s, lvl in _held_out_levels(one).items() if lvl != "pass"] == [
        "elbow_flex"
    ]
    assert {j.joint: j.requirement for j in one.joints}["shoulder_pan"] is None
    # the same captures, the same numbers: only the verdict moved
    assert [j.held_out for j in strict.joints] == [j.held_out for j in standing.joints]
    again = CheckupReport.from_dict(json.loads(json.dumps(strict.to_dict())))
    assert [j.requirement for j in again.joints] == [0.20] * len(_JOINTS)
    assert not again.passed


def test_a_requirement_must_be_a_fraction_of_a_known_joint():
    from jaxterity.errors import CalibrationError

    pan = [_DATA / "commanded_shoulder_pan.json"]
    with pytest.raises(CalibrationError, match="requirement"):
        _checkup(pan, requirement=1.5)
    with pytest.raises(CalibrationError, match="wrist_flex"):
        _checkup(pan, requirement={"wrist_flex": 0.2})


def test_validation_captures_are_scored_on_the_card_beside_the_held_out_tail():
    from jaxterity.calibrate import (
        cross_trajectory_validation,
        identify_closed_loop,
        load_commanded_capture,
    )

    card = _checkup(
        [_DATA / f"commanded_{j}.json" for j in _JOINTS],
        validation=[_DATA / f"validation_{j}.json" for j in _VALIDATED],
    )
    robot = zoo.load("so100")
    joints = {j.joint: j for j in card.joints}
    gates = {g.scope: g for g in card.gates if g.gate == "second-capture"}
    for joint in _VALIDATED:
        fit = identify_closed_loop(
            robot,
            load_commanded_capture(
                _DATA / f"commanded_{joint}.json", robot, calibration=_CALIB
            ),
        )
        other = load_commanded_capture(
            _DATA / f"validation_{joint}.json", robot, calibration=_CALIB
        )
        expected = cross_trajectory_validation(robot, fit, other)
        second = joints[joint].validation
        assert second is not None
        for key in ("rms_baseline", "rms_fitted", "reduction"):
            assert second[key] == expected[key]
        # hashed as the card hashes its own captures: the parsed capture
        parsed = json.loads((_DATA / f"validation_{joint}.json").read_text())
        assert (
            second["telemetry_hash"]
            == load_commanded_capture(parsed, robot).source_hash
        )
        assert gates[joint].level == "pass"
    assert set(gates) == set(_VALIDATED)
    assert all(joints[j].validation is None for j in _JOINTS if j not in _VALIDATED)
    again = CheckupReport.from_dict(json.loads(json.dumps(card.to_dict())))
    assert again.joints == card.joints


def test_a_validation_capture_needs_its_joint_fitted():
    from jaxterity.errors import CalibrationError

    with pytest.raises(CalibrationError, match="elbow_flex"):
        _checkup(
            [_DATA / "commanded_shoulder_pan.json"],
            validation=[_DATA / "validation_elbow_flex.json"],
        )
