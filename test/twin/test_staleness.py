# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Is a verdict still current for this unit, and if not, what moved?

A verdict (a preflight report, a capability sheet) carries the handle of the
twin it was made on. A handle comparison says only *that* the twin changed; the
query says which parameters moved and by how much, so a change of identity with
no number beyond a tolerance reads as that. The real case: the twin built from a
checkup of the committed LeKiwi captures against ``lekiwi_twin(serial)``, whose
robot is the committed calibration fitted on the same captures.
"""

from __future__ import annotations

import pathlib
import types

import pytest

from jaxterity.checkup import run_checkup
from jaxterity.twin import TwinStaleness, lekiwi_twin, twin_staleness

_DATA = pathlib.Path(__file__).parents[1] / "calibrate" / "data" / "lekiwi"
_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
_SERIAL = "LK-0001"


@pytest.fixture(scope="module")
def twins():
    report = run_checkup(
        [_DATA / f"commanded_{j}.json" for j in _JOINTS],
        serial=_SERIAL,
        calibration=_DATA / "calibration_final.json",
        battery_trace=_DATA / "aggregate_load_trace.json",
        now="2026-07-28T00:00:00+00:00",
        total_uncertainty=False,
    )
    return lekiwi_twin(_SERIAL), report.twin()


def test_the_current_twin_is_current(twins):
    _reference, unit = twins
    status = twin_staleness(unit.attestation_handle, unit)
    assert isinstance(status, TwinStaleness)
    assert status.current and not status.stale and status.moved == {}
    assert status.summary().startswith("current")


def test_a_refit_on_the_same_data_changes_identity_but_moves_nothing(twins):
    reference, unit = twins
    verdict = types.SimpleNamespace(twin_handle=reference.attestation_handle)
    status = twin_staleness(verdict, unit, history=[reference], rtol=1e-3)
    assert status.stale and status.resolved
    assert status.moved == {}
    # the numbers did change, by less than the tolerance
    friction = [
        k for k in status.changed if k.startswith("robot.") and k.endswith(".friction")
    ]
    assert len(friction) == len(_JOINTS)
    assert max(status.changed[k] for k in friction) < 1e-9
    assert {"offbody.V_oc", "offbody.R_int"} <= set(status.changed)
    assert (
        "robot provenance" in status.identity and "twin provenance" in status.identity
    )
    assert "identity changed, nothing moved beyond" in status.summary()


def test_without_a_tolerance_every_change_is_a_move(twins):
    reference, unit = twins
    status = twin_staleness(
        reference.attestation_handle, unit, history=[reference], rtol=0.0
    )
    assert set(status.moved) == set(status.changed)
    assert status.moved["offbody.V_oc"] == pytest.approx(abs(float(unit.V_oc) - 12.166))


def test_a_moved_parameter_is_named_with_its_change(twins):
    reference, unit = twins
    damping = float(unit.robot.joint_map["shoulder_pan"].damping)
    worn = unit.robot.with_parameters({"shoulder_pan.damping": 1.1 * damping})
    later = type(unit)(
        worn,
        serial=unit.serial,
        C_th=unit.C_th,
        R_th=unit.R_th,
        k_pwr=unit.k_pwr,
        V_oc=unit.V_oc,
        R_int=unit.R_int,
        k_i=unit.k_i,
        servo_names=unit.servo_names,
        provenance=unit.provenance,
    )
    status = twin_staleness(
        unit.attestation_handle, later, history=[reference, unit], rtol=1e-3
    )
    assert status.stale and set(status.moved) == {"robot.shoulder_pan.damping"}
    assert status.moved["robot.shoulder_pan.damping"] == pytest.approx(0.1 * damping)
    assert status.identity == ()
    assert "robot.shoulder_pan.damping" in status.summary()


def test_an_unknown_handle_is_stale_and_unresolved(twins):
    _reference, unit = twins
    status = twin_staleness("0" * 64, unit)
    assert status.stale and not status.resolved and status.moved == {}
    assert "not among" in status.summary()
