# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Per-unit health checkup: compose capture → fit → gates → report card.

This module owns the ``jaxterity checkup`` pipeline: it takes one unit's
commanded-excitation captures (``scripts/lekiwi_commanded_capture.py``), runs
the closed-loop friction fit per joint
(:func:`~jaxterity.calibrate.identify_closed_loop`), optionally fits the
battery Thévenin sag (:func:`~jaxterity.calibrate.fit_battery_sag`), evaluates
a fixed set of pass/warn/fail **gates**, and emits a :class:`CheckupReport` —
a JSON-serializable report card carrying the fitted parameters with
confidence intervals, the held-out fit quality versus the frictionless URDF
baseline, coarse actuation-health checks, and the unit's attestation handle.

The gates are deliberately conservative and each carries a human-readable
``detail`` and ``remedy``. The fidelity score is a documented, versioned
formula over measurable quantities (see :func:`_score`) — a triage number,
not a certification. What this checkup does **not** measure (v0): backlash,
thermal parameters (the short captures carry no usable thermal signal), and
anything requiring a second reference unit.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .. import zoo
from ..calibrate import (
    fit_battery_sag,
    identify_closed_loop,
    load_bus_load_trace,
    load_commanded_capture,
)
from ..errors import CalibrationError
from ..robot import Robot
from .protocol import CaptureProtocol, capture_protocol
from .stability import MULTISINE_KIND_V1, multisine_peak_to_peak

if TYPE_CHECKING:
    from ..twin import Twin

#: v2 adds the pinned capture protocol (:mod:`jaxterity.checkup.protocol`). A v1
#: report is read back with ``protocol=None`` — honest: those runs predate the
#: pin, so nothing can claim their method matched anything.
#: v3 adds the two things a bare Wald interval and a bare scalar could not say:
#: the *total* uncertainty (statistical + capture-length, see
#: :mod:`jaxterity.checkup.uncertainty`) and the pose the parameter was measured
#: at (:mod:`jaxterity.calibrate.pose_conditioned`). Both were measured to matter
#: on this hardware — the Wald interval understated by ~4x and shoulder_pan's
#: damping moved 3.29x with pose alone — so a report that omits them is a
#: quantified claim that is wrong, not merely an incomplete one.
#: v3 has since gained optional fields, without a new version id: the user's pass
#: line per joint (``requirement``), the score on a separately captured
#: trajectory (``validation``), the held pose itself (``pose_rad``), and, in the
#: JSON, ``unit_handle`` and ``unidentified``. A reader ignores the keys it does
#: not know, and a report without them loads with the fields empty.
SCHEMA = "jaxterity-checkup-v3"
SCHEMA_V2 = "jaxterity-checkup-v2"
SCHEMA_V1 = "jaxterity-checkup-v1"
SCORE_FORMULA_VERSION = "1"
#: The provenance recipe name of a channel :meth:`CheckupReport.apply_to` carried
#: forward from a previous report instead of fitting it.
CARRIED_FORWARD_RECIPE = "checkup.carried_forward"
#: The version of :meth:`CheckupReport.unit_document`, an input to the unit handle.
UNIT_HANDLE_VERSION = 1
#: The battery fit's provenance record on a report's twin (as ``fit_battery_sag``
#: names its recipe).
_BATTERY_RECIPE = "battery.thevenin"
_BATTERY_RECIPE_VERSION = "1.0"

#: Gate thresholds (documented in each gate's detail string).
_HELD_OUT_PASS = 0.10
_CONFIDENCE_REL_SE = 0.5
_RESPONSE_RATIO_BAND = (0.3, 2.5)
_REFERENCE_RATIO_BAND = (1.0 / 3.0, 3.0)
_BATTERY_R2_MIN = 0.5
_BATTERY_MARGIN_PASS_V = 0.3


@dataclasses.dataclass(frozen=True)
class Gate:
    """One pass/warn/fail verdict with its reason and remedy.

    ``level`` is ``"pass"`` / ``"warn"`` / ``"fail"``; only ``"fail"`` makes
    the overall checkup fail. ``scope`` names what was judged (a joint name,
    ``"battery"``, or ``"unit"``).
    """

    gate: str
    scope: str
    level: str
    detail: str
    remedy: str = ""

    @property
    def ok(self) -> bool:
        """Whether this gate is non-fatal (pass or warn)."""
        return self.level != "fail"


@dataclasses.dataclass(frozen=True)
class JointCheckup:
    """One joint's fitted parameters, confidence, and health metrics.

    ``damping`` / ``friction`` are the identified viscous (N·m·s/rad) and
    Coulomb (N·m) channels — ``None`` when the raw fit came out non-positive
    and the channel was *held* at the (frictionless) prior. The ``*_ci95``
    intervals are Wald intervals from the least-squares covariance.
    ``held_out`` carries the torque-prediction RMS of the frictionless
    baseline vs the fit on the capture's held-out tail, and the reduction
    fraction. ``response_ratio`` is measured peak-to-peak motion over the
    excitation's commanded peak-to-peak — a coarse dead-joint check.

    ``damping_total_ci95`` is the interval to **quote**: the Wald interval
    combined in quadrature with the capture-length bias measured by re-fitting on
    sub-windows (:func:`jaxterity.checkup.total_uncertainty`). On the reference
    capture the Wald interval did not contain its own sub-window re-fits and the
    systematic term was 3.7x the statistical one, so ``damping_ci95`` alone
    understates by roughly 4x. It is kept alongside rather than replaced, because
    the split is the information: ``damping_bias_fraction`` is the share of the
    total *variance* that is capture-length dependence. Both are ``None`` when
    the run did not measure the ladder.

    ``pose_feature`` is the value of the pose variable this joint's friction
    actually depends on, at the pose it was measured at — axis inertia for a yaw
    axis, gravity torque for a pitch axis, named by ``pose_feature_name``. Two
    fits of the same joint at different values of it are not comparable: on
    LK-0001 shoulder_pan's damping moved **3.29x** between identical excitation
    recipes purely because the arm was extended differently, and the ratio
    damping/inertia was consistent to 4 % across the two. Recording it is what
    makes a later comparison checkable rather than a guess.

    ``requirement`` is the user's pass line for the held-out reduction (a
    fraction; ``None``: the built-in 10 % with its warn band), given to
    :func:`run_checkup`. ``validation`` is the fit scored on a separately
    captured trajectory of the joint (``rms_baseline`` / ``rms_fitted`` N·m,
    ``reduction``, and the capture's ``telemetry_hash``;
    :func:`~jaxterity.calibrate.cross_trajectory_validation`), or ``None`` when
    no such capture was given. ``pose_rad`` is the arm's held pose during this
    joint's capture, rad by joint name (the excited joint at its held position),
    or ``None`` when no full calibration was given to convert it.

    Every quoted interval stays inside its parameter's physical bound: damping
    and friction are at or above zero, so an interval that reached below zero is
    **clipped** there (``SysidResult.interval(bounded=True)``), which keeps its
    95 % coverage. ``clipped`` maps each interval field that was clipped
    (``"friction_ci95"``, ``"damping_ci95"``, ``"damping_total_ci95"``) to the
    interval before clipping, and :meth:`interval_note` says it in words; the
    confidence gate judges the width before clipping. ``None``: nothing clipped.

    ``gravity`` says where the fit took the joint's gravity torque from
    (:func:`~jaxterity.calibrate.identify_closed_loop`'s ``gravity``):
    ``"proxy"``, the duty proxy's ``K_t`` and ``load_offset`` carry it, or
    ``"model"``, the robot's gravity torque at each logged pose is part of the
    servo's torque and ``K_t``/``load_offset`` carry what is left. Replay the
    twin with the same mode (``replay_parity(..., gravity=row.gravity)``).
    A report written before the field existed reads as ``"proxy"``.
    """

    joint: str
    servo_id: int
    n_samples: int
    damping: float | None
    friction: float | None
    damping_ci95: tuple[float, float] | None
    friction_ci95: tuple[float, float] | None
    held: tuple[str, ...]
    held_out: dict[str, float]
    K_t: float
    load_offset: float
    response_ratio: float | None
    telemetry_hash: str
    damping_total_ci95: tuple[float, float] | None = None
    damping_bias_fraction: float | None = None
    pose_feature: float | None = None
    pose_feature_name: str = ""
    requirement: float | None = None
    validation: dict[str, Any] | None = None
    pose_rad: dict[str, float] | None = None
    clipped: dict[str, tuple[float, float]] | None = None
    gravity: str = "proxy"

    def to_dict(self) -> dict[str, Any]:
        """Plain-JSON form."""
        d = dataclasses.asdict(self)
        d["held"] = list(self.held)
        for k in ("damping_ci95", "friction_ci95", "damping_total_ci95"):
            if d[k] is not None:
                d[k] = list(d[k])
        if d["clipped"] is not None:
            d["clipped"] = {k: list(v) for k, v in d["clipped"].items()}
        return d

    def interval_note(self, field: str) -> str:
        """How the quoted interval ``field`` was bounded, in words ("" if it was not).

        Args
        ----
        field : str
            ``"friction_ci95"``, ``"damping_ci95"`` or ``"damping_total_ci95"``.

        Returns
        -------
        str
            E.g. ``"[0, 0.0307], clipped at 0 (its physical bound): the 95 %
            interval [-0.00129, 0.0307] reaches below it"``.
        """
        raw = (self.clipped or {}).get(field)
        quoted = getattr(self, field)
        if raw is None or quoted is None:
            return ""
        below = raw[0] < quoted[0]
        bound = quoted[0] if below else quoted[1]
        return (
            f"[{quoted[0]:.3g}, {quoted[1]:.3g}], clipped at {bound:.3g} (its "
            f"physical bound): the 95 % interval [{raw[0]:.3g}, {raw[1]:.3g}] "
            f"reaches {'below' if below else 'above'} it"
        )


@dataclasses.dataclass(frozen=True)
class BatteryCheckup:
    """The battery Thévenin fit and the brownout margin it implies.

    ``predicted_min_v`` is ``V_oc - R_int * peak_current`` at the trace's
    observed peak aggregate current; ``margin_v`` is that minus the declared
    ``bus_floor_v``. The current scale is the duty-proxy frame of
    :func:`~jaxterity.calibrate.fit_battery_sag` (see its caveat), so the
    margin is a scenario estimate, not a calibrated absolute prediction.
    """

    V_oc: float
    R_int: float
    r_squared: float
    sag_v: float
    peak_current_a: float
    bus_floor_v: float
    predicted_min_v: float
    margin_v: float
    telemetry_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Plain-JSON form."""
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CheckupReport:
    """The full per-unit report card (JSON round-trippable).

    ``score`` maps component names to 0–100 integers plus ``"total"``;
    the formula is versioned (``score_formula``) and documented in
    :func:`_score`. ``attestation_handle`` is the calibrated robot's handle
    after all fitted channels are bound — two units with different fits get
    different handles, and a recalibration changes it. :attr:`unit_handle`
    adds the serial and the battery fit, so it names the unit, not just its
    robot model.
    """

    schema: str
    serial: str
    robot: str
    created_utc: str
    engine_version: str
    baseline: str
    joints: tuple[JointCheckup, ...]
    battery: BatteryCheckup | None
    gates: tuple[Gate, ...]
    score: dict[str, int]
    score_formula: str
    attestation_handle: str
    protocol: CaptureProtocol | None = None

    @property
    def protocol_hash(self) -> str | None:
        """The pinned capture protocol's hash, or ``None`` for an unpinned run.

        Two runs of the same unit are comparable as a *drift* series only when
        this matches — see :mod:`jaxterity.checkup.protocol` and
        :meth:`jaxterity.checkup.CheckupStore.drift_warnings`.
        """
        return self.protocol.hash if self.protocol is not None else None

    @property
    def passed(self) -> bool:
        """True when no gate failed (warns allowed)."""
        return all(g.ok for g in self.gates)

    # attestation: invariant — the robot's handle is unchanged; the unit handle
    # is a separate digest over it, the serial and the battery fit.
    def unit_document(self) -> dict[str, Any]:
        """What :attr:`unit_handle` digests: the unit's identity, as plain JSON.

        The serial, the calibrated robot's :attr:`attestation_handle`, and the
        battery fit (``V_oc``, ``R_int`` and its telemetry hash; ``None`` for a
        bench unit), under ``"unit_handle_version": 1``. Every field is in the
        report itself, so a reader of any report, old ones included, recomputes
        the handle from it.
        """
        battery = (
            None
            if self.battery is None
            else {
                "V_oc": float(self.battery.V_oc),
                "R_int": float(self.battery.R_int),
                "telemetry_hash": self.battery.telemetry_hash,
            }
        )
        return {
            "unit_handle_version": UNIT_HANDLE_VERSION,
            "serial": self.serial,
            "attestation_handle": self.attestation_handle,
            "battery": battery,
        }

    @property
    def unit_handle(self) -> str:
        """This unit's handle: its serial, its calibrated robot and its battery.

        :attr:`attestation_handle` is the calibrated *robot*'s handle, so the same
        captures checked up under two serials give one robot handle. This one is
        a BLAKE3 digest of :meth:`unit_document` (the canonical JSON of
        :mod:`jaxterity.diagnostics.canonical`), so two serials give two unit
        handles, a battery refit changes it, and the same unit checked up on the
        same captures gives the same handle twice. It is derived, not stored:
        :meth:`to_dict` writes it for readers, and an old report gets one.

        Returns
        -------
        str
            The hex digest.
        """
        from ..diagnostics.canonical import canonical_handle

        return canonical_handle(self.unit_document()).split(":", 1)[1]

    def fitted(self) -> dict[str, float]:
        """The plant parameters the checkup identified, in the
        :meth:`Robot.with_parameters` convention: ``"<joint>.damping"`` and
        ``"<joint>.friction"`` for each channel that was fitted (a held channel
        stays at the baseline and is absent). ``K_t`` and ``load_offset`` are
        measurement calibrations of the duty proxy, not plant parameters, and
        are not here."""
        out: dict[str, float] = {}
        for j in self.joints:
            if j.damping is not None:
                out[f"{j.joint}.damping"] = float(j.damping)
            if j.friction is not None:
                out[f"{j.joint}.friction"] = float(j.friction)
        return out

    def unidentified(self) -> tuple[str, ...]:
        """The channels this checkup excited but could not identify.

        ``"<joint>.damping"`` / ``"<joint>.friction"`` for each channel whose fit
        came out non-positive and was held (``JointCheckup.held``), in the
        report's joint order. They are absent from :meth:`fitted`, so a robot
        built from this report alone carries the baseline's value there (zero on
        the frictionless ``zoo.load`` model); pass the unit's previous report as
        ``previous`` to :meth:`apply_to` to keep its value instead.

        Returns
        -------
        tuple[str, ...]
            Empty when every excited channel was identified.
        """
        return tuple(f"{j.joint}.{channel}" for j in self.joints for channel in j.held)

    def apply_to(
        self, robot: Robot, *, previous: "CheckupReport | None" = None
    ) -> Robot:
        """The calibrated robot this report describes, built on ``robot``.

        Binds each joint's fitted damping and friction onto ``robot``
        (:meth:`Robot.with_parameters`) and records each joint's fit as
        :func:`~jaxterity.calibrate.identify_closed_loop` does, in the report's
        joint order, so on the baseline the checkup ran against
        (``zoo.load(report.robot)``) the result's ``attestation_handle`` is the
        report's. Lower it with :meth:`Robot.to_mjcf` to step it in MuJoCo with
        the unit's friction on its joints. The input robot is unchanged.

        A recalibration rarely identifies everything: a channel it could not
        identify (:meth:`unidentified`) is not in :meth:`fitted`, and on the
        frictionless baseline it would silently become zero. With ``previous``
        (the unit's earlier report), each such channel the earlier report did
        identify keeps that report's value, and the robot records it as carried
        forward, not fitted: a provenance record
        ``("checkup.carried_forward:<joint>.<channel>", "1", <telemetry hash of
        the capture it was fitted on>)``, read back by
        :func:`~jaxterity.checkup.carried_forward`. A channel neither report
        identified keeps ``robot``'s own value.

        Args
        ----
        robot : Robot
            The model to bind onto, normally ``zoo.load(report.robot)``.
        previous : CheckupReport | None
            The unit's previous report, whose values fill this report's
            unidentified channels. ``None`` (default) builds this report alone.

        Returns
        -------
        Robot
            The unit's calibrated robot.

        Raises
        ------
        JaxterityError
            If a fitted joint is not a joint of ``robot``.
        """
        from ..calibrate.closed_loop import RECIPE_NAME, RECIPE_VERSION

        fitted = self.fitted()
        calibrated = robot
        for j in self.joints:
            mine: dict[str, object] = {
                k: v for k, v in fitted.items() if k.partition(".")[0] == j.joint
            }
            calibrated = calibrated.with_parameters(mine).with_provenance(
                (RECIPE_NAME, RECIPE_VERSION, j.telemetry_hash)
            )
        if previous is None:
            return calibrated
        earlier = {j.joint: j for j in previous.joints}
        for key in self.unidentified():
            joint, _, channel = key.partition(".")
            source = earlier.get(joint)
            value = None if source is None else getattr(source, channel)
            if source is None or value is None:
                continue
            calibrated = calibrated.with_parameters(
                {key: float(value)}
            ).with_provenance(
                (f"{CARRIED_FORWARD_RECIPE}:{key}", "1", source.telemetry_hash)
            )
        return calibrated

    def twin(
        self,
        *,
        previous: "CheckupReport | None" = None,
        T_amb: float = 298.15,
    ) -> "Twin":
        """The unit's twin, bound to its serial, in one call.

        The robot is :meth:`apply_to` on the baseline the checkup ran against
        (``zoo.load(report.robot)``), so ``twin.robot.attestation_handle`` is the
        report's handle (with ``previous`` it also keeps the earlier report's
        value for each channel this one could not identify). When the report fit
        a battery, the twin carries its ``V_oc`` and ``R_int`` and records the
        fit (``("battery.thevenin", "1.0", <its telemetry hash>)``) in its
        provenance, so the twin's handle changes with the battery fit too.

        What the checkup does not measure stays representative, not fitted: the
        per-servo thermal parameters are the ones the robot's actuators carry
        (each DOF's joint's :meth:`~jaxterity.robot.Robot.transmission_for`), and
        the battery's torque-to-current gain is the LeKiwi default of
        :func:`jaxterity.twin.lekiwi_twin`.

        Args
        ----
        previous : CheckupReport | None
            The unit's previous report (see :meth:`apply_to`).
        T_amb : float
            Ambient temperature, K.

        Returns
        -------
        Twin
            The unit's twin; ``twin.serial == report.serial``.

        Raises
        ------
        JaxterityError
            If a DOF's joint has no actuator thermal parameters on the robot; the
            message names every such joint.
        """
        from ..twin import _LEKIWI_K_I, Twin, _servo_thermal_arrays

        robot = self.apply_to(zoo.load(self.robot), previous=previous)
        C_th, R_th, k_pwr = _servo_thermal_arrays(
            robot, C_th=None, R_th=None, k_pwr=None, caller="CheckupReport.twin"
        )
        n = C_th.shape[0]
        battery: dict[str, Any] = {}
        provenance: tuple[tuple[str, str, str], ...] = ()
        if self.battery is not None:
            battery = {
                "V_oc": self.battery.V_oc,
                "R_int": self.battery.R_int,
                "k_i": (_LEKIWI_K_I,) * n,
            }
            provenance = (
                (_BATTERY_RECIPE, _BATTERY_RECIPE_VERSION, self.battery.telemetry_hash),
            )
        return Twin(
            robot,
            serial=self.serial,
            C_th=C_th,
            R_th=R_th,
            k_pwr=k_pwr,
            T_amb=T_amb,
            servo_names=tuple(f"servo_{i}" for i in range(n)),
            provenance=provenance,
            **battery,
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain-JSON form (inverse of :meth:`from_dict`)."""
        return {
            "schema": self.schema,
            "serial": self.serial,
            "robot": self.robot,
            "created_utc": self.created_utc,
            "engine_version": self.engine_version,
            "baseline": self.baseline,
            "joints": [j.to_dict() for j in self.joints],
            "battery": self.battery.to_dict() if self.battery else None,
            "gates": [dataclasses.asdict(g) for g in self.gates],
            "score": dict(self.score),
            "score_formula": self.score_formula,
            "attestation_handle": self.attestation_handle,
            "unit_handle": self.unit_handle,
            "protocol": self.protocol.to_dict() if self.protocol else None,
            "protocol_hash": self.protocol_hash,
            "passed": self.passed,
            "unidentified": list(self.unidentified()),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CheckupReport":
        """Rebuild a report from its :meth:`to_dict` form.

        Raises
        ------
        CalibrationError
            If the payload's schema field is not :data:`SCHEMA`.
        """
        if d.get("schema") not in (SCHEMA, SCHEMA_V2, SCHEMA_V1):
            raise CalibrationError(
                f"CheckupReport.from_dict: unrecognized schema {d.get('schema')!r}; "
                f"expected {SCHEMA!r} (or the legacy {SCHEMA_V2!r} / {SCHEMA_V1!r})."
            )
        joints = tuple(
            JointCheckup(
                joint=j["joint"],
                servo_id=int(j["servo_id"]),
                n_samples=int(j["n_samples"]),
                damping=j["damping"],
                friction=j["friction"],
                damping_ci95=tuple(j["damping_ci95"]) if j["damping_ci95"] else None,
                damping_total_ci95=(
                    tuple(j["damping_total_ci95"])
                    if j.get("damping_total_ci95")
                    else None
                ),
                damping_bias_fraction=j.get("damping_bias_fraction"),
                pose_feature=j.get("pose_feature"),
                pose_feature_name=j.get("pose_feature_name", ""),
                requirement=j.get("requirement"),
                validation=j.get("validation"),
                pose_rad=j.get("pose_rad"),
                clipped=(
                    {k: tuple(v) for k, v in j["clipped"].items()}
                    if j.get("clipped")
                    else None
                ),
                friction_ci95=tuple(j["friction_ci95"]) if j["friction_ci95"] else None,
                held=tuple(j["held"]),
                held_out=dict(j["held_out"]),
                K_t=float(j["K_t"]),
                load_offset=float(j["load_offset"]),
                response_ratio=j["response_ratio"],
                telemetry_hash=j["telemetry_hash"],
                gravity=str(j.get("gravity", "proxy")),
            )
            for j in d["joints"]
        )
        battery = BatteryCheckup(**d["battery"]) if d.get("battery") else None
        gates = tuple(Gate(**g) for g in d["gates"])
        return cls(
            schema=d["schema"],
            serial=d["serial"],
            robot=d["robot"],
            created_utc=d["created_utc"],
            engine_version=d["engine_version"],
            baseline=d["baseline"],
            joints=joints,
            battery=battery,
            gates=gates,
            score={k: int(v) for k, v in d["score"].items()},
            score_formula=d["score_formula"],
            attestation_handle=d["attestation_handle"],
            protocol=(
                CaptureProtocol.from_dict(d["protocol"]) if d.get("protocol") else None
            ),
        )

    def summary(self) -> str:
        """Terminal-friendly verdict table."""
        lines = [
            f"checkup {self.serial} ({self.robot}) — score "
            f"{self.score['total']}/100 — {'PASS' if self.passed else 'FAIL'}",
            f"  baseline: {self.baseline}",
        ]
        for j in self.joints:
            red = j.held_out.get("reduction", 0.0)
            b = "held" if j.damping is None else f"{j.damping:.4f}"
            tc = "held" if j.friction is None else f"{j.friction:.4f}"
            lines.append(
                f"  {j.joint:16s} b={b:>8s}  tau_c={tc:>8s}  "
                f"held-out {red:+.1%} vs frictionless"
            )
            for field, name in _QUOTED_INTERVALS:
                note = j.interval_note(field)
                if note:
                    lines.append(f"  {'':16s} {name} interval {note}")
        if self.battery:
            lines.append(
                f"  battery          V_oc={self.battery.V_oc:.3f} V  "
                f"R_int={self.battery.R_int * 1e3:.1f} mΩ  "
                f"margin {self.battery.margin_v:+.2f} V vs "
                f"{self.battery.bus_floor_v:.2f} V floor"
            )
        worst = [g for g in self.gates if g.level != "pass"]
        for g in worst:
            mark = "FAIL" if g.level == "fail" else "warn"
            lines.append(f"  [{mark}] {g.scope}: {g.detail}")
        lines.append(f"  attestation: {self.attestation_handle}")
        lines.append(f"  unit: {self.unit_handle}")
        return "\n".join(lines)


#: The intervals a card quotes, with the name its summary gives each.
_QUOTED_INTERVALS = (
    ("friction_ci95", "friction"),
    ("damping_ci95", "damping"),
    ("damping_total_ci95", "damping (total)"),
)


def _interval(res: Any, key: str) -> tuple[float, float] | None:
    """95% Wald interval for one fitted key, clipped to its physical bound.

    ``None`` when the key was not fit or no covariance was estimated.
    """
    iv = res.interval(0.95, bounded=True)
    if iv is None or key not in iv:
        return None
    lo, hi = iv[key]
    return (float(lo), float(hi))


def _clipped(res: Any, joint: str, total: dict) -> dict | None:
    """The card's intervals clipped at a physical bound, each before clipping.

    ``total`` carries the run's total-uncertainty fields; a total damping
    interval past the damping's bound is clipped here, in place.
    """
    raw = res.clipped(0.95)
    out = {
        f"{name}_ci95": (float(raw[key][0]), float(raw[key][1]))
        for name in ("damping", "friction")
        if (key := f"{joint}.{name}") in raw
    }
    interval = total.get("damping_total_ci95")
    low, high = (res.bounds or {}).get(f"{joint}.damping", (-np.inf, np.inf))
    if interval is not None and (interval[0] < low or interval[1] > high):
        out["damping_total_ci95"] = (float(interval[0]), float(interval[1]))
        total["damping_total_ci95"] = (
            max(float(interval[0]), float(low)),
            min(float(interval[1]), float(high)),
        )
    return out or None


def _commanded_peak_to_peak(cap_doc: dict) -> float | None:
    """The commanded peak-to-peak motion of a capture, in radians.

    Prefers the **recorded command** (``goal_ticks``), which is what the servo
    was actually told to do — no waveform bookkeeping, correct for every
    capture generation, and immune to the amplitude having been derated on
    device. Falls back to the waveform model when the channel is absent, and
    that fallback is version-aware: the same ``amp_ticks`` commands a 2.69×
    swing under the legacy ``√(2n)`` normalization and 1.77× under the
    true-peak one (see
    :func:`jaxterity.checkup.stability.multisine_peak_to_peak`). Assuming a 2×
    swing — as this did before — inflated every response ratio by ~34% on
    legacy captures and would have deflated it on new ones.
    """
    cal = cap_doc.get("calibration") or {}
    tpr = cal.get("ticks_per_rad")
    if not tpr:
        return None
    goal = cap_doc.get("goal_ticks")
    if goal:
        commanded = float(np.ptp(np.asarray(goal, dtype=float))) / float(tpr)
        if commanded > 0.0:
            return commanded
    exc = cap_doc.get("excitation") or {}
    amp = exc.get("amp_ticks")
    if not amp:
        return None
    kind = str(exc.get("kind") or MULTISINE_KIND_V1)
    duration = float(exc.get("duration_s") or 0.0)
    if duration <= 0.0:
        return None
    try:
        scale = multisine_peak_to_peak(duration, kind)
    except CalibrationError:
        return None  # an excitation this module does not model; no gate rather
        # than a wrong one
    expected = scale * float(amp) / float(tpr)
    return expected if expected > 0.0 else None


def _response_ratio(cap_doc: dict, q: np.ndarray) -> float | None:
    """Measured over commanded peak-to-peak motion; None when meta is missing."""
    commanded = _commanded_peak_to_peak(cap_doc)
    if commanded is None:
        return None
    return float(np.ptp(q) / commanded)


def _reduction_verdict(
    red: float, requirement: float | None, label: str, subject: str
) -> tuple[str, str]:
    """``(level, detail)`` for a torque-error reduction against the frictionless
    model: the user's requirement when given (pass or fail), else the built-in
    pass line with its warn band. ``label`` names the reduction ("held-out
    torque-error reduction"), ``subject`` what the fit predicts ("held-out
    torque")."""
    if requirement is not None:
        if red >= requirement:
            return "pass", (
                f"{label} {red:+.1%} meets the requirement ({requirement:.0%})."
            )
        return "fail", (
            f"{label} {red:+.1%} is below the requirement ({requirement:.0%})."
        )
    if red < 0.0:
        return "fail", (
            f"fit predicts {subject} WORSE than the frictionless model ({red:+.1%})."
        )
    if red < _HELD_OUT_PASS:
        return "warn", (
            f"{label} {red:+.1%} is below {_HELD_OUT_PASS:.0%} — the per-unit fit "
            "adds little on this joint."
        )
    return "pass", f"{label} {red:+.1%} vs frictionless baseline."


def _joint_gates(j: JointCheckup, reference_damping: float | None) -> list[Gate]:
    """The per-joint gates: fit / held-out / confidence / response / reference."""
    gates: list[Gate] = []
    if j.held:
        gates.append(
            Gate(
                gate="fit",
                scope=j.joint,
                level="warn",
                detail=f"channel(s) {', '.join(j.held)} came out non-positive and "
                "were held at the frictionless prior (not identifiable from this "
                "capture).",
                remedy="Re-capture with a larger amplitude or a gravity-loaded "
                "pose; see the identifiability report.",
            )
        )
    level, detail = _reduction_verdict(
        j.held_out.get("reduction", 0.0),
        j.requirement,
        "held-out torque-error reduction",
        "held-out torque",
    )
    gates.append(
        Gate(
            gate="held-out",
            scope=j.joint,
            level=level,
            detail=detail,
            remedy=""
            if level == "pass"
            else "Re-run the capture; check the joint "
            "moves freely and the calibration offsets are current.",
        )
    )
    if j.validation is not None:
        level, detail = _reduction_verdict(
            float(j.validation["reduction"]),
            j.requirement,
            "second-capture torque-error reduction",
            "the second capture's torque",
        )
        gates.append(
            Gate(
                gate="second-capture",
                scope=j.joint,
                level=level,
                detail=detail,
                remedy=""
                if level == "pass"
                else "The fit does not carry to other motion: re-capture with an "
                "excitation closer to how the joint is used, then check again.",
            )
        )
    # Judge the *total* interval when the run measured one. Gating on the Wald
    # interval alone passed channels whose real uncertainty was ~4x larger,
    # because least squares does not model capture-length dependence.
    field = "damping_total_ci95" if j.damping_total_ci95 else "damping_ci95"
    interval = (j.clipped or {}).get(field) or getattr(j, field)  # before clipping
    if j.damping is not None and interval is not None:
        half = (interval[1] - interval[0]) / 2.0
        rel = half / j.damping if j.damping > 0 else float("inf")
        if rel > _CONFIDENCE_REL_SE * 1.96 * 2:  # ~rel SE > threshold
            share = (
                ""
                if j.damping_bias_fraction is None
                else f", of which {j.damping_bias_fraction:.0%} is capture-length "
                "dependence rather than fit noise"
            )
            gates.append(
                Gate(
                    gate="confidence",
                    scope=j.joint,
                    level="warn",
                    detail=f"damping CI half-width is {rel:.0%} of the value{share}"
                    " — weakly identified; treat as indicative.",
                    remedy="Longer capture or richer excitation band."
                    if not j.damping_bias_fraction
                    else "Capture longer — a tighter least-squares interval alone "
                    "will not close a length-dependent one.",
                )
            )

    if j.response_ratio is not None:
        lo, hi = _RESPONSE_RATIO_BAND
        if not (lo <= j.response_ratio <= hi):
            gates.append(
                Gate(
                    gate="response",
                    scope=j.joint,
                    level="warn",
                    detail=f"measured motion is {j.response_ratio:.2f}× the "
                    f"commanded excitation (outside [{lo}, {hi}]) — possible "
                    "dead/stalled joint, slipping horn, or stale calibration.",
                    remedy="Check the servo horn and wiring; re-run `jaxterity setup`.",
                )
            )
    if j.damping is not None and reference_damping and reference_damping > 0:
        ratio = j.damping / reference_damping
        lo, hi = _REFERENCE_RATIO_BAND
        if not (lo <= ratio <= hi):
            gates.append(
                Gate(
                    gate="reference",
                    scope=j.joint,
                    level="warn",
                    detail=f"fitted damping is {ratio:.2f}× the committed "
                    "reference unit's fit (a single reference unit, not a fleet "
                    "distribution) — your unit may genuinely differ.",
                    remedy="Nothing to fix if the held-out gate passes; the fit "
                    "IS your unit.",
                )
            )
    return gates


def _composition_gate(joints: list[JointCheckup]) -> list[Gate]:
    """One unit-scoped warning when damping intervals are length-dominated.

    Deliberately *not* per joint. On the reference unit every one of the six
    channels came out 79-97 % capture-length dependence, so a per-joint gate said
    the same thing six times — and it was not six joint faults, it was one
    property of the capture protocol: 16 s at these tones does not pin damping
    well enough for the least-squares interval to be the whole story. A gate that
    fires on every channel of a healthy robot stops carrying information, so this
    one fires once and says how many channels it covers.
    """
    measured = [
        (j, j.damping_bias_fraction)
        for j in joints
        if j.damping_bias_fraction is not None
    ]
    dominated = [(j, share) for j, share in measured if share >= 0.5]
    if not measured or len(dominated) * 2 < len(measured):
        return [
            Gate(
                gate="uncertainty_composition",
                scope=j.joint,
                level="warn",
                detail=(
                    f"{share:.0%} of damping's reported interval "
                    "is capture-length dependence, not fit noise."
                ),
                remedy="Quote the total interval, and do not compare this "
                "channel against a fit from a different capture length.",
            )
            for j, share in dominated
        ]
    worst, worst_share = max(dominated, key=lambda pair: pair[1])
    return [
        Gate(
            gate="uncertainty_composition",
            scope="unit",
            level="warn",
            detail=(
                f"{len(dominated)} of {len(measured)} damping channels have "
                "intervals dominated by capture-length dependence rather than fit "
                f"noise (worst: {worst.joint} at "
                f"{worst_share:.0%}). This is a property of the "
                "capture protocol, not of the joints."
            ),
            remedy="Capture longer before comparing these parameters across "
            "runs; a tighter least-squares interval will not close it.",
        )
    ]


def _battery_gates(b: BatteryCheckup) -> list[Gate]:
    """Battery fit-quality and brownout-margin gates."""
    gates: list[Gate] = []
    if b.r_squared < _BATTERY_R2_MIN:
        gates.append(
            Gate(
                gate="battery-fit",
                scope="battery",
                level="warn",
                detail=f"Thévenin fit r²={b.r_squared:.2f} is below "
                f"{_BATTERY_R2_MIN} — sag estimate is noisy.",
                remedy="Re-run the aggregate load capture with more servos moving.",
            )
        )
    if b.margin_v < 0.0:
        level = "fail"
        detail = (
            f"predicted bus minimum {b.predicted_min_v:.2f} V is BELOW the "
            f"{b.bus_floor_v:.2f} V floor at the observed peak load "
            f"({b.margin_v:+.2f} V margin)."
        )
        remedy = "Charge or replace the pack; avoid sustained multi-joint load."
    elif b.margin_v < _BATTERY_MARGIN_PASS_V:
        level = "warn"
        detail = (
            f"brownout margin is only {b.margin_v:+.2f} V at observed peak load "
            f"(floor {b.bus_floor_v:.2f} V)."
        )
        remedy = "Charge before long sessions; watch aggregate load."
    else:
        level = "pass"
        detail = (
            f"predicted bus minimum {b.predicted_min_v:.2f} V clears the "
            f"{b.bus_floor_v:.2f} V floor by {b.margin_v:+.2f} V."
        )
        remedy = ""
    gates.append(
        Gate(
            gate="battery-margin",
            scope="battery",
            level=level,
            detail=detail,
            remedy=remedy,
        )
    )
    return gates


def _score(
    joints: tuple[JointCheckup, ...], battery: BatteryCheckup | None
) -> dict[str, int]:
    """Fidelity score v1 — documented, bounded components, equal-weight mean.

    - ``dynamics``: mean held-out reduction, clipped to [0, 0.5] and scaled so
      50% reduction = 100.
    - ``identification``: fraction of the 2·n_joints friction channels that
      were actually bound (not held).
    - ``actuation``: fraction of joints whose response ratio is inside the
      dead-joint band (joints without the metadata count as passing).
    - ``power`` (only when a battery trace was fit): brownout margin clipped
      to [0, 0.5 V] scaled so 0.5 V = 100.

    ``total`` is the rounded mean of the available components. This is a
    triage number for comparing runs of the *same* unit over time; it is not
    calibrated across robots.
    """
    n = len(joints)
    dyn = (
        float(
            np.mean(
                [np.clip(j.held_out.get("reduction", 0.0), 0.0, 0.5) for j in joints]
            )
        )
        / 0.5
    )
    bound = sum((j.damping is not None) + (j.friction is not None) for j in joints)
    ident = bound / (2.0 * n)
    ok_resp = sum(
        1
        for j in joints
        if j.response_ratio is None
        or _RESPONSE_RATIO_BAND[0] <= j.response_ratio <= _RESPONSE_RATIO_BAND[1]
    )
    act = ok_resp / n
    parts = {
        "dynamics": round(100 * dyn),
        "identification": round(100 * ident),
        "actuation": round(100 * act),
    }
    if battery is not None:
        parts["power"] = round(100 * float(np.clip(battery.margin_v / 0.5, 0.0, 1.0)))
    parts["total"] = round(float(np.mean(list(parts.values()))))
    return parts


#: Joints whose friction load is set by *inertia* rather than gravity torque —
#: the yaw axes, where gravity torque about a vertical axis is identically zero.
#: Everything else is scored against the gravity torque it holds. This is the
#: per-joint physics from :mod:`jaxterity.calibrate.pose_conditioned`, applied.
_YAW_JOINTS = ("shoulder_pan",)


def _pose_feature(robot, calibration, joint: str, pose_ticks):
    """``(value, name)`` of the pose variable this joint's friction depends on."""
    from ..calibrate.pose_conditioned import (
        axis_inertia_feature,
        gravity_torque_feature,
    )
    from ..calibrate.types import JointCalibration

    if calibration is None or not pose_ticks:
        return None, ""
    doc = (
        calibration
        if isinstance(calibration, dict)
        else json.loads(Path(calibration).read_text())
    )
    fields = JointCalibration.__dataclass_fields__
    rows = [
        JointCalibration(**{k: v for k, v in c.items() if k in fields})
        for c in doc.get("calibrations", [])
    ]
    if not rows:
        return None, ""
    try:
        if joint in _YAW_JOINTS:
            return float(axis_inertia_feature(robot, rows, joint)(pose_ticks)), (
                "axis_inertia_kg_m2"
            )
        return float(gravity_torque_feature(robot, rows, joint)(pose_ticks)), (
            "gravity_torque_Nm"
        )
    except Exception:
        # A model/name mismatch must not fail a checkup: the feature is context
        # for a later comparison, not a verdict on this run.
        return None, ""


def _uncertainty_fields(
    robot, capture, result, enabled: bool, gravity: str = "proxy"
) -> dict:
    """Total-uncertainty fields for one joint, or empty when not measured.

    Failure to measure the ladder is *not* fatal: a short capture that cannot be
    sub-windowed still deserves a report, it just does not get the extra term.
    The fields stay ``None`` so the omission is visible rather than being papered
    over with the Wald interval under a name that promises more.
    """
    if not enabled:
        return {}
    from .probe import fit_stability
    from .uncertainty import total_uncertainty as _total

    channel = f"{capture.joint}.damping"
    if channel not in result.fitted:
        return {}
    try:
        entries = fit_stability(robot, capture, gravity=gravity)
        entry = next(e for e in entries if e.channel == channel)
        combined = _total(entry)
    except (CalibrationError, StopIteration):
        return {}
    return {
        "damping_total_ci95": combined.ci95,
        "damping_bias_fraction": combined.bias_fraction,
    }


def _requirements(
    requirement: float | Mapping[str, float] | None, joints: list[str]
) -> dict[str, float]:
    """The pass line per joint, validated (empty when none was given)."""
    if requirement is None:
        return {}
    given = (
        {str(k): v for k, v in requirement.items()}
        if isinstance(requirement, Mapping)
        else {j: requirement for j in joints}
    )
    unknown = sorted(set(given) - set(joints))
    if unknown:
        raise CalibrationError(
            f"run_checkup: requirement names joints that were not captured: "
            f"{unknown}; captured: {joints}."
        )
    for joint, value in given.items():
        if not (np.isfinite(value) and 0.0 <= float(value) < 1.0):
            raise CalibrationError(
                f"run_checkup: requirement for {joint!r} is {value!r}; give the "
                "held-out torque-error reduction to reach as a fraction in [0, 1) "
                "(0.2 = 20 %)."
            )
    return {j: float(v) for j, v in given.items()}


def _second_capture(
    robot: Robot,
    fit: Any,
    doc: dict | None,
    calibration: str | None,
    gravity: str = "proxy",
) -> dict[str, Any] | None:
    """The fit scored on a separately captured trajectory, or None."""
    if doc is None:
        return None
    from ..calibrate import cross_trajectory_validation

    other = load_commanded_capture(doc, robot, calibration=calibration)
    score = cross_trajectory_validation(robot, fit, other, gravity=gravity)
    return {**score, "telemetry_hash": other.source_hash}


def run_checkup(
    capture_paths: list[str | Path],
    *,
    serial: str,
    robot_name: str = "so100",
    calibration: str | Path | None = None,
    battery_trace: str | Path | None = None,
    bus_floor_v: float = 11.0,
    now: str | None = None,
    total_uncertainty: bool = True,
    requirement: float | Mapping[str, float] | None = None,
    validation: Sequence[str | Path] = (),
    gravity: str = "proxy",
) -> CheckupReport:
    """Run the full per-unit checkup from on-device capture files.

    Args
    ----
    capture_paths : list[str | Path]
        Per-joint commanded-excitation capture JSONs
        (schema ``lekiwi-commanded-capture-v1``), one per excited joint.
    serial : str
        The unit's serial — keys the run store and the report.
    robot_name : str
        Zoo robot supplying the baseline model (default ``"so100"``).
    calibration : str | Path | None
        Full per-joint calibration JSON for pose conversion (recommended).
    battery_trace : str | Path | None
        Optional aggregate-load capture (schema ``lekiwi-load-capture-v1``)
        for the Thévenin sag fit and brownout-margin gate.
    bus_floor_v : float
        Operator-declared brownout floor, V (servo reset threshold).
    total_uncertainty : bool
        Measure each damping channel's capture-length dependence by re-fitting on
        sub-windows, and report the combined interval
        (:func:`jaxterity.checkup.total_uncertainty`). On by default because the
        Wald interval alone was measured to understate by ~4x, and an interval a
        trivial re-fit escapes is worse than none. Costs a handful of extra fits
        per joint; turn it off only to reproduce a v2 report.
    now : str | None
        ISO-8601 UTC timestamp override (for reproducible tests); defaults to
        the current time.
    requirement : float | Mapping[str, float] | None
        Your pass line: the held-out torque-error reduction against the
        frictionless model each joint must reach, as a fraction in ``[0, 1)``
        (``0.2`` = 20 %), one for all joints or per joint. A joint below it
        fails (no warn band). Joints without one, and every joint when
        ``None``, are judged by the built-in line (10 %, warn between 0 and
        10 %). It also judges the second capture.
    validation : Sequence[str | Path]
        Separately captured trajectories (``validation_<joint>`` captures,
        same schema), at most one per joint, each of a joint fitted here. Each
        is scored with the joint's fit
        (:func:`~jaxterity.calibrate.cross_trajectory_validation`), recorded
        on the joint (``JointCheckup.validation``) and judged by a
        ``"second-capture"`` gate beside the held-out one. They are not part of
        the pinned protocol.
    gravity : str
        ``"proxy"`` (default): each joint's duty proxy carries its gravity
        torque. ``"model"``: the robot's gravity torque at each logged pose is
        given to every fit, the sub-window refits and the second capture's
        score (:func:`~jaxterity.calibrate.identify_closed_loop`), for
        gravity-loaded joints whose servo shows its holding torque poorly. Each
        joint records it (``JointCheckup.gravity``); its ``K_t`` and
        ``load_offset`` replay only in that mode.

    Returns
    -------
    CheckupReport
        The report card. ``report.passed`` is False iff any gate failed.

    Raises
    ------
    CalibrationError
        If no captures are given, a capture cannot be loaded/fit, a requirement
        is not a fraction in ``[0, 1)`` or names a joint not captured, a
        validation capture's joint is not fitted here (or appears twice), or
        ``gravity`` is not ``"proxy"`` or ``"model"``.
    """
    from ..calibrate.closed_loop import _check_gravity

    _check_gravity(gravity, "run_checkup")
    if not capture_paths:
        raise CalibrationError("run_checkup: no capture files given.")
    docs = [json.loads(Path(path).read_text()) for path in capture_paths]
    fitted_joints = [str(doc.get("joint")) for doc in docs]
    requirements = _requirements(requirement, fitted_joints)
    second: dict[str, dict] = {}
    for path in validation:
        doc = json.loads(Path(path).read_text())
        joint = str(doc.get("joint"))
        if joint not in fitted_joints or joint in second:
            raise CalibrationError(
                f"run_checkup: validation capture {Path(path).name!r} is of "
                f"{joint!r}, which is "
                + ("given twice" if joint in second else "not among the fitted joints")
                + f" ({', '.join(fitted_joints)}). Give one validation capture per "
                "fitted joint."
            )
        second[joint] = doc
    # Pin the method before fitting anything: a run whose protocol cannot be
    # read is a run that must not be compared to others (see
    # jaxterity.checkup.protocol).
    protocol = capture_protocol(list(capture_paths), battery_trace=battery_trace)
    robot = zoo.load(robot_name)
    try:
        reference = zoo.calibrated(robot_name)
    except Exception:
        reference = None

    joints: list[JointCheckup] = []
    gates: list[Gate] = []
    calibrated_robot = robot
    cal_arg = None if calibration is None else str(calibration)
    for cap_doc in docs:
        cap = load_commanded_capture(cap_doc, robot, calibration=cal_arg)
        res = identify_closed_loop(robot, cap, gravity=gravity)
        r = res.residuals or {}
        held = tuple(
            name
            for name, key in (
                ("damping", f"{cap.joint}.damping"),
                ("friction", f"{cap.joint}.friction"),
            )
            if key not in res.fitted
        )
        total = _uncertainty_fields(robot, cap, res, total_uncertainty, gravity)
        clipped = _clipped(res, cap.joint, total)
        j = JointCheckup(
            joint=cap.joint,
            servo_id=cap.servo_id,
            n_samples=cap.n_samples,
            damping=(
                float(res.fitted[f"{cap.joint}.damping"])
                if f"{cap.joint}.damping" in res.fitted
                else None
            ),
            friction=(
                float(res.fitted[f"{cap.joint}.friction"])
                if f"{cap.joint}.friction" in res.fitted
                else None
            ),
            damping_ci95=_interval(res, f"{cap.joint}.damping"),
            friction_ci95=_interval(res, f"{cap.joint}.friction"),
            held=held,
            held_out={
                "rms_baseline": float(r.get("held_out_rms_baseline", 0.0)),
                "rms_fitted": float(r.get("held_out_rms_fitted", 0.0)),
                "reduction": float(r.get("held_out_reduction", 0.0)),
            },
            K_t=float(r.get("K_t", 0.0)),
            load_offset=float(r.get("load_offset", 0.0)),
            response_ratio=_response_ratio(cap_doc, cap.q),
            telemetry_hash=res.telemetry_hash,
            requirement=requirements.get(cap.joint),
            validation=_second_capture(
                robot, res, second.get(cap.joint), cal_arg, gravity
            ),
            gravity=gravity,
            pose_rad=(
                {name: float(v) for name, v in zip(cap.dof_names, cap.pose_rad)}
                if calibration is not None and cap_doc.get("pose_ticks")
                else None
            ),
            clipped=clipped,
            **total,
            **dict(
                zip(
                    ("pose_feature", "pose_feature_name"),
                    _pose_feature(
                        robot,
                        calibration,
                        cap.joint,
                        tuple(
                            (int(sid), int(ticks))
                            for sid, ticks in sorted(
                                (cap_doc.get("pose_ticks") or {}).items(),
                                key=lambda kv: int(kv[0]),
                            )
                        ),
                    ),
                    strict=True,
                )
            ),
        )
        joints.append(j)
        ref_damping = None
        if reference is not None:
            ref_joint = reference.joint_map.get(cap.joint)
            if ref_joint is not None:
                ref_damping = float(ref_joint.damping)
        gates.extend(_joint_gates(j, ref_damping))
        calibrated_robot = res.apply_to(calibrated_robot)
    gates.extend(_composition_gate(joints))

    battery: BatteryCheckup | None = None
    if battery_trace is not None:
        trace = load_bus_load_trace(str(battery_trace))
        bres = fit_battery_sag(trace)
        br = bres.residuals or {}
        v_oc = float(bres.fitted["V_oc"])
        r_int = float(bres.fitted["R_int"])
        peak = float(br.get("peak_current_a", 0.0))
        predicted_min = v_oc - r_int * peak
        battery = BatteryCheckup(
            V_oc=v_oc,
            R_int=r_int,
            r_squared=float(br.get("r_squared", 0.0)),
            sag_v=float(br.get("sag_v", 0.0)),
            peak_current_a=peak,
            bus_floor_v=float(bus_floor_v),
            predicted_min_v=predicted_min,
            margin_v=predicted_min - float(bus_floor_v),
            telemetry_hash=bres.telemetry_hash,
        )
        gates.extend(_battery_gates(battery))

    from .. import __version__

    return CheckupReport(
        schema=SCHEMA,
        serial=serial,
        robot=robot_name,
        created_utc=now or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        engine_version=__version__,
        baseline=f"{robot_name} canonical URDF (frictionless)",
        joints=tuple(joints),
        battery=battery,
        gates=tuple(gates),
        score=_score(tuple(joints), battery),
        score_formula=SCORE_FORMULA_VERSION,
        attestation_handle=calibrated_robot.attestation_handle,
        protocol=protocol,
    )


def carried_forward(robot: Robot) -> dict[str, str]:
    """The channels of ``robot`` that were carried forward, not fitted.

    Reads the records :meth:`CheckupReport.apply_to` writes when a recalibration
    could not identify a channel and kept the previous report's value.

    Args
    ----
    robot : Robot
        A robot built by :meth:`CheckupReport.apply_to` (any robot works; one
        with nothing carried forward gives an empty dict).

    Returns
    -------
    dict[str, str]
        ``"<joint>.<channel>"`` → the telemetry hash of the capture the carried
        value was fitted on. A channel carried twice reports the latest record.
    """
    prefix = f"{CARRIED_FORWARD_RECIPE}:"
    return {
        name.removeprefix(prefix): telemetry
        for name, _version, telemetry in robot.provenance
        if name.startswith(prefix)
    }


__all__ = [
    "CARRIED_FORWARD_RECIPE",
    "carried_forward",
    "SCHEMA",
    "Gate",
    "JointCheckup",
    "BatteryCheckup",
    "CheckupReport",
    "run_checkup",
]
