# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Serial-keyed on-disk store of checkup runs, and drift across them.

Each saved :class:`~jaxterity.checkup.CheckupReport` becomes
``<root>/<serial>/run-NNNN.json``; the index is monotonically increasing so
the run order is the file order. :meth:`CheckupStore.drift` turns the stored
runs into per-parameter series (damping/friction per joint, score, battery
R_int) — the raw material for the report's drift sparklines and for "what
changed since the dataset was recorded" questions.

A series is only a *drift* series if every run commanded the same motion, so
each run also carries its pinned capture protocol
(:mod:`jaxterity.checkup.protocol`) and :meth:`CheckupStore.drift_warnings`
names every boundary where the method changed. Read those before reading a
trend: the first LeKiwi unit's runs differ by 5–8× on two joints for no reason
other than a different pose.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Mapping

from .report import CheckupReport, JointCheckup

_RUN_RE = re.compile(r"run-(\d{4})\.json$")


@dataclasses.dataclass(frozen=True)
class DriftAlert:
    """One parameter series crossing its threshold, with what explains it.

    Built by :meth:`CheckupStore.alerts`. The crossing is relative to the
    unit's first checkup: ``change = value / first - 1``, and the alert is at
    the first run whose ``|change|`` exceeds ``threshold``.

    Fields
    ------
    series : str
        The drift series (``"<joint>.damping"``, ``"<joint>.friction"``,
        ``"battery.R_int"``).
    run : int
        The first run past the threshold, numbered from 1 as the store's files
        are (``run-0001.json`` is run 1).
    first, value : float
        The series at run 1 and at ``run``.
    change : float
        ``value / first - 1``.
    threshold : float
        The relative threshold it crossed.
    warnings : tuple[str, ...]
        What differs in method between run 1 and ``run`` (each capture-protocol
        difference, a missing pin, or a joint whose fits took its gravity
        torque differently, ``JointCheckup.gravity``): empty when the two ran
        the same protocol and fit, the only case in which the change is drift
        alone.
    pose_changed : bool
        The joint's held pose (or excitation center) differs between the two.
    pose : dict[str, float] | None
        For a damping series, :meth:`CheckupStore.pose_attribution`'s
        ``{"damping_ratio", "feature_ratio", "normalized_ratio"}`` for the pair,
        or ``None`` when neither run's pose feature is known.
    """

    series: str
    run: int
    first: float
    value: float
    change: float
    threshold: float
    warnings: tuple[str, ...]
    pose_changed: bool
    pose: dict[str, float] | None

    @property
    def explained_by_pose(self) -> bool | None:
        """Whether the pose accounts for the change: the damping normalised by
        the pose feature moved by no more than the threshold. ``None`` when the
        pose feature is unknown."""
        if self.pose is None:
            return None
        return abs(self.pose["normalized_ratio"] - 1.0) <= self.threshold

    def summary(self) -> str:
        """One line: the crossing, and whether the method or the pose explain it."""
        line = (
            f"{self.series}: {self.change:+.0%} at run {self.run} vs run 1 "
            f"(threshold {self.threshold:.0%})"
        )
        refit = [w for w in self.warnings if _GRAVITY_CHANGED in w]
        if self.pose_changed:
            line += "; the pose changed between them"
        elif len(refit) < len(self.warnings):
            line += "; the capture protocol changed between them"
        if refit:
            line += "; the fits took the gravity torque differently"
        if self.pose is not None:
            ratio = self.pose["normalized_ratio"]
            verdict = (
                "the change follows the pose, not wear"
                if self.explained_by_pose
                else "more than the pose explains"
            )
            line += f"; damping per pose feature moved {ratio:.2f}x: {verdict}"
        return line + "."


#: The words a method warning uses when two runs' fits took a joint's gravity
#: torque differently (one from the duty proxy, one from the model).
_GRAVITY_CHANGED = "fit took its gravity torque from"


def _gravity_differences(first: CheckupReport, later: CheckupReport) -> tuple[str, ...]:
    """Each joint whose two fits took its gravity torque differently, in words."""
    before = {j.joint: j.gravity for j in first.joints}
    return tuple(
        f"{j.joint}: the {_GRAVITY_CHANGED} the {before[j.joint]}, then from the "
        f"{j.gravity}"
        for j in later.joints
        if j.joint in before and before[j.joint] != j.gravity
    )


def _matches(key: str, series: str) -> bool:
    """A threshold key names a series exactly, or its channel for every joint."""
    return key == series or key == series.rpartition(".")[2]


class CheckupStore:
    """Filesystem store of checkup runs, keyed by unit serial.

    Args
    ----
    root : str | Path
        Directory that holds one subdirectory per serial. Created lazily.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _unit_dir(self, serial: str) -> Path:
        if not serial or "/" in serial or serial.startswith("."):
            raise ValueError(f"CheckupStore: invalid serial {serial!r}.")
        return self.root / serial

    def save(self, report: CheckupReport) -> Path:
        """Persist a report as the next run for its serial; returns the path."""
        d = self._unit_dir(report.serial)
        d.mkdir(parents=True, exist_ok=True)
        n = 1 + max(
            (int(m.group(1)) for p in d.iterdir() if (m := _RUN_RE.search(p.name))),
            default=0,
        )
        path = d / f"run-{n:04d}.json"
        path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")
        return path

    def runs(self, serial: str) -> list[CheckupReport]:
        """All stored runs for a serial, oldest first (empty when none)."""
        d = self._unit_dir(serial)
        if not d.is_dir():
            return []
        paths = sorted(p for p in d.iterdir() if _RUN_RE.search(p.name))
        return [CheckupReport.from_dict(json.loads(p.read_text())) for p in paths]

    def drift(self, serial: str) -> dict[str, list[float | None]]:
        """Per-parameter series across the stored runs (oldest first).

        Returns
        -------
        dict[str, list[float | None]]
            Keys ``"<joint>.damping"`` / ``"<joint>.friction"`` (``None`` at
            runs where the channel was held), ``"score.total"``, and — when
            any run fit a battery — ``"battery.R_int"``.
        """
        runs = self.runs(serial)
        series: dict[str, list[float | None]] = {}
        joints = sorted({j.joint for r in runs for j in r.joints})
        for joint in joints:
            for field in ("damping", "friction"):
                key = f"{joint}.{field}"
                series[key] = [
                    next(
                        (getattr(j, field) for j in r.joints if j.joint == joint),
                        None,
                    )
                    for r in runs
                ]
        series["score.total"] = [float(r.score["total"]) for r in runs]
        if any(r.battery is not None for r in runs):
            series["battery.R_int"] = [
                r.battery.R_int if r.battery else None for r in runs
            ]
        return series

    def protocol_hashes(self, serial: str) -> list[str | None]:
        """Each stored run's pinned protocol hash, oldest first.

        ``None`` for runs recorded before protocol pinning existed — those
        cannot be shown to share a method with anything, which is a fact about
        them, not a gap to paper over.
        """
        return [r.protocol_hash for r in self.runs(serial)]

    def _feature(
        self,
        run: CheckupReport,
        joint: JointCheckup,
        calibration: str | Path | dict | None,
        robots: dict[str, Any],
    ) -> float | None:
        """The pose feature of one joint's capture: recorded, or recomputed
        from the run's pinned held pose when a calibration is given."""
        if joint.pose_feature is not None:
            return float(joint.pose_feature)
        if calibration is None or run.protocol is None:
            return None
        pinned = next((p for p in run.protocol.joints if p.joint == joint.joint), None)
        if pinned is None:
            return None
        from .. import zoo
        from .report import _pose_feature

        if run.robot not in robots:
            robots[run.robot] = zoo.load(run.robot)
        value, _name = _pose_feature(
            robots[run.robot], calibration, joint.joint, pinned.pose_ticks
        )
        return value

    def _attribution(
        self,
        start: CheckupReport,
        end: CheckupReport,
        calibration: str | Path | dict | None,
        robots: dict[str, Any],
    ) -> dict[str, dict[str, float]]:
        first = {j.joint: j for j in start.joints}
        out: dict[str, dict[str, float]] = {}
        for later in end.joints:
            early = first.get(later.joint)
            if early is None or early.damping is None or later.damping is None:
                continue
            f0 = self._feature(start, early, calibration, robots)
            f1 = self._feature(end, later, calibration, robots)
            if f0 is None or f1 is None:
                continue
            d0, d1 = float(early.damping), float(later.damping)
            if d0 == 0 or f0 == 0 or f1 == 0:
                continue
            feature_ratio = f1 / f0
            out[later.joint] = {
                "damping_ratio": d1 / d0,
                "feature_ratio": feature_ratio,
                "normalized_ratio": (d1 / d0) / feature_ratio,
            }
        return out

    def alerts(
        self,
        serial: str,
        threshold: float | Mapping[str, float],
        *,
        calibration: str | Path | dict | None = None,
    ) -> tuple[DriftAlert, ...]:
        """Alerts on this unit's drift series: the first checkup past a threshold.

        For each parameter series of :meth:`drift` (every joint's damping and
        friction, and the battery's ``R_int``; not the score), the alert is at the
        first run whose value differs from the first run's by more than the
        threshold, relatively: ``|value / first - 1| > threshold``. Each alert
        carries what applies to that pair of checkups: the capture-protocol
        differences between them, whether the joint's held pose changed, and —
        for a damping series whose pose feature is known — the pose attribution,
        so an alert can say the change follows the pose rather than wear.

        Args
        ----
        serial : str
            The unit.
        threshold : float | Mapping[str, float]
            Relative threshold: one for every parameter series, or per series by
            name (``"elbow_flex.damping"``) or by channel for every joint
            (``"damping"``, ``"friction"``, ``"R_int"``). Series not named get
            none.
        calibration : str | Path | dict | None
            The unit's per-joint calibration. Cards recorded without a pose
            feature (schema v2 and older) get one recomputed from their pinned
            held pose with it.

        Returns
        -------
        tuple[DriftAlert, ...]
            One per series that crossed, in series order; empty when none did.

        Examples
        --------
        >>> store = CheckupStore("/tmp/checkup")                 # doctest: +SKIP
        >>> for alert in store.alerts("LK-0001", 0.30):          # doctest: +SKIP
        ...     print(alert.summary())
        shoulder_pan.damping: +229% at run 2 vs run 1 (threshold 30%); the pose
        changed between them.
        """
        runs = self.runs(serial)
        if len(runs) < 2:
            return ()
        robots: dict[str, Any] = {}
        alerts: list[DriftAlert] = []
        for series, values in self.drift(serial).items():
            if series == "score.total":
                continue
            if isinstance(threshold, Mapping):
                limit = next(
                    (float(v) for k, v in threshold.items() if _matches(k, series)),
                    None,
                )
            else:
                limit = float(threshold)
            first = values[0]
            if limit is None or first is None or first == 0:
                continue
            k = next(
                (
                    i
                    for i, v in enumerate(values)
                    if v is not None and abs(v / first - 1.0) > limit
                ),
                None,
            )
            if k is None:
                continue
            value = float(values[k])  # type: ignore[arg-type]
            joint, _, channel = series.rpartition(".")
            warnings = self._pair_warnings(runs[0], runs[k], k + 1)
            pose_changed = any(
                w.split(": ", 1)[-1].startswith(
                    (f"{joint}: held pose differs", f"{joint}: center moved")
                )
                for w in warnings
            )
            pose = (
                self._attribution(runs[0], runs[k], calibration, robots).get(joint)
                if channel == "damping"
                else None
            )
            alerts.append(
                DriftAlert(
                    series=series,
                    run=k + 1,
                    first=float(first),
                    value=value,
                    change=value / float(first) - 1.0,
                    threshold=limit,
                    warnings=warnings,
                    pose_changed=pose_changed,
                    pose=pose,
                )
            )
        return tuple(alerts)

    @staticmethod
    def _pair_warnings(
        first: CheckupReport, later: CheckupReport, run: int
    ) -> tuple[str, ...]:
        """The method differences between run 1 and run ``run``, one per line."""
        refit = tuple(
            f"run 1 → run {run}: {d}" for d in _gravity_differences(first, later)
        )
        if first.protocol is None or later.protocol is None:
            unpinned = [i for i, r in ((1, first), (run, later)) if r.protocol is None]
            return (
                f"run(s) {', '.join(map(str, unpinned))} carry no capture protocol; "
                f"run 1 and run {run} cannot be shown to share a method.",
                *refit,
            )
        if later.protocol.matches(first.protocol):
            return refit
        differences = later.protocol.differences(first.protocol) or ("hash differs",)
        return (*(f"run 1 → run {run}: {d}" for d in differences), *refit)

    def pose_attribution(
        self, serial: str, *, calibration: str | Path | dict | None = None
    ) -> dict[str, dict[str, float]]:
        """How much of each joint's apparent drift is geometry, not wear.

        The quantitative half of the canonical-pose contract. ``drift_warnings``
        says *that* the pose moved; this says what it cost. For each joint with a
        recorded pose feature in both the first and last run, it reports the raw
        damping ratio, the pose-feature ratio, and the ratio of the two —
        ``damping/feature``, the quantity that stayed put on LK-0001.

        The measurement behind it: two sessions under *identical* excitation
        recipes moved shoulder_pan's damping 3.29x while its axis inertia moved
        3.42x, so ``damping/inertia`` agreed to 4 %. A raw drift series would have
        called that a joint falling apart. ``normalized_ratio`` near 1.0 means the
        change was geometry; far from 1.0 is what actually deserves attention.

        Args
        ----
        serial : str
            The unit.
        calibration : str | Path | dict | None
            The unit's per-joint calibration. A run recorded without a pose
            feature (schema v2 and older) gets one recomputed from its pinned
            held pose with it; without it such a run is not attributed.

        Returns
        -------
        dict[str, dict[str, float]]
            Joint → ``{"damping_ratio", "feature_ratio", "normalized_ratio"}``.
            Joints without a feature in both runs, or with a zero denominator,
            are omitted rather than reported as infinite: an unattributable
            change is not a change of zero.
        """
        runs = self.runs(serial)
        if len(runs) < 2:
            return {}
        return self._attribution(runs[0], runs[-1], calibration, {})

    def drift_warnings(self, serial: str) -> tuple[str, ...]:
        """What makes this unit's drift series untrustworthy, in words.

        A drift series only measures drift if every run commanded the same
        motion. This walks the stored runs and reports each boundary where the
        pinned capture protocol changed — with the specific differences, so a
        reader can tell a re-planned amplitude from a moved pose — plus any runs
        that carry no pin at all.

        The first LeKiwi unit is the cautionary case this exists for: run-0001's
        damping estimates were 0.12× and 0.17× of a later session's on two
        joints, entirely because the sessions excited different poses. Without
        these warnings that reads as a robot falling apart.

        Args
        ----
        serial : str
            The unit.

        Returns
        -------
        tuple[str, ...]
            Empty when every run shares one protocol (the only case in which
            the series is a clean drift measurement).

        Examples
        --------
        >>> store = CheckupStore("/tmp/checkup")           # doctest: +SKIP
        >>> for line in store.drift_warnings("LK-0001"):   # doctest: +SKIP
        ...     print(line)
        runs 1-2 → run 3: capture protocol changed (shoulder_lift: amplitude
        200 → 150 ticks); the series across that boundary mixes drift with
        method change.
        """
        runs = self.runs(serial)
        if len(runs) < 2:
            return ()
        warnings: list[str] = []
        unpinned = [i + 1 for i, r in enumerate(runs) if r.protocol is None]
        if unpinned:
            warnings.append(
                f"run(s) {', '.join(str(i) for i in unpinned)} carry no capture "
                "protocol (recorded before pinning); they cannot be shown to "
                "share a method with the rest of the series."
            )
        start = 1
        for i in range(1, len(runs)):
            previous, current = runs[i - 1], runs[i]
            if previous.protocol is None or current.protocol is None:
                start = i + 1
                continue
            if current.protocol.matches(previous.protocol):
                continue
            differences = current.protocol.differences(previous.protocol)
            detail = "; ".join(differences) if differences else "hash differs"
            span = f"run {start}" if start == i else f"runs {start}-{i}"
            warnings.append(
                f"{span} → run {i + 1}: capture protocol changed ({detail}); the "
                "series across that boundary mixes drift with method change."
            )
            start = i + 1
        for i in range(1, len(runs)):
            refit = _gravity_differences(runs[i - 1], runs[i])
            if refit:
                warnings.append(
                    f"run {i} → run {i + 1}: {'; '.join(refit)}; the series across "
                    "that boundary mixes drift with method change."
                )
        return tuple(warnings)


__all__ = ["CheckupStore", "DriftAlert"]
