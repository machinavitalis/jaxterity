# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Is a verdict still current for a unit's twin, and if not, what moved?

A verdict — a preflight report, a capability sheet, anything checked on a twin —
records the twin's attestation handle. When the unit's twin changes (a
recalibration, a refit, a new serial binding) the handle changes, and a handle
comparison then says the verdict is stale. It cannot say *why*: the handle
covers every bit of every parameter and every provenance record, so a refit that
moves a damping by 1e-10 and one that moves it by 30 % look the same.

:func:`twin_staleness` answers the question a handle cannot. Given the verdict's
handle, the unit's current twin and the twins the unit has had (``history``), it
finds the twin the verdict was made on, and reports which identifiable
parameters changed, by how much, which moved beyond a tolerance, and what
changed that is not a number (the serial, the provenance records). A change
below the tolerance reads as "identity changed, nothing moved beyond it".
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable

import numpy as np

from .twin import Twin


@dataclasses.dataclass(frozen=True)
class TwinStaleness:
    """Whether a verdict's twin is the unit's current twin, and what changed.

    Fields
    ------
    handle : str
        The verdict's twin handle.
    current : bool
        The handle is the current twin's (under any handle algorithm version).
    resolved : bool
        The verdict's twin was found (it is the current twin, or one of the
        ``history`` given). When False nothing can be said about what changed.
    changed : dict[str, float]
        Every identifiable leaf whose value changed, keyed by
        :meth:`Twin.identifiable_params` path → largest absolute change.
    moved : dict[str, float]
        The subset of ``changed`` beyond the tolerance.
    identity : tuple[str, ...]
        What changed that is not a parameter value: ``"serial"``,
        ``"robot provenance"``, ``"twin provenance"``, ``"statics"`` (ambient,
        torque-to-current map, servo names), or a leaf present in only one twin.
    rtol, atol : float
        The tolerance ``moved`` was judged against: a leaf moved where
        ``|new - old| > atol + rtol * |old|`` for any element.
    """

    handle: str
    current: bool
    resolved: bool
    changed: dict[str, float]
    moved: dict[str, float]
    identity: tuple[str, ...]
    rtol: float
    atol: float

    @property
    def stale(self) -> bool:
        """True when the verdict was not made on the current twin."""
        return not self.current

    def summary(self) -> str:
        """One line: current, unknown, identity-only, or what moved and by how much."""
        if self.current:
            return "current: the verdict was made on this twin."
        if not self.resolved:
            return (
                "stale, cause unknown: the verdict's twin is not among the twins "
                "given; pass the twin it was made on in history= to see what moved."
            )
        what = ", ".join(self.identity) if self.identity else "parameter values"
        if not self.moved:
            return (
                f"stale: identity changed, nothing moved beyond the tolerance "
                f"(rtol={self.rtol:g}, atol={self.atol:g}); changed: {what}; "
                f"{len(self.changed)} values changed by at most "
                f"{max(self.changed.values(), default=0.0):.3g}."
            )
        moved = ", ".join(f"{k} by {v:.4g}" for k, v in sorted(self.moved.items()))
        return f"stale: moved beyond the tolerance: {moved}."


def _statics(twin: Twin) -> tuple[Any, ...]:
    return (twin.T_amb, twin.i_eps, twin.k_i, twin.servo_names, twin.has_battery)


def twin_staleness(
    verdict: str | Any,
    current: Twin,
    *,
    history: Iterable[Twin] = (),
    rtol: float = 1e-6,
    atol: float = 0.0,
) -> TwinStaleness:
    """Say whether a verdict is current for a unit's twin, and what moved if not.

    Args
    ----
    verdict : str or an object with ``twin_handle``
        The verdict's twin handle, or the verdict itself (a
        :class:`~jaxterity.selfcheck.PreflightReport` carries ``twin_handle``).
    current : Twin
        The unit's twin as it is now (e.g. ``report.twin()``).
    history : Iterable[Twin]
        Twins the unit has had, among them the one the verdict was made on.
        The verdict's twin is the first whose handle verifies.
    rtol, atol : float
        The tolerance a change must exceed to count as moved:
        ``|new - old| > atol + rtol * |old|`` in any element. Default a relative
        1e-6.

    Returns
    -------
    TwinStaleness
        ``current``, and when the verdict's twin was resolved, the changed and
        moved parameters and the identity changes.

    Units
    -----
    Changes are in each parameter's own units (N·m·s/rad, N·m, V, Ω, …).

    Examples
    --------
    >>> from jaxterity.twin import lekiwi_twin, twin_staleness
    >>> unit = lekiwi_twin("LK-0001")                        # doctest: +SKIP
    >>> twin_staleness(unit.attestation_handle, unit).current  # doctest: +SKIP
    True
    """
    handle = verdict if isinstance(verdict, str) else str(verdict.twin_handle)
    if current.verify_attestation_handle(handle) is not None:
        return TwinStaleness(handle, True, True, {}, {}, (), rtol, atol)
    earlier = next(
        (t for t in history if t.verify_attestation_handle(handle) is not None), None
    )
    if earlier is None:
        return TwinStaleness(handle, False, False, {}, {}, (), rtol, atol)

    old, new = earlier.identifiable_params(), current.identifiable_params()
    identity: list[str] = []
    if earlier.serial != current.serial:
        identity.append("serial")
    if earlier.robot.provenance != current.robot.provenance:
        identity.append("robot provenance")
    if earlier.provenance != current.provenance:
        identity.append("twin provenance")
    if _statics(earlier) != _statics(current):
        identity.append("statics")
    identity.extend(f"{k} only in one twin" for k in sorted(set(old) ^ set(new)))

    changed: dict[str, float] = {}
    moved: dict[str, float] = {}
    for key in sorted(set(old) & set(new)):
        a = np.asarray(old[key], dtype=np.float64)
        b = np.asarray(new[key], dtype=np.float64)
        if a.shape != b.shape:
            identity.append(f"{key} shape")
            continue
        delta = np.abs(b - a)
        if not np.any(delta > 0):
            continue
        changed[key] = float(delta.max())
        if np.any(delta > atol + rtol * np.abs(a)):
            moved[key] = float(delta.max())
    return TwinStaleness(
        handle, False, True, changed, moved, tuple(identity), rtol, atol
    )


__all__ = ["TwinStaleness", "twin_staleness"]
