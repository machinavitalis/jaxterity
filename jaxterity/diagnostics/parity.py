# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Sim-to-real parity report.

``ParityReport`` is the structured diff between a simulated and a real (or
synthetic-truth) trajectory. It collects per-quantity RMS and peak divergence
plus a list of suggested parameter perturbations (sensitivity-based) — what a
maintainer needs to read at a glance to decide whether a calibrated model is
close enough to ship, and if not, which knob to nudge.

Comparing a field log with a model: pass the log's time base (``time``), the
model's own (``sim_time``, e.g. a solver's steps; the model is resampled onto
the log by linear interpolation) and an acceptance band per signal (``bands``).
The report then gives each signal's error against its band and the first time
the two part: the first log sample at which the error leaves the band and stays
out for ``dwell`` seconds (``first_exceedance``), on the log's own time base.

The suggested-perturbations field is populated only when callers supply a
parameter-sensitivity dict (otherwise it is empty): the report does not
compute sensitivities. Computing them end-to-end from a Robot requires the
forward-mode :func:`~jaxterity.sysid.parameter_jacobian` and lives on the
caller side. ``ParityReport`` is data-only and can be passed straight to a
Rerun adapter.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class ParityReport:
    """Per-quantity sim-to-real divergence summary.

    Fields
    ------
    quantities : tuple[str, ...]
        Names of the quantities compared (e.g. ``("q", "qd")``).
    rms : dict[str, float]
        RMS divergence per quantity, in the quantity's units.
    peak : dict[str, float]
        Max absolute divergence per quantity.
    n_samples : int
        Length of the compared trajectories.
    suggested_perturbations : dict[str, float]
        Per-parameter sensitivity-weighted nudge magnitudes (empty unless the
        caller supplied a sensitivity dict; see :func:`parity_report`).
    bands : dict[str, float]
        The acceptance band per signal, in the signal's units (empty unless the
        caller gave ``bands``).
    first_exceedance : dict[str, float | None]
        Per banded signal, the first time (on the log's time base, s) the error
        left the band and stayed out for ``dwell`` seconds; ``None`` when it
        never did.
    dwell : float
        How long, s, the error had to stay outside the band to count.

    Methods
    -------
    summary() -> str
        One-screen text summary suitable for printing.
    ok(rms_threshold) -> bool
        True iff every quantity's RMS is below ``rms_threshold``.
    within_band() -> dict[str, bool]
        Per banded signal, whether its RMS error is inside its band.
    """

    quantities: tuple[str, ...]
    rms: dict[str, float]
    peak: dict[str, float]
    n_samples: int
    suggested_perturbations: dict[str, float] = dataclasses.field(default_factory=dict)
    bands: dict[str, float] = dataclasses.field(default_factory=dict)
    first_exceedance: dict[str, float | None] = dataclasses.field(default_factory=dict)
    dwell: float = 0.0

    def ok(self, rms_threshold: float | dict[str, float]) -> bool:
        """True iff every quantity's RMS is at or below the threshold."""
        if isinstance(rms_threshold, dict):
            return all(self.rms[q] <= rms_threshold[q] for q in self.quantities)
        return all(v <= rms_threshold for v in self.rms.values())

    def within_band(self) -> dict[str, bool]:
        """Per banded signal, whether its RMS error is at or below its band."""
        return {q: self.rms[q] <= band for q, band in self.bands.items()}

    @property
    def parted_at(self) -> tuple[str, float] | None:
        """The earliest ``(signal, time)`` at which a signal left its band, or
        ``None`` when every banded signal stayed inside it."""
        times = [(t, q) for q, t in self.first_exceedance.items() if t is not None]
        if not times:
            return None
        t, q = min(times)
        return q, t

    def summary(self) -> str:
        """Multi-line text summary."""
        lines = [f"ParityReport over {self.n_samples} samples:"]
        for q in self.quantities:
            line = f"  {q:12s} RMS={self.rms[q]:.3g}  peak={self.peak[q]:.3g}"
            if q in self.bands:
                t = self.first_exceedance.get(q)
                where = "stays in band" if t is None else f"leaves band at {t:.3f} s"
                line += f"  band={self.bands[q]:.3g}  {where}"
            lines.append(line)
        if self.suggested_perturbations:
            lines.append("  suggested perturbations:")
            for p, mag in self.suggested_perturbations.items():
                lines.append(f"    {p:24s} ±{mag:.3g}")
        return "\n".join(lines)


def _first_exceedance(t: np.ndarray, outside: np.ndarray, dwell: float) -> float | None:
    """First ``t[i]`` from which every sample within ``dwell`` s is outside."""
    for i in np.flatnonzero(outside):
        if t[-1] < t[i] + dwell:
            return None
        window = (t >= t[i]) & (t <= t[i] + dwell)
        if outside[window].all():
            return float(t[i])
    return None


def parity_report(
    sim_trajectory: dict[str, np.ndarray],
    real_trajectory: dict[str, np.ndarray],
    *,
    sensitivities: dict[str, dict[str, np.ndarray]] | None = None,
    time: np.ndarray | None = None,
    sim_time: np.ndarray | None = None,
    bands: dict[str, float] | None = None,
    dwell: float = 0.0,
) -> ParityReport:
    """Compare a simulated trajectory to a real (or truth) trajectory.

    Both trajectories are dicts of ``{quantity_name: array}`` with matching
    keys and matching leading-axis lengths — or, with ``sim_time``, the
    simulated one on its own time base, resampled onto the log's ``time``.

    To compare a log with a model and name when they part, pass the log's time
    base and a band per signal: each banded signal's ``first_exceedance`` is the
    first log sample at which ``|sim - real|`` (the largest component, for a
    vector signal) exceeds its band and stays above it for ``dwell`` seconds.

    Args
    ----
    sim_trajectory : dict[str, ndarray]
        Simulator output. Each value's shape is ``(n, ...)`` — the first axis
        is time, the rest is the quantity's natural shape.
    real_trajectory : dict[str, ndarray]
        Real (or synthetic-truth) data, same keys and shapes as ``sim_trajectory``.
    sensitivities : dict[str, dict[str, ndarray]] or None
        Optional per-parameter sensitivity of each quantity (rows: parameter
        names, cols: quantity dimensions). If provided, the suggested
        perturbations are computed by projecting the residual onto each
        parameter's sensitivity direction (cheap pseudo-inverse step). The
        report does not compute sensitivities: without them it names no
        parameter.
    time : ndarray or None
        The log's time base, s, shape ``(n,)``: the axis divergence times are
        reported on. Required with ``bands`` or ``sim_time``.
    sim_time : ndarray or None
        The simulated trajectory's own time base, s, shape ``(m,)`` (e.g. a
        variable-step solver's output times). Each simulated signal is
        linearly interpolated onto ``time`` before comparing.
    bands : dict[str, float] or None
        Acceptance band per signal, in the signal's units; every key must be a
        compared quantity.
    dwell : float
        How long, s, the error must stay outside the band to count as the
        signals parting (so a one-sample spike in a quantised channel is not
        one). Default 0: the first sample outside.

    Returns
    -------
    ParityReport

    Raises
    ------
    ValueError
        If ``sim_trajectory`` and ``real_trajectory`` have mismatched keys or
        per-quantity shapes, if ``bands`` or ``sim_time`` is given without
        ``time``, or if a band names a signal that is not compared.

    Units
    -----
    Each quantity keeps its own units; ``time``, ``sim_time`` and ``dwell``
    are in seconds.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 1.0, 101)
    >>> rep = parity_report({"q": t}, {"q": np.zeros_like(t)}, time=t,
    ...                     bands={"q": 0.5})
    >>> rep.first_exceedance["q"]
    0.51
    """
    if set(sim_trajectory) != set(real_trajectory):
        raise ValueError(
            "parity_report: sim and real trajectories must share keys; "
            f"got sim={sorted(sim_trajectory)}, real={sorted(real_trajectory)}."
        )
    if (bands or sim_time is not None) and time is None:
        raise ValueError(
            "parity_report: bands and sim_time need the log's time base; pass "
            "time=<the log's sample times, s>."
        )
    unknown = sorted(set(bands or {}) - set(sim_trajectory))
    if unknown:
        raise ValueError(
            f"parity_report: a band names signals that are not compared: {unknown}; "
            f"compared: {sorted(sim_trajectory)}."
        )
    t_log = None if time is None else np.asarray(time, dtype=np.float64)
    if sim_time is not None:
        assert t_log is not None
        t_sim = np.asarray(sim_time, dtype=np.float64)
        resampled: dict[str, np.ndarray] = {}
        for q, values in sim_trajectory.items():
            v = np.asarray(values, dtype=np.float64)
            flat = v.reshape(v.shape[0], -1)
            columns = [
                np.interp(t_log, t_sim, flat[:, k]) for k in range(flat.shape[1])
            ]
            resampled[q] = np.stack(columns, axis=1).reshape((t_log.size, *v.shape[1:]))
        sim_trajectory = resampled
    quantities = tuple(sorted(sim_trajectory))
    rms: dict[str, float] = {}
    peak: dict[str, float] = {}
    first: dict[str, float | None] = {}
    n_samples = next(iter(sim_trajectory.values())).shape[0]
    for q in quantities:
        s = np.asarray(sim_trajectory[q], dtype=np.float64)
        r = np.asarray(real_trajectory[q], dtype=np.float64)
        if s.shape != r.shape:
            raise ValueError(
                f"parity_report: '{q}' shape mismatch: sim {s.shape} vs real {r.shape}."
            )
        diff = (s - r).reshape(s.shape[0], -1)
        rms[q] = float(np.sqrt(np.mean(diff * diff)))
        peak[q] = float(np.max(np.abs(diff)))
        if bands and q in bands:
            assert t_log is not None
            if t_log.shape != (s.shape[0],):
                raise ValueError(
                    f"parity_report: time has shape {t_log.shape}; '{q}' has "
                    f"{s.shape[0]} samples."
                )
            outside = np.max(np.abs(diff), axis=1) > float(bands[q])
            first[q] = _first_exceedance(t_log, outside, float(dwell))
    suggested: dict[str, float] = {}
    if sensitivities:
        # Per-parameter nudge magnitude: project the residual onto the
        # sensitivity direction (pseudo-inverse step on the flattened residual).
        for param, by_quantity in sensitivities.items():
            num = 0.0
            den = 0.0
            for q, J in by_quantity.items():
                if q not in sim_trajectory:
                    continue
                diff = (
                    np.asarray(real_trajectory[q]) - np.asarray(sim_trajectory[q])
                ).flatten()
                Jf = np.asarray(J).flatten()
                num += float(np.dot(Jf, diff))
                den += float(np.dot(Jf, Jf))
            if den > 0:
                suggested[param] = abs(num / den)
    return ParityReport(
        quantities=quantities,
        rms=rms,
        peak=peak,
        n_samples=n_samples,
        suggested_perturbations=suggested,
        bands={q: float(b) for q, b in (bands or {}).items()},
        first_exceedance=first,
        dwell=float(dwell),
    )


__all__ = ["ParityReport", "parity_report"]
