# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A system's state at given sample times, from one integration across the window.

The identification observers (:mod:`jaxterity.calibrate.active`,
:mod:`jaxterity.objects.payload`, :mod:`jaxterity.objects.probe`,
:mod:`jaxterity.sysid`) read a robot's state at each of an excitation's sample
times. They used to call ``jaxonomy.simulate`` once per sample, each from
``t = 0``, inside one ``jax.jit``: the compiled program held one integration per
sample, so its size, its compile time and the memory compiling it took grew with
the sample count (on the SO-101 at the active fit's defaults, about 170 MB and
5 s more per sample: 24 samples compiled in 133 s and 4.5 GB).

:func:`states_at` integrates once across the window instead and reports at the
requested times, as an ODE solver's ``t_eval`` does: one ``jaxonomy.simulate``
in a ``jax.lax.scan`` over the samples, each segment continuing from the state
the last one reached and ending exactly on its sample time. The program holds
one integration whatever the number of samples.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp


def states_at(
    diagram: Any,
    context: Any,
    system_id: Any,
    sample_times: Sequence[float],
    options: Any,
) -> jax.Array:
    """``system_id``'s continuous state at each of ``sample_times``, concatenated.

    Parameters
    ----------
    diagram, context
        The diagram and its context at ``t = 0``.
    system_id
        The subsystem whose continuous state is read.
    sample_times : sequence of float
        Non-decreasing times, s, from 0.
    options : jaxonomy.SimulatorOptions
        The integration's options, the same for every segment.

    Returns
    -------
    jax.Array
        The states at the sample times, one after another (``n_samples * n_state``).

    Notes
    -----
    One sample is integrated as two, the second of zero length, and the second
    is dropped. XLA inlines a loop that runs once, and the integration it then
    optimizes outside any loop compiled three times slower and in two and a
    half times the memory: on the SO-100 at the active fit's options, the
    observer's Jacobian at one sample compiled in 26-29 s and 3.4-3.5 GB, at two
    in 8 s and 1.4 GB. The first segment is the same either way, and so are its
    states, bit for bit.
    """
    bounds, rows = segment_bounds(sample_times)
    states = states_between(diagram, context, system_id, jnp.asarray(bounds), options)
    if rows < states.shape[0]:
        states = states[:rows]
    return states.reshape(-1)


def segment_bounds(sample_times: Sequence[float]) -> tuple[tuple[float, ...], int]:
    """The integration's segment bounds for ``sample_times``, and how many of
    its segments are samples.

    The bounds start at 0 and end on each sample time. One sample is integrated
    as two, the second of zero length (see :func:`states_at`'s Notes), so its
    bounds are ``(0, t, t)`` and one of the two segments is a sample. Raises
    ``ValueError`` if the times are not non-decreasing from 0.
    """
    times = [float(t) for t in sample_times]
    if any(b < a for a, b in zip([0.0, *times], times)):
        raise ValueError(
            f"sample times must be non-decreasing from 0; got {tuple(times)}"
        )
    # A workaround for XLA, not a model choice: XLA inlines a scan that runs
    # once, and the integration it then optimizes outside any loop compiles
    # about 3.5 times slower in about 2.5 times the memory under jacfwd (see
    # states_at's Notes). So one sample is integrated as two, the second of
    # zero length, and dropped. test_sampled.py's
    # test_one_sample_keeps_the_loop_two_samples_have fails if the one-sample
    # path comes back.
    rows = len(times)
    if rows == 1:
        times = times * 2
    return (0.0, *times), rows


def states_between(
    diagram: Any, context: Any, system_id: Any, bounds: jax.Array, options: Any
) -> jax.Array:
    """``system_id``'s continuous state at the end of each segment ``bounds``
    marks, one row per segment.

    One ``jaxonomy.simulate`` in a ``jax.lax.scan``, each segment continuing
    from the state the last reached. ``bounds`` (from :func:`segment_bounds`)
    may be a traced argument: a program that takes it, and the initial state,
    as arguments serves every excitation with as many segments.
    """
    import jaxonomy

    def segment(ctx, i):
        end = jaxonomy.simulate(
            diagram, ctx, (bounds[i], bounds[i + 1]), options=options
        ).context
        return end, end[system_id].continuous_state

    _, states = jax.lax.scan(segment, context, jnp.arange(bounds.shape[0] - 1))
    return states


__all__ = ["segment_bounds", "states_at", "states_between"]
