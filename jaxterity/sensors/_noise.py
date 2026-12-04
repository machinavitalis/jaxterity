# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Seeding and checks shared by the sampled, noisy sensors.

A sampled sensor draws its noise from a key and the sample index alone, so a
run repeats exactly and does not depend on how the solver stepped.
"""

from __future__ import annotations

import zlib

import jax
import numpy as np

from ..data.schema import ValidationReport
from ..errors import CalibrationError

#: How far a measured scatter may sit from the declared one, as a ratio.
_SCATTER_RATIO = 1.5
#: Fewest samples from which a standard deviation is compared: at 100 the
#: estimate's own relative standard error is about 7 %.
_MIN_SAMPLES = 100


def block_key(key, name: str):
    """The stream of one sensor: the run's key folded with the block's name.

    Two sensors given the same key then draw independent noise. The name is
    hashed with CRC-32, which is the same in every process.
    """
    base = jax.random.PRNGKey(0) if key is None else key
    return jax.random.fold_in(base, zlib.crc32(name.encode()) & 0x7FFFFFFF)


def key_data(key):
    """A key as the numbers a block parameter can hold, and how to read them.

    A raw ``uint32`` key is its own data. A typed key (``jax.random.key``) is
    split into its data and the name of its implementation.
    """
    if jax.numpy.issubdtype(key.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(key), jax.random.key_impl(key)
    return key, None


def key_from_data(data, impl):
    """The key :func:`key_data` split."""
    return data if impl is None else jax.random.wrap_key_data(data, impl=impl)


def check_sample_period(kind: str, dt: float) -> float:
    """Return ``dt`` as a float, refusing a period that is not positive."""
    if not dt > 0:
        raise CalibrationError(
            f"{kind} needs a positive sample period dt, got {dt}. Fix: pass "
            "dt = 1 / sample rate, in seconds."
        )
    return float(dt)


def check_scatter(
    report: ValidationReport,
    label: str,
    unit: str,
    measured: np.ndarray,
    declared: np.ndarray,
    n_samples: int,
    floor: float,
) -> None:
    """Warn when a measured standard deviation disagrees with the declared one."""
    if n_samples < _MIN_SAMPLES:
        report.warnings.append(
            f"{label}: {n_samples} samples are too few to check a standard "
            f"deviation (need {_MIN_SAMPLES})."
        )
        return
    too_wide = measured > np.maximum(_SCATTER_RATIO * declared, floor)
    too_narrow = measured < declared / _SCATTER_RATIO - floor
    if np.any(too_wide | too_narrow):
        report.warnings.append(
            f"{label}: measured scatter {measured.tolist()} {unit} differs from "
            f"the declared {declared.tolist()} {unit} by more than a factor of "
            f"{_SCATTER_RATIO}."
        )


def difference_scatter(samples: np.ndarray) -> np.ndarray:
    """White-noise standard deviation from first differences of a still trace.

    For ``y[k] = b[k] + σ·n[k]`` with a random-walk ``b``,
    ``var(y[k+1] − y[k]) = 2σ² + σ_b²·dt``, so a slow walk barely moves the
    estimate while it would dominate the plain standard deviation.
    """
    return np.std(np.diff(samples, axis=0), axis=0) / np.sqrt(2.0)
