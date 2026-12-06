# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Checks on values that may or may not be traced."""

from __future__ import annotations

import jax
import numpy as np

from ..errors import JaxterityError


def concrete(value):
    """``value`` as a float array, or None if it is absent or traced.

    A value inside ``jit``, ``vmap`` or ``grad`` cannot be inspected, so the
    checks on it are skipped.
    """
    if value is None or isinstance(value, jax.core.Tracer):
        return None
    return np.asarray(value, dtype=float)


def require(label: str, value, holds, rule: str) -> None:
    """Raise unless ``holds`` is true of every element of a concrete ``value``."""
    known = concrete(value)
    if known is not None and not np.all(holds(known)):
        raise JaxterityError(f"{label} must be {rule}, got {value}.")


__all__ = ["concrete", "require"]
