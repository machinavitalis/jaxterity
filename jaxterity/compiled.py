# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Compiled programs kept for reuse: one observer and its Jacobian per robot and fit.

Identifying a robot's parameters (:func:`jaxterity.calibrate.active.active_identify`,
:func:`jaxterity.objects.payload.identify_payload`, the probe design, the
:mod:`jaxterity.sysid` recipes) builds a simulation observer, ``observe(values)
-> states at the sample times``, and its forward-mode Jacobian. Tracing and
compiling them is most of what a fit costs, and a fresh ``jax.jit`` is a fresh
compile, so a second identical fit used to pay it again.

This module keeps each compiled observer, and each Jacobian built from it, in a
bounded least-recently-used cache, as :func:`functools.lru_cache` is bounded.
The key is what decides the program: the robot's content (its lowered model and
its parameters, :func:`robot_key`; not its ``id()``), the parameters the
observer takes, the excitation (its initial state and its sample times) and the
solver's options. A later call with the same key gets the same compiled
program, so it computes the same numbers.

- :func:`cache_info` — hits, misses, the bound and the current size.
- :func:`cache_clear` — drop every kept program (and the counts).
- :func:`set_maxsize` — change the bound; ``0`` keeps nothing, as before.

The bound starts at :data:`DEFAULT_MAXSIZE`, or at ``JAXTERITY_COMPILED_CACHE_SIZE``
when that is set in the environment.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any, NamedTuple, TypeVar

import jax

T = TypeVar("T")

#: How many compiled programs are kept by default: a robot's fit uses two
#: (the observer and its Jacobian), so this holds a handful of robots' fits.
DEFAULT_MAXSIZE = 16


class CacheInfo(NamedTuple):
    """The cache's counts, as :func:`functools.lru_cache`'s ``cache_info`` has them."""

    hits: int
    misses: int
    maxsize: int
    currsize: int


def _initial_maxsize() -> int:
    raw = os.environ.get("JAXTERITY_COMPILED_CACHE_SIZE")
    if raw is None or not raw.strip():
        return DEFAULT_MAXSIZE
    value = int(raw)
    if value < 0:
        raise ValueError(
            "JAXTERITY_COMPILED_CACHE_SIZE is a count of programs, 0 or more"
        )
    return value


_lock = threading.Lock()
_entries: OrderedDict[Hashable, Any] = OrderedDict()
_maxsize = _initial_maxsize()
_hits = 0
_misses = 0


def cache_info() -> CacheInfo:
    """Hits, misses, the bound and how many programs are kept now."""
    with _lock:
        return CacheInfo(_hits, _misses, _maxsize, len(_entries))


def cache_clear() -> None:
    """Drop every kept program and reset the counts."""
    global _hits, _misses
    with _lock:
        _entries.clear()
        _hits = _misses = 0


def set_maxsize(maxsize: int) -> None:
    """Keep at most ``maxsize`` programs (``0`` keeps none), the oldest used dropped."""
    global _maxsize
    if maxsize < 0:
        raise ValueError("maxsize is a count of programs, 0 or more")
    with _lock:
        _maxsize = int(maxsize)
        while len(_entries) > _maxsize:
            _entries.popitem(last=False)


def get(key: Hashable, build: Callable[[], T]) -> T:
    """The program kept under ``key``; built by ``build()`` and kept when it is not.

    ``build`` runs outside the lock: two threads asking for the same new key may
    both build it, and the first one kept is the one both get after.
    """
    global _hits, _misses
    with _lock:
        if key in _entries:
            _hits += 1
            _entries.move_to_end(key)
            return _entries[key]  # type: ignore[no-any-return]
        _misses += 1
        size = _maxsize
    value = build()
    if size == 0:
        return value
    with _lock:
        if key in _entries:
            return _entries[key]  # type: ignore[no-any-return]
        _entries[key] = value
        while len(_entries) > _maxsize:
            _entries.popitem(last=False)
    return value


def jacobian(
    key: Hashable, fn: Callable[..., Any], *, argnums: int = 0
) -> Callable[..., Any]:
    """``jax.jit(jax.jacfwd(fn, argnums=argnums))``, kept beside the observer ``fn``
    that :func:`get` keeps under ``key``."""
    return get(
        (key, "jacfwd", argnums), lambda: jax.jit(jax.jacfwd(fn, argnums=argnums))
    )


def robot_key(robot: Any) -> str:
    """The robot's content as its compiled programs see it.

    A digest of its lowered model and its parameters: the attestation digest
    without the calibration state and provenance, which record where the values
    came from and do not change the program.
    """
    from .diagnostics import attestation

    return attestation.compute_handle(
        model_description=robot.to_mjcf(), parameters=robot.parameters(), extra={}
    )


def options_key(options: Any) -> str:
    """The solver's options as a key: their ``repr``, every field of the dataclass."""
    return repr(options)


__all__ = [
    "DEFAULT_MAXSIZE",
    "CacheInfo",
    "cache_clear",
    "cache_info",
    "get",
    "jacobian",
    "options_key",
    "robot_key",
    "set_maxsize",
]
