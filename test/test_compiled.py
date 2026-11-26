# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The compiled-program cache: bounded, cleared on request, keyed on content.

An identification fit's observer and its forward-mode Jacobian are kept in
:mod:`jaxterity.compiled` under what decides their program. These tests use
the cartpole and two sample times, so each compile is small.
"""

from __future__ import annotations

import hashlib

import jax.numpy as jnp
import numpy as np
import pytest

from jaxterity import compiled, zoo
from jaxterity.calibrate.active import (
    _DEFAULT_OPTIONS,
    _make_observer,
    _observer_jacobian,
    design_coast_excitation,
)

pytest.importorskip("mujoco")

_TARGETS = ("cart_to_pole.damping",)


@pytest.fixture(autouse=True)
def fresh_cache():
    """Each test starts from an empty cache at the default bound, and leaves one."""
    compiled.set_maxsize(compiled.DEFAULT_MAXSIZE)
    compiled.cache_clear()
    yield
    compiled.set_maxsize(compiled.DEFAULT_MAXSIZE)
    compiled.cache_clear()


@pytest.fixture(scope="module")
def cartpole():
    return zoo.load("cartpole")


@pytest.fixture(scope="module")
def coast(cartpole):
    return design_coast_excitation(cartpole, speed=0.5, sample_times=(0.4, 0.8))


def _digest(robot, excitation) -> str:
    """SHA-256 of the observer's outputs and its Jacobian at one point."""
    values = jnp.asarray([0.05])
    observe, _nq, _nv = _make_observer(robot, _TARGETS, excitation, _DEFAULT_OPTIONS)
    states = np.asarray(observe(values))
    jac = np.asarray(
        _observer_jacobian(robot, _TARGETS, excitation, _DEFAULT_OPTIONS)(values)
    )
    return hashlib.sha256(states.tobytes() + jac.tobytes()).hexdigest()


def test_the_same_numbers_cold_warm_and_off(cartpole, coast):
    """The cache changes no number: one SHA-256 with it cold, warm and off."""
    cold = _digest(cartpole, coast)
    assert compiled.cache_info().misses == 2 and compiled.cache_info().currsize == 2
    warm = _digest(cartpole, coast)
    assert compiled.cache_info().hits >= 2
    compiled.set_maxsize(0)
    compiled.cache_clear()
    off = _digest(cartpole, coast)
    assert compiled.cache_info().currsize == 0
    assert cold == warm == off


def test_it_is_keyed_on_the_robots_content_not_its_identity(cartpole, coast):
    """A second load of the same robot reuses the program; a changed value does not."""
    first = _make_observer(cartpole, _TARGETS, coast, _DEFAULT_OPTIONS)
    again = _make_observer(zoo.load("cartpole"), _TARGETS, coast, _DEFAULT_OPTIONS)
    assert again[0] is first[0]
    heavier = cartpole.with_parameters(
        {"pole.mass": 2.0 * float(cartpole.parameters()["pole.mass"])}
    )
    assert compiled.robot_key(heavier) != compiled.robot_key(cartpole)
    other = _make_observer(heavier, _TARGETS, coast, _DEFAULT_OPTIONS)
    assert other[0] is not first[0]
    # Another excitation or other options are other programs too.
    shorter = design_coast_excitation(cartpole, speed=0.5, sample_times=(0.4,))
    assert (
        _make_observer(cartpole, _TARGETS, shorter, _DEFAULT_OPTIONS)[0] is not first[0]
    )


def test_it_is_bounded_and_cleared_on_request():
    """At most ``maxsize`` programs, the oldest used dropped first; cleared on ask."""
    compiled.set_maxsize(2)
    for key in ("a", "b", "c"):
        compiled.get(key, lambda key=key: key.upper())
    assert compiled.cache_info() == compiled.CacheInfo(
        hits=0, misses=3, maxsize=2, currsize=2
    )
    assert compiled.get("b", lambda: "rebuilt") == "B"  # kept
    assert compiled.get("a", lambda: "rebuilt") == "rebuilt"  # dropped first
    compiled.cache_clear()
    assert compiled.cache_info() == compiled.CacheInfo(
        hits=0, misses=0, maxsize=2, currsize=0
    )
    with pytest.raises(ValueError, match="0 or more"):
        compiled.set_maxsize(-1)
