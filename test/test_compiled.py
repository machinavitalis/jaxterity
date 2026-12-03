# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The compiled-program cache: bounded, cleared on request, keyed on content.

An identification fit's observer and its forward-mode Jacobian are kept in
:mod:`jaxterity.compiled` under what decides their program. These tests use
the cartpole and two sample times, so each compile is small.
"""

from __future__ import annotations

import collections
import hashlib

import jax.monitoring as monitoring
import jax.numpy as jnp
import numpy as np
import pytest

from jaxterity import compiled, zoo
from jaxterity.calibrate.active import (
    _DEFAULT_OPTIONS,
    Excitation,
    _make_observer,
    _observer_jacobian,
    design_coast_excitation,
)

pytest.importorskip("mujoco")

_TARGETS = ("cart_to_pole.damping",)

_COMPILE = "/jax/core/compile/backend_compile_duration"
#: The programs XLA compiles while counting, by name.
_compiled: collections.Counter = collections.Counter()
_counting = [False]


def _count(name: str, _secs: float, **kwargs: object) -> None:
    if _counting[0] and name == _COMPILE:
        _compiled[str(kwargs.get("fun_name"))] += 1


monitoring.register_event_duration_secs_listener(_count)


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
    assert again[0].program is first[0].program
    heavier = cartpole.with_parameters(
        {"pole.mass": 2.0 * float(cartpole.parameters()["pole.mass"])}
    )
    assert compiled.robot_key(heavier) != compiled.robot_key(cartpole)
    other = _make_observer(heavier, _TARGETS, coast, _DEFAULT_OPTIONS)
    assert other[0].program is not first[0].program
    # More sample times are another program too.
    longer = design_coast_excitation(cartpole, speed=0.5, sample_times=(0.4, 0.8, 1.2))
    assert (
        _make_observer(cartpole, _TARGETS, longer, _DEFAULT_OPTIONS)[0].program
        is not first[0].program
    )


def test_an_excitation_with_as_many_samples_compiles_nothing_new(cartpole, coast):
    """The excitation's initial state and sample times are the program's arguments:
    another of as many samples runs the observer and Jacobian the first compiled,
    and so does one of one sample, integrated as two segments (its first kept)."""
    values = jnp.asarray([0.05])

    def run(excitation):
        observe, _nq, _nv = _make_observer(
            cartpole, _TARGETS, excitation, _DEFAULT_OPTIONS
        )
        jac = _observer_jacobian(cartpole, _TARGETS, excitation, _DEFAULT_OPTIONS)
        return np.asarray(observe(values)), np.asarray(jac(values))

    run(coast)
    faster = design_coast_excitation(cartpole, speed=0.2, sample_times=(0.3, 0.7))
    still = Excitation(q0=(0.0, 0.0), qd0=(0.0, 0.0), sample_times=(0.4,))
    twice = Excitation(q0=(0.0, 0.0), qd0=(0.0, 0.0), sample_times=(0.4, 0.4))
    _compiled.clear()
    _counting[0] = True
    try:
        run(faster)
        one = run(still)
        two = run(twice)
    finally:
        _counting[0] = False
    # Nothing compiled but the one-op slice that keeps a one-sample run's first row.
    assert not [name for name in _compiled if "slice" not in name], dict(_compiled)
    # A one-sample run's states and Jacobian rows: its two-segment run's first.
    assert one[0].shape == (4,) and one[1].shape == (4, 1)
    assert np.array_equal(one[0], two[0][:4]) and np.array_equal(one[1], two[1][:4])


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
