# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A robot system's forward pass compiles as one program.

The engine evaluates a system's ``ode`` once outside any trace when it makes a
context. Run op by op there, MJX's forward pass compiled one small program per
operation: some 530 compiles and 8 s for the SO-101 twin's context. The robot
system keeps MJX's forward pass (and a robot block's derived constants) as one
jitted program, so a context compiles it once, and a simulation's trace inlines
it.
"""

from __future__ import annotations

import collections

import jax.monitoring as monitoring
import pytest

from jaxterity.twin import so101_twin

pytest.importorskip("mujoco")

_COMPILE = "/jax/core/compile/backend_compile_duration"
_counts: collections.Counter = collections.Counter()
_counting = [False]


def _count(name: str, secs: float, **_: object) -> None:
    if _counting[0] and name == _COMPILE:
        _counts[name] += 1


monitoring.register_event_duration_secs_listener(_count)


def test_a_twins_context_compiles_the_robots_forward_pass_once():
    """The SO-101 twin's context (its robot, six thermal nodes, their wiring)
    compiles under 100 programs, where an op-by-op forward pass compiled 528."""
    diagram = so101_twin("SO101-COMPILES").to_diagram()
    _counts.clear()
    _counting[0] = True
    try:
        diagram.create_context()
    finally:
        _counting[0] = False
    assert _counts[_COMPILE] < 100, _counts[_COMPILE]
