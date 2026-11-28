# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A system's state at sample times, from one integration across the window.

The identification observers read a robot's state at each sample time with
:func:`jaxterity._sampled.states_at`: one ``jaxonomy.simulate`` stepped from
sample to sample in a scan, so the compiled program holds one integration
whatever the number of samples. On the cartpole with the active fit's fixed
RK4 step, at times on the step's grid, it gives the states one simulate per
sample from ``t = 0`` gives.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest

from jaxterity import zoo
from jaxterity._sampled import states_at
from jaxterity.calibrate.active import _DEFAULT_OPTIONS

pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def cartpole():
    robot = zoo.load("cartpole")
    q0, qd0 = jnp.zeros(2), jnp.asarray([0.3, 0.0])
    diagram, system = robot.to_diagram(q0=q0, qd0=qd0, return_system=True)
    return diagram, system.system_id


def _observer(cartpole, times):
    diagram, sid = cartpole
    return jax.jit(
        lambda: states_at(
            diagram, diagram.create_context(), sid, times, _DEFAULT_OPTIONS
        )
    )


def test_the_states_are_those_of_one_simulate_per_sample(cartpole):
    """At sample times on the 5 ms step's grid, the stepped integration lands
    where an integration from ``t = 0`` to each sample does."""
    diagram, sid = cartpole
    times = (0.1, 0.2, 0.3)
    ctx = diagram.create_context()
    each = jnp.concatenate(
        [
            jaxonomy.simulate(diagram, ctx, (0.0, t), options=_DEFAULT_OPTIONS)
            .context[sid]
            .continuous_state
            for t in times
        ]
    )
    stepped = _observer(cartpole, times)()
    np.testing.assert_allclose(np.asarray(stepped), np.asarray(each), atol=1e-12)


def test_the_program_is_the_same_size_whatever_the_sample_count(cartpole):
    """Two samples and eight lower to programs of one size (the sample times
    are a constant of it); one simulate per sample grew it with each."""
    sizes = [
        len(_observer(cartpole, tuple(np.linspace(0.2 / k, 0.2, k))).lower().as_text())
        for k in (2, 8)
    ]
    assert sizes[1] < 1.05 * sizes[0], sizes


def test_one_sample_keeps_the_loop_two_samples_have(cartpole):
    """One sample compiles to a program with the scan's loop, as two do, and lands
    where one simulate does. XLA inlines a loop that runs once; on the SO-100 the
    program it then made compiled three times slower.

    This guards ``states_at``'s workaround (one sample integrated as two): a change
    that integrates one sample alone again has one loop fewer here, and fails."""
    diagram, sid = cartpole
    one, two = (
        _observer(cartpole, times).lower().compile() for times in ((0.2,), (0.1, 0.2))
    )
    assert one.as_text().count(" while(") == two.as_text().count(" while(")
    each = (
        jaxonomy.simulate(
            diagram, diagram.create_context(), (0.0, 0.2), options=_DEFAULT_OPTIONS
        )
        .context[sid]
        .continuous_state
    )
    np.testing.assert_allclose(np.asarray(one()), np.asarray(each), atol=1e-12)


def test_decreasing_sample_times_are_refused(cartpole):
    diagram, sid = cartpole
    with pytest.raises(ValueError, match="non-decreasing"):
        states_at(diagram, diagram.create_context(), sid, (0.2, 0.1), None)
