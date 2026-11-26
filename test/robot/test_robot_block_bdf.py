# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A robot block under an implicit solver: the SO-101 falling 1 s from its reference
pose, its dry-friction rows on every joint.

BDF's Newton iteration takes the block's right-hand side and its forward-mode
Jacobian, which the rows leave as they were to rounding. At rtol 1e-10 BDF ends
where Dopri5 does. Both runs keep every sample, so the angles compared are at the
end: a recording whose buffer fills keeps every k-th sample, and its last can come
up to k steps before the end.
"""

from __future__ import annotations

import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy import library as lib

from jaxterity.robot import RobotBlock, from_urdf
from jaxterity.zoo import so100

_TAU = [0.0, 0.1, -0.1, 0.05, 0.0, 0.0]
#: Enough samples for BDF's every step on the fall at rtol 1e-10 (about 5,700).
_BUFFER = 16384


def _final(method: str) -> tuple[float, np.ndarray]:
    block = RobotBlock(from_urdf(so100.URDF_PATH))
    builder = jaxonomy.DiagramBuilder()
    arm = builder.add(block)
    command = builder.add(lib.Constant(jnp.asarray(_TAU), name="joint_command"))
    builder.connect(command.output_ports[0], arm.input_ports[0])
    diagram = builder.build()
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method=method,
        rtol=1e-10,
        atol=1e-12,
        buffer_length=_BUFFER,
    )
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 1.0),
        options=options,
        recorded_signals={"q": arm.output_ports[0]},
    )
    return float(np.asarray(res.time)[-1]), np.asarray(res.outputs["q"])[-1]


@pytest.mark.nightly
def test_bdf_on_a_robot_block_ends_where_dopri5_does():
    """BDF and Dopri5 at rtol 1e-10 end within 1e-6 rad of each other (they end 2e-8
    apart), each recorded to the fall's last instant."""
    t_bdf, q_bdf = _final("bdf")
    t_dopri5, q_dopri5 = _final("dopri5")
    assert t_bdf == t_dopri5 == 1.0
    assert np.max(np.abs(q_bdf - q_dopri5)) < 1e-6
