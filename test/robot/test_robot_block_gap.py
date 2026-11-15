# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""What ``KNOWN_GAPS.md`` says a robot block is, and that no model-format kind
names it yet: when either changes, the gap's text must change with it."""

from __future__ import annotations

import pytest

from jaxterity import zoo

pytest.importorskip("mujoco")


def test_the_robot_block_has_the_ports_parameters_and_state_the_gap_names():
    robot = zoo.load("so100")
    block = robot.build_system(actuation=True)
    assert [p.name for p in block.input_ports] == ["tau"]
    assert [p.name for p in block.output_ports] == ["state"]
    moving = [j.name for j in robot.joints if j.joint_type.name != "FIXED"]
    expected = {
        f"{link.name}.{field}"
        for link in robot.links
        for field in ("mass", "com", "inertia_diag")
    } | {f"{j}.{f}" for j in moving for f in ("damping", "friction", "armature")}
    assert set(block.dynamic_parameters) == expected
    state = block.create_context()[block.system_id].continuous_state
    assert state.shape == (2 * len(moving),)  # [q, qd], nq = nv on hinges


def test_no_model_format_kind_names_a_robot_block_yet():
    from jaxonomy.dashboard.serialization import block_interface

    block = zoo.load("so100").build_system(actuation=True)
    assert block_interface.kind_for_class(type(block)) is None
    for kind in ("core.MuJoCo", "core.CustomLeafSystem"):
        assert kind in block_interface.STRICT_EXCLUDED
