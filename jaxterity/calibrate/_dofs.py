# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A robot's movable joints in the order of its simulation state.

Apart from :mod:`jaxterity.calibrate.active` (which re-exports it) so that a
reader of the state's column order, the capture planner among them, does not
import the engine.
"""

from __future__ import annotations

from ..robot import Robot
from ..robot.structure import JointType


def dof_joint_names(robot: Robot) -> tuple[str, ...]:
    """Movable-joint names in MJX DOF order (the order of simulation state).

    Args
    ----
    robot : Robot
        The robot whose lowered model defines the DOF order.

    Returns
    -------
    tuple[str, ...]
        Non-fixed, non-floating joint names ordered by their MJX DOF address —
        the column order of the ``q`` / ``qd`` telemetry channels.
    """
    import mujoco

    mj = mujoco.MjModel.from_xml_string(robot.to_mjcf())
    pairs: list[tuple[int, str]] = []
    for joint in robot.joints:
        if joint.joint_type in (JointType.FIXED, JointType.FLOATING):
            continue
        jid = int(mj.joint(joint.name).id)
        pairs.append((int(mj.jnt_dofadr[jid]), joint.name))
    return tuple(name for _, name in sorted(pairs))


__all__ = ["dof_joint_names"]
