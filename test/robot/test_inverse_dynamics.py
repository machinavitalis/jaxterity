# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A robot's gravity torque and inverse dynamics, in public.

Checked against MuJoCo's own C implementation (``mj_rne`` / ``mj_inverse`` on the
CPU model, a code path independent of MJX) and against the forward dynamics, on
poses drawn inside the joint limits; and what they do at a limit, where MuJoCo's
limit constraint acts and these torques deliberately do not include it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.robot import from_urdf
from jaxterity.zoo import so100

_POSES = 8


def _inside_limits(robot, n, seed=0):
    from jaxterity.calibrate.active import dof_joint_names

    names = dof_joint_names(robot)
    lo = np.array([robot.joint_map[k].limits.lower for k in names])
    hi = np.array([robot.joint_map[k].limits.upper for k in names])
    return lo + (0.05 + 0.9 * np.random.default_rng(seed).random((n, lo.size))) * (
        hi - lo
    )


def _cpu(robot):
    model = mujoco.MjModel.from_xml_string(robot.to_mjcf())
    return model, mujoco.MjData(model)


def test_the_urdf_robot_has_public_gravity_and_inverse_dynamics():
    robot = from_urdf(so100.URDF_PATH)
    assert callable(robot.gravity_torque) and callable(robot.inverse_dynamics)


@pytest.mark.parametrize("name", ["urdf", "calibrated"])
def test_gravity_torque_matches_mujoco_c_inside_the_limits(name):
    robot = from_urdf(so100.URDF_PATH) if name == "urdf" else zoo.calibrated("so100")
    model, data = _cpu(robot)
    poses = _inside_limits(robot, _POSES)
    ours = np.asarray(robot.gravity_torque(poses))
    for q, tau in zip(poses, ours, strict=True):
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(tau, data.qfrc_bias, rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(ours)) > 0.1  # a real load, not a trivially zero one


def test_gravity_torque_holds_the_pose_in_the_forward_dynamics():
    robot = from_urdf(so100.URDF_PATH)
    f = robot.functional_dynamics()
    poses = _inside_limits(robot, _POSES, seed=1)
    hold = robot.gravity_torque(poses)
    states = jnp.concatenate([jnp.asarray(poses), jnp.zeros_like(poses)], axis=1)
    qdd = jax.jit(jax.vmap(lambda s, t: f(s, t)[6:]))(states, hold)
    np.testing.assert_allclose(np.asarray(qdd), 0.0, atol=1e-8)


def test_inverse_dynamics_matches_mujoco_c_and_inverts_the_forward_dynamics():
    robot = zoo.calibrated("so100")  # damped joints: the passive term is exercised
    model, data = _cpu(robot)
    model.dof_frictionloss[:] = 0.0  # a constraint in MuJoCo; not in this torque
    rng = np.random.default_rng(2)
    poses = _inside_limits(robot, _POSES, seed=2)
    qd = rng.normal(0.0, 1.0, poses.shape)
    qdd = rng.normal(0.0, 5.0, poses.shape)
    ours = np.asarray(robot.inverse_dynamics(poses, qd, qdd))
    for i in range(_POSES):
        data.qpos[:], data.qvel[:], data.qacc[:] = poses[i], qd[i], qdd[i]
        mujoco.mj_inverse(model, data)
        np.testing.assert_allclose(ours[i], data.qfrc_inverse, rtol=1e-8, atol=1e-10)
    # the frictionless arm's forward dynamics under that torque gives qdd back
    bare = zoo.load("so100")
    f = bare.functional_dynamics()
    tau = np.asarray(bare.inverse_dynamics(poses, qd, qdd))
    back = jax.jit(jax.vmap(lambda s, t: f(s, t)[6:]))(
        jnp.concatenate([poses, qd], axis=1), tau
    )
    np.testing.assert_allclose(np.asarray(back), qdd, rtol=1e-6, atol=1e-6)


def test_at_a_joint_limit_the_torque_leaves_out_the_limit_force():
    """Beyond a limit MuJoCo's limit constraint acts: the forward dynamics under
    the gravity torque no longer holds the pose, as the docstring says."""
    robot = from_urdf(so100.URDF_PATH)
    q = _inside_limits(robot, 1, seed=3)[0]
    from jaxterity.calibrate.active import dof_joint_names

    joint = robot.joint_map[dof_joint_names(robot)[0]]
    q[0] = joint.limits.upper + 0.2
    hold = robot.gravity_torque(q)
    model, data = _cpu(robot)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(np.asarray(hold), data.qfrc_bias, rtol=1e-9, atol=1e-12)
    f = jax.jit(robot.functional_dynamics())
    qdd = f(jnp.concatenate([jnp.asarray(q), jnp.zeros(6)]), hold)[6:]
    assert abs(float(qdd[0])) > 1.0  # the limit pushes the joint back
