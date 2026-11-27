# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A robot's MJX forward dynamics as a Jaxonomy ``LeafSystem``.

:class:`_RobotSystem` is what :meth:`Robot.build_system` and
:meth:`Robot.to_diagram` build, and what :class:`~jaxterity.robot.RobotBlock`
extends. It lives apart from :mod:`jaxterity.robot.robot` so that loading a
robot, to read, plan or check it, does not import the engine: this module, and
with it ``jaxonomy``, is imported only when a robot is simulated.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxonomy.framework import DependencyTicket
from jaxonomy.framework.leaf_system import LeafSystem

from ..errors import JaxterityError
from . import implicit
from .robot import (
    _JOINT_FIELD_TO_MJX,
    FRICTION_FLOOR,
    Robot,
    _derived_structure,
    _lazy_mjx,
    _quat_mul,
    _with_derived_constants,
    _with_friction_rows,
)
from .structure import JointType


class _RobotSystem(LeafSystem):
    """Jaxonomy ``LeafSystem`` wrapping MJX forward dynamics for a ``Robot``."""

    def __init__(
        self,
        robot: Robot,
        q0=None,
        qd0=None,
        actuation: bool = False,
        implicit_vjp: bool = False,
        *,
        split_outputs: bool = False,
        friction_rows: bool = False,
        derived_constants: bool = False,
        name: str | None = None,
        ui_id: str | None = None,
    ):
        super().__init__(name=name or robot.name, ui_id=ui_id)
        self._actuation = bool(actuation)
        mujoco, mjx = _lazy_mjx()

        mjcf = robot.to_mjcf()
        mj_model = mujoco.MjModel.from_xml_string(mjcf)
        self._mjx_model = mjx.put_model(mj_model)
        # With ``friction_rows`` every moving joint keeps a dry-friction row and
        # its friction is read at least at FRICTION_FLOOR (see _with_friction_rows).
        self._friction_floor = FRICTION_FLOOR if friction_rows else None
        if friction_rows:
            self._mjx_model = _with_friction_rows(self._mjx_model, robot, mj_model)
        # With ``derived_constants`` the constants MuJoCo derives from the masses,
        # inertias and armatures are computed in the program from the dynamic
        # values (see _with_derived_constants).
        self._derived = _derived_structure(mj_model) if derived_constants else None
        self._mjx = mjx
        self._nq = int(mj_model.nq)
        self._nv = int(mj_model.nv)
        # Reverse-mode differentiable constraint solve (IFT wrap); None → raw
        # MJX forward (forward-mode differentiable, reverse-mode raises on
        # constrained models). Built once — the wrap validates contact scope.
        self._qacc_fn = (
            implicit.implicit_qacc(mjx, self._mjx_model) if implicit_vjp else None
        )
        # MJX's forward pass and the derived constants as one compiled program each.
        # The engine calls ``ode`` once outside any trace when it makes a context, and
        # run op by op there MJX's forward compiled some 500 one-op programs (8 s on
        # the SO-101); jitted, it compiles once, and inside a simulation's trace it is
        # inlined as before.
        self._forward_qacc = jax.jit(
            lambda model, q, qd, tau: (
                mjx.forward(
                    model,
                    mjx.make_data(model).replace(qpos=q, qvel=qd, qfrc_applied=tau),
                ).qacc
            )
        )
        derived = self._derived
        self._derive = (
            None
            if derived is None
            else jax.jit(lambda model: _with_derived_constants(mjx, model, derived))
        )

        # index maps: link name -> body id; joint name -> dof index.
        # ``mass``, ``com`` (3-vec → body_ipos), and ``inertia_diag``
        # (3-vec → body_inertia, MuJoCo's *principal* moments) are all
        # runtime-threaded so forward-mode autodiff sees them. The off-diagonal
        # inertia tensor and the inertia-frame rotation (body_iquat) are not
        # yet threaded — fit by structural rebuild via Robot.with_parameters.
        # IMPORTANT: ``com`` and ``inertia_diag`` are seeded from the compiled
        # MJX model rather than directly from ``Link.com`` / ``jnp.diag(Link.inertia)``
        # — MuJoCo's MJCF compiler stores positions in the parent-body frame
        # and diagonalizes the inertia tensor into principal moments (via
        # ``body_iquat``). Seeding from the compiled values keeps the
        # dynamic-parameter defaults bit-equal to the un-overridden simulation.
        self._mass_params: list[tuple[str, int]] = []
        self._com_params: list[tuple[str, int]] = []
        self._inertia_params: list[tuple[str, int]] = []
        for link in robot.links:
            bid = int(mj_model.body(link.name).id)
            mname = f"{link.name}.mass"
            self.declare_dynamic_parameter(mname, jnp.asarray(link.mass))
            self._mass_params.append((mname, bid))
            cname = f"{link.name}.com"
            self.declare_dynamic_parameter(cname, jnp.asarray(mj_model.body_ipos[bid]))
            self._com_params.append((cname, bid))
            iname = f"{link.name}.inertia_diag"
            self.declare_dynamic_parameter(
                iname, jnp.asarray(mj_model.body_inertia[bid])
            )
            self._inertia_params.append((iname, bid))

        self._joint_params: list[tuple[str, str, int]] = []
        for joint in robot.joints:
            if joint.joint_type in (JointType.FIXED, JointType.FLOATING):
                continue  # FIXED is welded; FLOATING has no identifiable dynamics
            jid = int(mj_model.joint(joint.name).id)
            dof = int(mj_model.jnt_dofadr[jid])
            for field in ("damping", "friction", "armature"):
                pname = f"{joint.name}.{field}"
                self.declare_dynamic_parameter(
                    pname, jnp.asarray(getattr(joint, field))
                )
                self._joint_params.append((pname, field, dof))

        # qpos→q̇ map: for a free joint nq≠nv and the quaternion part of q̇ is not
        # the angular velocity (q̇_quat = ½·quat⊗ω), so the configuration
        # derivative is not simply q̇=qd. Record each MuJoCo joint's type and its
        # qpos/dof offsets (static ints), ordered by qpos address, to rebuild q̇.
        self._qmap = tuple(
            sorted(
                (
                    (
                        int(mj_model.jnt_type[jid]),
                        int(mj_model.jnt_qposadr[jid]),
                        int(mj_model.jnt_dofadr[jid]),
                    )
                    for jid in range(int(mj_model.njnt))
                ),
                key=lambda seg: seg[1],
            )
        )
        # mjtJoint: FREE=0, BALL=1. Only then does nq≠nv / the quaternion map apply.
        self._has_quat_dof = any(seg[0] in (0, 1) for seg in self._qmap)
        if any(seg[0] == 1 for seg in self._qmap):
            raise JaxterityError(
                "Ball joints are not supported yet (free/hinge/slide/fixed only)."
            )

        # Default to MuJoCo's reference configuration (qpos0): zeros for
        # hinge/slide, but the identity quaternion (not zeros) for a free joint.
        q0 = jnp.asarray(mj_model.qpos0) if q0 is None else jnp.asarray(q0, dtype=float)
        qd0 = jnp.zeros(self._nv) if qd0 is None else jnp.asarray(qd0, dtype=float)
        self.declare_continuous_state(
            default_value=jnp.concatenate([q0, qd0]), ode=self.ode
        )
        if split_outputs:
            # A canvas wires joint positions and velocities apart: ``q`` then
            # ``qd``, read from the state alone (no feedthrough from ``tau``).
            nq = self._nq
            for port, part, default in (
                ("q", slice(0, nq), q0),
                ("qd", slice(nq, nq + self._nv), qd0),
            ):
                self.declare_output_port(
                    lambda time, state, *inputs, _part=part, **params: (
                        state.continuous_state[_part]
                    ),
                    name=port,
                    prerequisites_of_calc=[DependencyTicket.xc],
                    default_value=default,
                    requires_inputs=False,
                )
        else:
            self.declare_continuous_state_output(name="state")
        # Optional joint-torque input (length nv), applied as qfrc_applied, so an
        # actuator block can drive the robot. Omitted by default → free dynamics.
        if self._actuation:
            self.declare_input_port(name="tau")

    def ode(self, time, state, *inputs, **params):
        x = state.continuous_state
        q, qd = x[: self._nq], x[self._nq : self._nq + self._nv]

        model = self._mjx_model
        for pname, bid in self._mass_params:
            model = model.replace(body_mass=model.body_mass.at[bid].set(params[pname]))
        for pname, bid in self._com_params:
            model = model.replace(body_ipos=model.body_ipos.at[bid].set(params[pname]))
        for pname, bid in self._inertia_params:
            model = model.replace(
                body_inertia=model.body_inertia.at[bid].set(params[pname])
            )
        for pname, field, dof in self._joint_params:
            attr = _JOINT_FIELD_TO_MJX[field]
            value = params[pname]
            if field == "friction" and self._friction_floor is not None:
                value = jnp.maximum(value, self._friction_floor)
            model = model.replace(**{attr: getattr(model, attr).at[dof].set(value)})

        tau = (
            jnp.asarray(inputs[0])
            if (self._actuation and inputs)
            else jnp.zeros(self._nv)
        )
        if self._derive is not None:
            model = self._derive(model)
        if self._qacc_fn is not None:
            qacc = self._qacc_fn(model, q, qd, tau)
        else:
            qacc = self._forward_qacc(model, q, qd, tau)
        return jnp.concatenate([self._config_derivative(q, qd), qacc])

    def _config_derivative(self, q, qd):
        """Map joint velocity ``qd`` (length nv) to the configuration derivative
        ``q̇`` (length nq).

        For hinge/slide joints ``q̇ = qd``. For a free joint the linear part is the
        world-frame velocity and the orientation part is the quaternion rate
        ``½·quat⊗[0, ω_body]`` — *not* the angular velocity — so nq≠nv there.
        """
        if not self._has_quat_dof:
            return qd  # nq == nv: q̇ = qd (the common articulated/fixed-base case)
        blocks = []
        for jtype, qadr, dofadr in self._qmap:
            if jtype == 0:  # free joint: 3 translation + 4 quaternion (qpos), 6 dof
                v_lin = qd[dofadr : dofadr + 3]
                omega = qd[dofadr + 3 : dofadr + 6]
                quat = q[qadr + 3 : qadr + 7]
                d_quat = 0.5 * _quat_mul(quat, jnp.concatenate([jnp.zeros(1), omega]))
                blocks.append(jnp.concatenate([v_lin, d_quat]))
            else:  # slide / hinge: a single dof, q̇ = qd
                blocks.append(qd[dofadr : dofadr + 1])
        return jnp.concatenate(blocks)


__all__: list[str] = []
