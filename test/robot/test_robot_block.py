# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The robot as a block a diagram holds, built through its model-format kind
from the robot file's bytes, matches the robot's own MJX step."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy import library as lib

from jaxterity.errors import JaxterityError
from jaxterity.robot import KINDS, ROBOT_KIND, RobotBlock, UploadError
from jaxterity.testing import tolerances as tol

pytest.importorskip("mujoco")

# No two tests here share a compiled program (each builds and simulates a diagram of
# its own; the shared block only recompiles its forward pass):
# each test's are released after it.
pytestmark = pytest.mark.usefixtures("release_programs_after_each_test")

_ROOT = Path(__file__).resolve().parents[2]
_URDF = _ROOT / "jaxterity" / "zoo" / "so100" / "so101.urdf"
_MJCF = _ROOT / "examples" / "assets" / "so101_mjcf"
#: A calibration's values, as a node carries them (the committed shoulder_pan fit).
_FIT = {"shoulder_pan.damping": 0.415, "shoulder_pan.friction": 0.0147}
_DT, _STEPS = 0.002, 100


def _build(members: dict[str, bytes]):
    return KINDS[ROBOT_KIND].factory(lambda asset: members)


@pytest.fixture(scope="module")
def so101() -> RobotBlock:
    build = _build({"so101.urdf": _URDF.read_bytes()})
    return build(
        asset="sha256:so101",
        format="urdf",
        filename="so101.urdf",
        parameter_names=list(_FIT),
        parameter_values=list(_FIT.values()),
        q0=[0.1, -0.4, 0.6, 0.2, 0.0, 0.1],
        name="arm",
    )


def _rk4(f, state, tau, dt, steps):
    def step(x, _):
        k1 = f(x, tau)
        k2 = f(x + 0.5 * dt * k1, tau)
        k3 = f(x + 0.5 * dt * k2, tau)
        k4 = f(x + dt * k3, tau)
        return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), None

    return jax.lax.scan(step, state, None, length=steps)[0]


def test_the_so101_block_in_a_diagram_matches_its_own_mjx_step(so101):
    robot = so101.robot
    assert (
        float(robot.joint_map["shoulder_pan"].damping) == _FIT["shoulder_pan.damping"]
    )
    tau = jnp.asarray([0.2, 0.5, -0.3, 0.05, 0.0, 0.01])
    builder = jaxonomy.DiagramBuilder()
    arm = builder.add(so101)
    command = builder.add(lib.Constant(tau, name="joint_torque"))
    builder.connect(command.output_ports[0], arm.input_ports[0])
    diagram = builder.build()
    context = diagram.create_context()

    # The block's own derivative is MJX's, with the node's parameters applied.
    f = robot.functional_dynamics()
    x0 = context[arm.system_id].continuous_state
    xdot = arm.eval_time_derivatives(context)
    np.testing.assert_allclose(np.asarray(xdot), np.asarray(f(x0, tau)), atol=1e-12)

    res = jaxonomy.simulate(
        diagram,
        context,
        (0.0, _DT * _STEPS),
        options=SimulatorOptions(
            math_backend="jax", ode_solver_method="rk4", max_minor_step_size=_DT
        ),
        recorded_signals={"q": arm.output_ports[0], "qd": arm.output_ports[1]},
    )
    expected = _rk4(f, x0, tau, _DT, _STEPS)
    nq = robot.mjx_model().nq
    np.testing.assert_allclose(
        np.asarray(res.outputs["q"])[-1],
        np.asarray(expected[:nq]),
        atol=tol.atol("joint_position", "rk4", "float64"),
        rtol=tol.rtol("joint_position", "rk4", "float64"),
    )
    np.testing.assert_allclose(
        np.asarray(res.outputs["qd"])[-1],
        np.asarray(expected[nq:]),
        atol=tol.atol("joint_velocity", "rk4", "float64"),
        rtol=tol.rtol("joint_velocity", "rk4", "float64"),
    )


def test_a_feedback_loop_on_q_and_qd_needs_no_feedthrough(so101):
    """q and qd are read from the state, so a PD law closes the loop.

    Run at the module's fixed RK4 step, as the test above: what it checks is the
    loop, not the solver. Left to ``auto`` the loop reads as stiff (the wrist's
    5 ms mode against the shoulder's 68 s) and compiles BDF's solve over the arm,
    52 s and 4.3 GB; BDF over the robot block is
    ``test_robot_block_bdf.py``'s.
    """
    builder = jaxonomy.DiagramBuilder()
    arm = builder.add(so101)
    kp = builder.add(lib.Gain(-0.5, name="kp"))  # gentle: the wrist and gripper
    kd = builder.add(lib.Gain(-0.005, name="kd"))  # inertias are ~1e-5 kg m^2
    total = builder.add(lib.Adder(2, name="tau"))
    builder.connect(arm.output_ports[0], kp.input_ports[0])
    builder.connect(arm.output_ports[1], kd.input_ports[0])
    builder.connect(kp.output_ports[0], total.input_ports[0])
    builder.connect(kd.output_ports[0], total.input_ports[1])
    builder.connect(total.output_ports[0], arm.input_ports[0])
    diagram = builder.build()
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 0.1),
        options=SimulatorOptions(
            math_backend="jax", ode_solver_method="rk4", max_minor_step_size=_DT
        ),
        recorded_signals={"q": arm.output_ports[0]},
    )
    q = np.asarray(res.outputs["q"])
    assert np.all(np.isfinite(q)) and not np.allclose(q[-1], q[0])


def test_the_kind_table_describes_the_block_it_builds(so101):
    kind = KINDS[ROBOT_KIND]
    assert kind.inputs == tuple(p.name for p in so101.input_ports) == ("tau",)
    assert kind.outputs == tuple(p.name for p in so101.output_ports) == ("q", "qd")
    assert [p.name for p in kind.params if p.required] == [
        "asset",
        "format",
        "filename",
    ]
    fmt = next(p for p in kind.params if p.name == "format")
    assert fmt.choices == ("urdf", "mjcf")
    assert set(so101.dynamic_parameters) >= set(_FIT)


def test_the_kind_reads_an_mjcf_upload_through_the_bytes_form():
    members = {
        p.relative_to(_MJCF).as_posix(): p.read_bytes()
        for p in _MJCF.rglob("*")
        if p.is_file()
    }
    block = _build(members)(asset="a", format="mjcf", filename="scene.xml")
    assert [p.name for p in block.output_ports] == ["q", "qd"]
    hostile = {"scene.xml": b'<mujoco model="m"><include file="/etc/passwd"/></mujoco>'}
    with pytest.raises(UploadError) as info:
        _build(hostile)(asset="a", format="mjcf", filename="scene.xml")
    assert info.value.reason == "outside-upload"


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"format": "sdf"}, "neither 'urdf' nor 'mjcf'"),
        ({"filename": "other.urdf"}, "not one of the upload's files"),
        ({"parameter_names": ["a.damping"], "parameter_values": []}, "one value per"),
        (
            {"parameter_names": ["shoulder_pan.damping"], "parameter_values": ["x"]},
            "finite number",
        ),
        (
            {"parameter_names": ["nowhere.damping"], "parameter_values": [1.0]},
            "not a known link or joint",
        ),
        ({"module": "os.system"}, "unknown argument"),
    ],
)
def test_the_kind_refuses_what_a_node_must_not_carry(arguments, message):
    build = _build({"so101.urdf": _URDF.read_bytes()})
    node = {"asset": "a", "format": "urdf", "filename": "so101.urdf", **arguments}
    with pytest.raises((JaxterityError, ValueError), match=message):
        build(**node)


def test_the_kind_takes_what_a_model_loader_hands_it():
    """A loader calls a kind its caller supplies with keyword arguments only: the
    node's ``name`` and ``ui_id`` and its literals, parsed by the strict grammar."""
    from jaxonomy.dashboard.serialization.from_model_json import parse_literal

    build = _build({"so101.urdf": _URDF.read_bytes()})
    literals = {
        "asset": '"sha256:so101"',
        "format": '"urdf"',
        "filename": '"so101.urdf"',
        "parameter_names": json.dumps(list(_FIT)),
        "parameter_values": json.dumps(list(_FIT.values())),
        "q0": "[0.1, -0.4, 0.6, 0.2, 0.0, 0.1]",
    }
    block = build(
        name="arm",
        ui_id="node-7",
        **{key: parse_literal(text) for key, text in literals.items()},
    )
    assert (block.name, block.ui_id) == ("arm", "node-7")
    assert float(block.robot.joint_map["shoulder_pan"].friction) == 0.0147


# A fit's values as the block's inputs: each joint's damping and friction reach the
# compiled program as dynamic parameters, so a new fit runs the program compiled before
# it. The robot file reads no friction, so a friction given afterwards reaches joints
# built without any.
_FIT_2 = {
    "shoulder_pan.damping": 0.40,
    "shoulder_pan.friction": 0.04,
    "elbow_flex.friction": 0.03,
}
_TAU = jnp.asarray([0.0, 0.1, -0.1, 0.05, 0.0, 0.0])


def _diagram(block):
    builder = jaxonomy.DiagramBuilder()
    arm = builder.add(block)
    command = builder.add(lib.Constant(_TAU, name="joint_command"))
    builder.connect(command.output_ports[0], arm.input_ports[0])
    return builder.build(), arm


def _final_q(diagram, arm, options, params=None):
    context = diagram.create_context()
    if params:
        leaf = context[arm.system_id].with_parameters(
            {k: jnp.asarray(v) for k, v in params.items()}
        )
        context = context.with_subcontext(arm.system_id, leaf)
    res = jaxonomy.simulate(
        diagram,
        context,
        (0.0, 0.5),
        options=options,
        recorded_signals={"q": arm.output_ports[0]},
    )
    return np.asarray(res.outputs["q"])[-1]


_DOPRI5 = SimulatorOptions(
    math_backend="jax", ode_solver_method="dopri5", rtol=1e-9, atol=1e-11
)


def test_a_fit_given_as_the_blocks_inputs_moves_it_as_one_built_with_it():
    """The same final angles, bit for bit, whether a fit's damping and friction are read
    with the robot (static) or given to a block built without them (dynamic), on
    joints the file gives no friction.
    """
    from jaxterity.robot import from_urdf

    robot = from_urdf(_URDF)
    assert all(float(j.friction) == 0.0 for j in robot.joints)
    diagram, arm = _diagram(RobotBlock(robot))
    for fit in (_FIT, _FIT_2):
        static = _final_q(*_diagram(RobotBlock(robot.with_parameters(fit))), _DOPRI5)
        dynamic = _final_q(diagram, arm, _DOPRI5, fit)
        assert np.array_equal(static, dynamic), (fit, static - dynamic)
    plain = _final_q(diagram, arm, _DOPRI5)
    assert np.max(np.abs(dynamic - plain)) > 0.1, "the friction given afterwards acts"


def test_a_second_fit_reruns_the_program_compiled_for_the_first():
    """A new fit's values change no shape and no structure: its run compiles nothing."""
    from jaxterity.robot import from_urdf

    compiles = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda name, _s, **_k: (
            compiles.append(name)
            if name == "/jax/core/compile/backend_compile_duration"
            else None
        )
    )
    diagram, arm = _diagram(RobotBlock(from_urdf(_URDF)))
    _final_q(diagram, arm, _DOPRI5, _FIT)
    before = len(compiles)
    _final_q(diagram, arm, _DOPRI5, _FIT_2)
    assert len(compiles) == before


def test_the_blocks_friction_rows_leave_a_robot_without_friction_as_it_was():
    """Every moving joint keeps a dry-friction row, its friction read at least at
    FRICTION_FLOOR; a robot without friction moves as it did with no row: with a
    fixed RK4 step, to rounding.
    """
    from jaxterity.robot import from_urdf
    from jaxterity.robot.robot import FRICTION_FLOOR, _RobotSystem

    assert FRICTION_FLOOR <= 1e-30
    robot = from_urdf(_URDF)
    rk4 = SimulatorOptions(
        math_backend="jax", ode_solver_method="rk4", max_minor_step_size=1e-3
    )
    for r in (robot, robot.with_parameters(_FIT)):
        before = _final_q(
            *_diagram(_RobotSystem(r, actuation=True, split_outputs=True)), rk4
        )
        after = _final_q(*_diagram(RobotBlock(r)), rk4)
        np.testing.assert_allclose(after, before, rtol=0, atol=1e-12)


# A mass, COM, inertia or armature given to the block as a dynamic parameter, against
# the robot built with the same value. MuJoCo derives constants from them at its
# reference pose (each joint's and body's inverse weight, which set how soft a limit,
# friction or contact row is); the block computes them in its program from the
# dynamic values, as mj_setConst does.
_ALL_SAMPLES = SimulatorOptions(
    math_backend="jax",
    ode_solver_method="dopri5",
    rtol=1e-9,
    atol=1e-11,
    buffer_length=16384,
)


def _inertial_cases(robot):
    """Each name with a value, and the robot built with that value."""
    import mujoco

    mj = mujoco.MjModel.from_xml_string(robot.to_mjcf())
    wrist = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "wrist_link")
    moments = np.asarray(mj.body_inertia[wrist]) * 1.5
    frame = np.zeros(9)
    mujoco.mju_quat2Mat(frame, mj.body_iquat[wrist])
    frame = frame.reshape(3, 3)
    com = np.asarray(robot.link_map["lower_arm_link"].com) + np.array([0.01, 0, 0])
    return {
        "upper_arm_link.mass": (0.103 * 1.3, {"upper_arm_link.mass": 0.103 * 1.3}),
        "lower_arm_link.com": (com, {"lower_arm_link.com": com}),
        "wrist_link.inertia_diag": (
            moments,
            {"wrist_link.inertia": frame @ np.diag(moments) @ frame.T},
        ),
        "elbow_flex.armature": (0.01, {"elbow_flex.armature": 0.01}),
    }


def test_the_blocks_derived_constants_are_mujocos_for_the_robot_built_with_them():
    """The inverse weights the block computes in its program from a dynamic mass, COM,
    inertia or armature are those MuJoCo compiles for the robot built with the value."""
    from jaxterity.robot import from_urdf
    from jaxterity.robot.robot import _with_derived_constants

    robot = from_urdf(_URDF)
    block = RobotBlock(robot)
    fields = {"mass": "body_mass", "com": "body_ipos", "inertia_diag": "body_inertia"}
    for name, (value, built) in _inertial_cases(robot).items():
        link_or_joint, field = name.split(".")
        model = block._mjx_model
        if field == "armature":
            dof = next(d for p, f, d in block._joint_params if p == name)
            model = model.replace(dof_armature=model.dof_armature.at[dof].set(value))
        else:
            bid = next(
                b for p, b in getattr(block, f"_{_PARAM_LISTS[field]}") if p == name
            )
            arr = getattr(model, fields[field])
            model = model.replace(
                **{fields[field]: arr.at[bid].set(jnp.asarray(value))}
            )
        computed = _with_derived_constants(block._mjx, model, block._derived)
        expected = RobotBlock(robot.with_parameters(built))._mjx_model.dof_invweight0
        np.testing.assert_allclose(
            computed.dof_invweight0, expected, rtol=1e-12, err_msg=name
        )


_PARAM_LISTS = {
    "mass": "mass_params",
    "com": "com_params",
    "inertia_diag": "inertia_params",
}


@pytest.mark.parametrize(
    "name",
    [
        "upper_arm_link.mass",
        "lower_arm_link.com",
        "wrist_link.inertia_diag",
        "elbow_flex.armature",
    ],
)
def test_a_mass_com_inertia_or_armature_as_an_input_moves_it_as_one_built_with_it(
    name,
):
    """The same final angles, given as the block's dynamic parameter or built into
    the robot: bit for bit, but for an inertia, whose principal frame MuJoCo finds
    again from the built tensor (to 1e-14), so within the integrator's tolerance."""
    from jaxterity.robot import from_urdf

    robot = from_urdf(_URDF)
    value, built = _inertial_cases(robot)[name]
    static = _final_q(*_diagram(RobotBlock(robot.with_parameters(built))), _ALL_SAMPLES)
    diagram, arm = _diagram(RobotBlock(robot))
    dynamic = _final_q(diagram, arm, _ALL_SAMPLES, {name: value})
    if name.endswith(".inertia_diag"):
        np.testing.assert_allclose(dynamic, static, rtol=0, atol=1e-6)
    else:
        assert np.array_equal(dynamic, static)


def test_a_second_mass_reruns_the_program_compiled_for_the_first():
    """A mass given as the block's input is an input of its compiled program: a second
    value compiles nothing."""
    from jaxterity.robot import from_urdf

    compiles = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda name, _s, **_k: (
            compiles.append(name)
            if name == "/jax/core/compile/backend_compile_duration"
            else None
        )
    )
    diagram, arm = _diagram(RobotBlock(from_urdf(_URDF)))
    _final_q(diagram, arm, _DOPRI5, {"upper_arm_link.mass": 0.12})
    before = len(compiles)
    _final_q(diagram, arm, _DOPRI5, {"upper_arm_link.mass": 0.14})
    assert len(compiles) == before
