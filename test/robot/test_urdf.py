# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""URDF importer tests: parse, warnings, round-trip, simulate, transmissions."""

from __future__ import annotations

import dataclasses
import pathlib

import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions

from jaxterity import zoo
from jaxterity.errors import JaxterityError
from jaxterity.robot import (
    ActuatorThermal,
    JointType,
    Robot,
    Transmission,
    UrdfWarning,
    from_urdf,
    to_urdf,
)

pytest.importorskip("mujoco")

_ARM_URDF = """<?xml version="1.0"?>
<robot name="arm">
  <link name="base">
    <inertial><origin xyz="0 0 0"/><mass value="0.5"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01"/></inertial>
  </link>
  <link name="link1">
    <inertial><origin xyz="0 0 -0.5"/><mass value="1.0"/>
      <inertia ixx="0.1" iyy="0.1" izz="0.001"/></inertial>
  </link>
  <link name="link2">
    <inertial><origin xyz="0 0 -0.5"/><mass value="0.8"/>
      <inertia ixx="0.08" iyy="0.08" izz="0.001"/></inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="50" velocity="10"/>
    <dynamics damping="0.1" friction="0.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 -1.0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="50" velocity="10"/>
    <dynamics damping="0.05" friction="0.0"/>
  </joint>
</robot>
"""


def _write(tmp_path, text: str, name: str = "arm.urdf"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_from_urdf_parses_structure_and_params(tmp_path):
    robot = from_urdf(_write(tmp_path, _ARM_URDF))
    assert isinstance(robot, Robot)
    assert set(robot.link_map) == {"base", "link1", "link2"}
    assert set(robot.joint_map) == {"j1", "j2"}
    assert robot.joint_map["j1"].joint_type is JointType.REVOLUTE
    np.testing.assert_allclose(float(robot.link_map["link1"].mass), 1.0)
    np.testing.assert_allclose(np.asarray(robot.link_map["link1"].com), [0, 0, -0.5])
    np.testing.assert_allclose(float(robot.joint_map["j1"].damping), 0.1)
    # joint origin translation came from <origin xyz>
    np.testing.assert_allclose(
        np.asarray(robot.joint_map["j2"].origin.translation), [0, 0, -1.0]
    )


def test_unsupported_joint_type_warns(tmp_path):
    urdf = _ARM_URDF.replace('type="revolute"', 'type="floating"', 1)
    with pytest.warns(UrdfWarning, match="unsupported type 'floating'"):
        robot = from_urdf(_write(tmp_path, urdf))
    assert "j1" not in robot.joint_map  # skipped, not silently kept


def test_missing_inertial_warns(tmp_path):
    urdf = """<?xml version="1.0"?>
<robot name="r">
  <link name="base"/>
  <link name="bob"><inertial><origin xyz="0 0 -1"/><mass value="1"/>
    <inertia ixx="1e-6" iyy="1e-6" izz="1e-6"/></inertial></link>
  <joint name="j" type="continuous"><parent link="base"/><child link="bob"/>
    <origin xyz="0 0 0"/><axis xyz="0 1 0"/></joint>
</robot>"""
    with pytest.warns(UrdfWarning, match="no <inertial>"):
        from_urdf(_write(tmp_path, urdf))


def test_semantic_roundtrip(tmp_path):
    robot = from_urdf(_write(tmp_path, _ARM_URDF))
    out = tmp_path / "out.urdf"
    to_urdf(robot, out)
    robot2 = from_urdf(out)
    assert set(robot.link_map) == set(robot2.link_map)
    assert set(robot.joint_map) == set(robot2.joint_map)
    for name, link in robot.link_map.items():
        link2 = robot2.link_map[name]
        np.testing.assert_allclose(float(link.mass), float(link2.mass))
        np.testing.assert_allclose(np.asarray(link.com), np.asarray(link2.com))
        np.testing.assert_allclose(
            np.asarray(link.inertia), np.asarray(link2.inertia), atol=1e-12
        )
    for name, joint in robot.joint_map.items():
        j2 = robot2.joint_map[name]
        assert joint.joint_type is j2.joint_type
        np.testing.assert_allclose(float(joint.damping), float(j2.damping))
        np.testing.assert_allclose(
            np.asarray(joint.origin.translation),
            np.asarray(j2.origin.translation),
            atol=1e-9,
        )


def test_imported_robot_simulates(tmp_path):
    robot = from_urdf(_write(tmp_path, _ARM_URDF))
    diagram, sysm = robot.to_diagram(q0=[0.2, -0.3], qd0=[0.0, 0.0], return_system=True)
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 1.0),
        options=SimulatorOptions(
            math_backend="jax", ode_solver_method="rk4", max_minor_step_size=0.005
        ),
    )
    x = np.asarray(res.context[sysm.system_id].continuous_state)
    assert x.shape == (4,)  # [q1, q2, qd1, qd2]
    assert np.all(np.isfinite(x))


# --- transmissions: the actuators and their thermal parameters ---------------

_SO101_URDF = (
    pathlib.Path(__file__).parents[2] / "jaxterity" / "zoo" / "so100" / "so101.urdf"
)
_SO101_ACTUATORS = {
    "shoulder_pan": "motor1",
    "shoulder_lift": "motor2",
    "elbow_flex": "motor3",
    "wrist_flex": "motor4",
    "wrist_roll": "motor5",
    "gripper": "motor6",
}
#: The SO-101's attestation handles and parameter count from before transmissions
#: were read: reading them must not move a robot's identity.
_SO101_HANDLE = "dab1e5f8e16a96af38e5a6066d9059307d17e21351b90ea487f1e4ca32124c9c"
_SO101_CALIBRATED_HANDLE = (
    "d9c58eeb8a95f7d14636e83fd32a73da4038d25ef57d9f69daa4a1c503bd9766"
)
_SO101_N_PARAMETERS = 45


def _with_transmission(body: str) -> str:
    return _ARM_URDF.replace("</robot>", body + "\n</robot>")


_J1_TRANSMISSION = """
  <transmission name="j1_trans">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="j1"><hardwareInterface>EffortJointInterface</hardwareInterface></joint>
    <actuator name="m1">
      <mechanicalReduction>-2.5</mechanicalReduction>
      {thermal}
    </actuator>
  </transmission>"""


def test_the_so101_transmissions_are_read_with_their_thermal_values():
    robot = from_urdf(_SO101_URDF)
    assert len(robot.transmissions) == 6
    thermal = ActuatorThermal(capacitance=15.0, resistance=4.0, power_gain=6.0)
    for joint, actuator in _SO101_ACTUATORS.items():
        transmission = robot.transmission_for(joint)
        assert transmission == Transmission(
            name=f"{joint}_trans",
            joint=joint,
            actuator=actuator,
            reduction=1.0,
            thermal=thermal,
        )
    assert robot.transmission_for("gripper_frame_joint") is None


def test_to_urdf_round_trips_transmissions(tmp_path):
    so101 = from_urdf(_SO101_URDF)
    to_urdf(so101, tmp_path / "so101.urdf")
    assert from_urdf(tmp_path / "so101.urdf").transmissions == so101.transmissions

    # A reversed reduction other than 1, and an actuator without thermal
    # parameters.
    arm = from_urdf(
        _write(tmp_path, _with_transmission(_J1_TRANSMISSION.format(thermal="")))
    )
    assert arm.transmissions == (
        Transmission(name="j1_trans", joint="j1", actuator="m1", reduction=-2.5),
    )
    to_urdf(arm, tmp_path / "arm_out.urdf")
    assert from_urdf(tmp_path / "arm_out.urdf").transmissions == arm.transmissions


def test_transmissions_leave_the_handle_and_parameters_as_they_were():
    robot = from_urdf(_SO101_URDF)
    bare = dataclasses.replace(robot, transmissions=())
    assert robot.attestation_handle == bare.attestation_handle == _SO101_HANDLE
    assert robot.parameters().keys() == bare.parameters().keys()
    assert len(robot.parameters()) == _SO101_N_PARAMETERS
    assert all(".thermal" not in key for key in robot.parameters())
    calibrated = zoo.calibrated("so100")
    assert calibrated.transmissions == robot.transmissions
    assert calibrated.attestation_handle == _SO101_CALIBRATED_HANDLE
    assert sorted(calibrated.parameters()) == sorted(robot.parameters())


def test_every_rebuild_of_a_robot_keeps_its_transmissions():
    from jaxterity.objects import RigidPayload, attach_payload

    robot = from_urdf(_SO101_URDF)
    rebuilt = (
        robot.with_parameters({"shoulder_pan.damping": 0.2}),
        robot.with_welded_joints(("gripper",)),
        robot.with_provenance(("recipe", "1", "hash")),
        attach_payload(robot, RigidPayload(attach_link="gripper_frame_link")),
    )
    for other in rebuilt:
        assert other.transmissions == robot.transmissions


def test_another_transmission_type_warns_and_is_skipped(tmp_path):
    body = _J1_TRANSMISSION.format(thermal="").replace(
        "transmission_interface/SimpleTransmission",
        "transmission_interface/DifferentialTransmission",
    )
    with pytest.warns(UrdfWarning, match="unsupported type .*DifferentialTransmission"):
        robot = from_urdf(_write(tmp_path, _with_transmission(body)))
    assert robot.transmissions == ()


def test_a_transmission_of_a_joint_the_robot_lacks_warns(tmp_path):
    body = _J1_TRANSMISSION.format(thermal="").replace('name="j1"', 'name="j9"')
    with pytest.warns(UrdfWarning, match="'j9'"):
        robot = from_urdf(_write(tmp_path, _with_transmission(body)))
    assert robot.transmissions == ()


@pytest.mark.parametrize(
    "thermal, match",
    [
        pytest.param(
            '<thermal capacitance="15" resistance="4"/>', "power_gain", id="missing"
        ),
        pytest.param(
            '<thermal capacitance="hot" resistance="4" power_gain="6"/>',
            "capacitance",
            id="not-a-number",
        ),
        pytest.param(
            '<thermal capacitance="15" resistance="0" power_gain="6"/>',
            "resistance",
            id="not-positive",
        ),
    ],
)
def test_a_malformed_thermal_element_is_refused(tmp_path, thermal, match):
    urdf = _with_transmission(_J1_TRANSMISSION.format(thermal=thermal))
    with pytest.raises(JaxterityError, match=match):
        from_urdf(_write(tmp_path, urdf))


def test_a_zero_reduction_is_refused(tmp_path):
    body = _J1_TRANSMISSION.format(thermal="").replace(">-2.5<", ">0<")
    with pytest.raises(JaxterityError, match="reduction must be a finite, nonzero"):
        from_urdf(_write(tmp_path, _with_transmission(body)))


def test_two_transmissions_on_one_joint_are_refused(tmp_path):
    first = _J1_TRANSMISSION.format(thermal="")
    second = first.replace('"j1_trans"', '"j1_again"')
    with pytest.raises(JaxterityError, match="both drive joint 'j1'"):
        from_urdf(_write(tmp_path, _with_transmission(first + second)))
