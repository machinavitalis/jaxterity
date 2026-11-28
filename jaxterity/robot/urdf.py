# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""URDF import/export.

``from_urdf`` parses the standard URDF subset Jaxterity needs — links with
inertials, revolute / continuous / prismatic / fixed joints, and
``SimpleTransmission`` elements — into a :class:`~jaxterity.robot.Robot`. URDF is
already SI (metres, radians, kg), so no unit conversion is needed; only the
joint-origin ``rpy`` is converted to a rotation matrix. Unsupported features
(floating/planar joints, other transmission types, gazebo tags) raise a
structured :class:`UrdfWarning` rather than being dropped silently. ``to_urdf``
writes a robot back out (semantic round-trip).

A transmission's ``<actuator>`` may carry a Jaxterity ``<thermal>`` element, the
actuator's lumped heat model in SI units (read into
:class:`~jaxterity.robot.ActuatorThermal`)::

    <actuator name="motor1">
      <mechanicalReduction>1</mechanicalReduction>
      <thermal capacitance="15.0" resistance="4.0" power_gain="6.0"/>
    </actuator>

``capacitance`` is J/K, ``resistance`` K/W and ``power_gain`` W/(N·m)². Other
URDF readers ignore the element.

A small stdlib (``xml.etree``) parser is used deliberately — the subset is
narrow and this keeps URDF import dependency-free (no trimesh/networkx pull-in).
Mesh geometry is kept as an opaque handle (the source filename), not loaded.

``from_urdf_bytes`` is the form for a file someone else uploaded: it takes the
file's bytes, reads nothing from disk, refuses entities and any mesh or texture
``filename`` that leaves the upload, and bounds what it reads
(:mod:`jaxterity.robot.upload`).
"""

from __future__ import annotations

import math
import posixpath
import warnings
import xml.etree.ElementTree as ET
from typing import Mapping

import jax.numpy as jnp
import numpy as np

from ..errors import JaxterityError
from .frame import Frame, FramedQuantity, Position, Transform
from .robot import Robot
from .structure import (
    ActuatorThermal,
    Joint,
    JointLimits,
    JointType,
    Link,
    Transmission,
)
from .upload import UploadError, UploadLimits, _place, _Upload

_URDF_JOINT_TYPE = {
    "revolute": JointType.REVOLUTE,
    "continuous": JointType.CONTINUOUS,
    "prismatic": JointType.PRISMATIC,
    "fixed": JointType.FIXED,
}

#: The transmission type the reader reads (any namespace: ROS 1's
#: ``transmission_interface/`` and ``pr2_mechanism_model/`` alike); ``to_urdf``
#: writes the ``transmission_interface`` form.
_SIMPLE_TRANSMISSION = "SimpleTransmission"
_SIMPLE_TRANSMISSION_TYPE = f"transmission_interface/{_SIMPLE_TRANSMISSION}"

#: The ``<thermal>`` attributes, in :class:`ActuatorThermal` field order.
_THERMAL_ATTRIBUTES = ("capacitance", "resistance", "power_gain")


class UrdfWarning(UserWarning):
    """An unsupported or lossy URDF feature was encountered during import."""


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF roll-pitch-yaw (extrinsic XYZ) to a 3x3 rotation matrix."""
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _matrix_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Inverse of :func:`_rpy_to_matrix` (one valid rpy triple)."""
    rot = np.asarray(rot)
    p = math.atan2(-rot[2, 0], math.hypot(rot[0, 0], rot[1, 0]))
    r = math.atan2(rot[2, 1], rot[2, 2])
    y = math.atan2(rot[1, 0], rot[0, 0])
    return r, p, y


def _floats(text: str | None, default) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=float)
    return np.array([float(v) for v in text.split()], dtype=float)


def _parse_link(elem: ET.Element) -> Link:
    name = elem.get("name")
    if name is None:
        raise JaxterityError("URDF <link> is missing a 'name' attribute.")
    inertial = elem.find("inertial")
    if inertial is None:
        warnings.warn(
            f"URDF link {name!r} has no <inertial>; defaulting to a tiny mass. "
            "Fixed/massless links are fine; a moving link without inertia is a "
            "modelling error.",
            UrdfWarning,
            stacklevel=2,
        )
        mass, com, inertia = 1e-9, np.zeros(3), np.eye(3) * 1e-12
    else:
        origin = inertial.find("origin")
        com = _floats(origin.get("xyz") if origin is not None else None, [0, 0, 0])
        mass_elem = inertial.find("mass")
        assert mass_elem is not None, f"URDF link {name!r} <inertial> missing <mass>"
        mass = float(mass_elem.get("value") or 0.0)
        i = inertial.find("inertia")
        assert i is not None, f"URDF link {name!r} <inertial> missing <inertia>"
        ixx = float(i.get("ixx") or 0.0)
        iyy = float(i.get("iyy") or 0.0)
        izz = float(i.get("izz") or 0.0)
        ixy, ixz, iyz = (
            float(i.get("ixy", 0.0)),
            float(i.get("ixz", 0.0)),
            float(i.get("iyz", 0.0)),
        )
        inertia = np.array(
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float
        )

    def _geom_handle(tag: str):
        node = elem.find(tag)
        if node is None:
            return None
        geom = node.find("geometry")
        mesh = geom.find("mesh") if geom is not None else None
        return mesh.get("filename") if mesh is not None else "primitive"

    return Link(
        name=name,
        body_frame=Frame(name),
        mass=jnp.asarray(mass),
        com=jnp.asarray(com),
        inertia=jnp.asarray(inertia),
        visual=_geom_handle("visual"),
        collision=_geom_handle("collision"),
    )


def _parse_joint(elem: ET.Element) -> Joint | None:
    name = elem.get("name")
    if name is None:
        raise JaxterityError("URDF <joint> is missing a 'name' attribute.")
    urdf_type = elem.get("type")
    jtype = _URDF_JOINT_TYPE.get(urdf_type) if urdf_type is not None else None
    if jtype is None:
        warnings.warn(
            f"URDF joint {name!r} has unsupported type {urdf_type!r} "
            "(floating/planar and others are not yet supported); skipping it.",
            UrdfWarning,
            stacklevel=2,
        )
        return None
    parent_elem = elem.find("parent")
    child_elem = elem.find("child")
    assert parent_elem is not None and child_elem is not None, (
        f"URDF joint {name!r} missing <parent> or <child>"
    )
    parent = parent_elem.get("link")
    child = child_elem.get("link")
    assert parent is not None and child is not None, (
        f"URDF joint {name!r} <parent>/<child> missing 'link' attribute"
    )
    origin = elem.find("origin")
    xyz = _floats(origin.get("xyz") if origin is not None else None, [0, 0, 0])
    rpy = _floats(origin.get("rpy") if origin is not None else None, [0, 0, 0])
    axis_elem = elem.find("axis")
    axis = _floats(axis_elem.get("xyz") if axis_elem is not None else None, [1, 0, 0])
    limit = elem.find("limit")
    limits = JointLimits(
        lower=float(limit.get("lower", -3.141592653589793))
        if limit is not None
        else -3.141592653589793,
        upper=float(limit.get("upper", 3.141592653589793))
        if limit is not None
        else 3.141592653589793,
        effort=float(limit.get("effort", 0.0)) if limit is not None else 0.0,
        velocity=float(limit.get("velocity", 0.0)) if limit is not None else 0.0,
    )
    dynamics = elem.find("dynamics")
    damping = float(dynamics.get("damping", 0.0)) if dynamics is not None else 0.0
    friction = float(dynamics.get("friction", 0.0)) if dynamics is not None else 0.0

    return Joint(
        name=name,
        joint_type=jtype,
        parent_link=parent,
        child_link=child,
        axis=FramedQuantity(Position(jnp.asarray(axis)), Frame(parent)),
        limits=limits,
        origin=Transform(
            rotation=jnp.asarray(_rpy_to_matrix(rpy)),
            translation=jnp.asarray(xyz),
            source=Frame(child),
            target=Frame(parent),
        ),
        damping=jnp.asarray(damping),
        friction=jnp.asarray(friction),
        # URDF has no armature/rotor-inertia element; identifiable, default 0.
        armature=jnp.asarray(0.0),
    )


def _number(text: str | None, what: str) -> float:
    """``text`` as a float; a :class:`JaxterityError` naming ``what`` if it is not."""
    try:
        return float(text if text is not None else "")
    except ValueError:
        raise JaxterityError(
            f"URDF {what} must be a number, got {text!r}. Fix: write it as a "
            "decimal number in SI units."
        ) from None


def _parse_transmission(
    elem: ET.Element, joint_names: frozenset[str]
) -> Transmission | None:
    """A ``SimpleTransmission`` element as a :class:`Transmission`; ``None``
    (with a :class:`UrdfWarning`) for another type or a joint the robot lacks."""
    name = elem.get("name")
    if name is None:
        raise JaxterityError("URDF <transmission> is missing a 'name' attribute.")
    type_elem = elem.find("type")
    kind = (type_elem.text if type_elem is not None else elem.get("type")) or ""
    kind = kind.strip()
    if kind.rsplit("/", 1)[-1] != _SIMPLE_TRANSMISSION:
        warnings.warn(
            f"URDF transmission {name!r} has unsupported type {kind!r} (only "
            f"{_SIMPLE_TRANSMISSION} is read); skipping it.",
            UrdfWarning,
            stacklevel=2,
        )
        return None
    joint_elems, actuator_elems = elem.findall("joint"), elem.findall("actuator")
    if len(joint_elems) != 1 or len(actuator_elems) != 1:
        raise JaxterityError(
            f"URDF {_SIMPLE_TRANSMISSION} {name!r} has {len(joint_elems)} <joint> "
            f"and {len(actuator_elems)} <actuator> elements; it drives one joint "
            "from one actuator. Fix: give it exactly one of each."
        )
    joint, actuator = joint_elems[0].get("name"), actuator_elems[0].get("name")
    if joint is None or actuator is None:
        raise JaxterityError(
            f"URDF transmission {name!r}: its <joint> and <actuator> each need a "
            f"'name' attribute (got joint {joint!r}, actuator {actuator!r})."
        )
    if joint not in joint_names:
        warnings.warn(
            f"URDF transmission {name!r} drives joint {joint!r}, which the robot "
            "does not have (unknown, or skipped as unsupported); skipping it.",
            UrdfWarning,
            stacklevel=2,
        )
        return None
    # ROS 1 puts <mechanicalReduction> in the <actuator>; the older layout puts
    # it in the <transmission>.
    reduction_elem = actuator_elems[0].find("mechanicalReduction")
    if reduction_elem is None:
        reduction_elem = elem.find("mechanicalReduction")
    reduction = (
        1.0
        if reduction_elem is None
        else _number(
            reduction_elem.text, f"transmission {name!r} <mechanicalReduction>"
        )
    )
    thermal_elem = actuator_elems[0].find("thermal")
    thermal = None
    if thermal_elem is not None:
        missing = [a for a in _THERMAL_ATTRIBUTES if thermal_elem.get(a) is None]
        if missing:
            raise JaxterityError(
                f"URDF transmission {name!r}: <thermal> is missing {missing}. It "
                "needs capacitance (J/K), resistance (K/W) and power_gain "
                "(W/(N·m)²). Fix: give all three, or drop the element."
            )
        thermal = ActuatorThermal(
            *(
                _number(thermal_elem.get(a), f"transmission {name!r} <thermal {a}>")
                for a in _THERMAL_ATTRIBUTES
            )
        )
    return Transmission(
        name=name,
        joint=joint,
        actuator=actuator,
        reduction=reduction,
        thermal=thermal,
    )


def from_urdf(path) -> Robot:
    """Parse a URDF file into a :class:`~jaxterity.robot.Robot`.

    Args
    ----
    path : str | pathlib.Path
        Path to the ``.urdf`` file.

    Returns
    -------
    Robot
        An uncalibrated robot, its ``SimpleTransmission`` elements in
        :attr:`~jaxterity.robot.Robot.transmissions`. Joints of unsupported
        type, transmissions of another type (or of a joint the robot lacks) and
        links without inertials raise a :class:`UrdfWarning` (never a silent
        drop).

    Raises
    ------
    JaxterityError
        If the file is not a ``<robot>`` document, a link lacks a name, or a
        ``SimpleTransmission`` is malformed (not one joint and one actuator, a
        ``<thermal>`` without all three attributes, a value that is not a
        number or out of its bound, two transmissions on one joint).

    Units / Frame
    -------------
    URDF is SI (m, rad, kg); values are taken as-is. Joint-origin ``rpy`` is
    converted to a rotation matrix.
    """
    tree = ET.parse(path)
    root = tree.getroot()
    if root.tag != "robot":
        raise JaxterityError(
            f"Expected a URDF <robot> root element, got <{root.tag}> in {path}."
        )
    return _robot_from_root(root, str(path))


def _robot_from_root(root: ET.Element, source: str) -> Robot:
    links = tuple(_parse_link(e) for e in root.findall("link"))
    joints = tuple(
        j for j in (_parse_joint(e) for e in root.findall("joint")) if j is not None
    )
    joint_names = frozenset(j.name for j in joints)
    transmissions: dict[str, Transmission] = {}
    for elem in root.findall("transmission"):
        transmission = _parse_transmission(elem, joint_names)
        if transmission is None:
            continue
        earlier = transmissions.get(transmission.joint)
        if earlier is not None:
            raise JaxterityError(
                f"URDF transmissions {earlier.name!r} and {transmission.name!r} "
                f"both drive joint {transmission.joint!r}. Fix: keep one."
            )
        transmissions[transmission.joint] = transmission
    return Robot(
        links=links,
        joints=joints,
        name=root.get("name", "robot"),
        source=source,
        transmissions=tuple(transmissions.values()),
    )


def from_urdf_bytes(
    data: bytes,
    members: Mapping[str, bytes] | None = None,
    *,
    filename: str = "robot.urdf",
    limits: UploadLimits | None = None,
) -> Robot:
    """Parse an uploaded URDF's bytes into a :class:`~jaxterity.robot.Robot`.

    The form of :func:`from_urdf` for a file someone else uploaded: it reads the
    given bytes and nothing else. A DTD entity (internal or external) is refused,
    the document is bounded in size, element count and depth, and every
    ``filename`` (a mesh or a texture) must stay inside the upload: a relative
    path that does not climb past the upload's root, or a ``package://`` URI
    whose path does not. Meshes are never loaded; each stays an opaque handle
    (its ``filename`` as written) on :attr:`Link.visual` / :attr:`Link.collision`,
    whether or not it is one of ``members``. The robot is the one
    :func:`from_urdf` builds from the same file, with ``source`` set to
    ``"upload:<filename>"``.

    Args
    ----
    data : bytes
        The URDF file's bytes.
    members : Mapping[str, bytes] | None
        The upload's other files by their path inside it (e.g. its meshes, from
        :func:`~jaxterity.robot.read_archive`). Only checked against the bounds:
        URDF import reads no geometry.
    filename : str
        The URDF's path inside the upload; relative mesh paths resolve from its
        directory, and refusals name it.
    limits : UploadLimits | None
        The bounds (default :class:`~jaxterity.robot.UploadLimits`).

    Returns
    -------
    Robot
        An uncalibrated robot, as :func:`from_urdf` returns.

    Raises
    ------
    UploadError
        With a ``reason`` and a ``place`` (``file:line <element ...>``):
        ``"outside-upload"``, ``"entity-declaration"``, ``"external-entity"``,
        ``"not-well-formed"``, ``"not-a-model"``, or a bound.

    Units / Frame
    -------------
    As :func:`from_urdf`: SI, taken as-is; joint-origin ``rpy`` to a rotation.

    Examples
    --------
    >>> from importlib.resources import files
    >>> data = (files("jaxterity.zoo.so100") / "so101.urdf").read_bytes()
    >>> robot = from_urdf_bytes(data, filename="so101.urdf")
    >>> robot.source
    'upload:so101.urdf'
    """
    upload = _Upload(data, members, filename, limits)
    root, places = upload.parse(upload.data, upload.main)
    if root.tag != "robot":
        raise UploadError(
            "not-a-model",
            places.get(id(root), upload.main),
            f"expected a URDF <robot> root element, got <{root.tag}>.",
        )
    base = posixpath.dirname(upload.main)
    for el in root.iter():
        ref = el.get("filename")
        if ref is None:
            continue
        place = _place(places.get(id(el), upload.main), el, "filename")
        if ref.startswith("package://"):
            # A ROS package URI names no file of this machine's; its path must
            # still not climb out of the package.
            upload.resolve("", ref[len("package://") :], place)
        else:
            upload.resolve(base, ref, place)
    return _robot_from_root(root, f"upload:{upload.main}")


def to_urdf(robot: Robot, path) -> None:
    """Write a :class:`~jaxterity.robot.Robot` back out as a URDF file.

    Round-trips semantically: ``from_urdf`` of the output reproduces the robot's
    links, joints, identifiable parameters, and transmissions (each written as
    a ``SimpleTransmission``, with its actuator's ``<thermal>`` when it has one).
    """
    root = ET.Element("robot", name=robot.name)
    for link in robot.links:
        le = ET.SubElement(root, "link", name=link.name)
        inertial = ET.SubElement(le, "inertial")
        ET.SubElement(inertial, "origin", xyz=_fmt(link.com), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=repr(float(link.mass)))
        ix = np.asarray(link.inertia)
        ET.SubElement(
            inertial,
            "inertia",
            ixx=repr(float(ix[0, 0])),
            iyy=repr(float(ix[1, 1])),
            izz=repr(float(ix[2, 2])),
            ixy=repr(float(ix[0, 1])),
            ixz=repr(float(ix[0, 2])),
            iyz=repr(float(ix[1, 2])),
        )
    for joint in robot.joints:
        je = ET.SubElement(
            root, "joint", name=joint.name, type=_urdf_type_name(joint.joint_type)
        )
        ET.SubElement(je, "parent", link=joint.parent_link)
        ET.SubElement(je, "child", link=joint.child_link)
        r, p, y = _matrix_to_rpy(np.asarray(joint.origin.rotation))
        ET.SubElement(
            je,
            "origin",
            xyz=_fmt(joint.origin.translation),
            rpy=f"{r!r} {p!r} {y!r}",
        )
        ET.SubElement(je, "axis", xyz=_fmt(joint.axis.value.xyz))
        ET.SubElement(
            je,
            "limit",
            lower=repr(joint.limits.lower),
            upper=repr(joint.limits.upper),
            effort=repr(joint.limits.effort),
            velocity=repr(joint.limits.velocity),
        )
        ET.SubElement(
            je,
            "dynamics",
            damping=repr(float(joint.damping)),
            friction=repr(float(joint.friction)),
        )
    for transmission in robot.transmissions:
        te = ET.SubElement(root, "transmission", name=transmission.name)
        ET.SubElement(te, "type").text = _SIMPLE_TRANSMISSION_TYPE
        ET.SubElement(te, "joint", name=transmission.joint)
        ae = ET.SubElement(te, "actuator", name=transmission.actuator)
        ET.SubElement(ae, "mechanicalReduction").text = repr(transmission.reduction)
        if transmission.thermal is not None:
            ET.SubElement(
                ae,
                "thermal",
                {
                    a: repr(getattr(transmission.thermal, a))
                    for a in _THERMAL_ATTRIBUTES
                },
            )
    ET.ElementTree(root).write(path, encoding="unicode", xml_declaration=False)


def _fmt(vec) -> str:
    return " ".join(repr(float(x)) for x in np.asarray(vec).ravel())


def _urdf_type_name(jtype: JointType) -> str:
    for name, value in _URDF_JOINT_TYPE.items():
        if value is jtype:
            return name
    raise JaxterityError(f"No URDF name for joint type {jtype!r}.")


__all__ = ["from_urdf", "from_urdf_bytes", "to_urdf", "UrdfWarning"]
