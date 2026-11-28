# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Generate MuJoCo MJCF from a Jaxterity ``Joint``/``Link`` tree.

MJX (MuJoCo's JAX physics) is Jaxterity's dynamics backend (ADR-016). MuJoCo
parses MJCF strings directly — no Gazebo/``sdformat`` dependency — so
``Robot.to_diagram`` lowers the kinematic tree to MJCF here, then ``mjx.put_model``
turns it into a differentiable JAX model.

Scope: kinematic trees with revolute / continuous / prismatic / fixed
joints, optionally on a single floating base (one ``FLOATING`` joint → a MuJoCo
``<freejoint>``). Planar joints and multi-root models raise a clear error.

Import goes the other way: ``from_mjcf(path)`` for a file you trust, and
``from_mjcf_bytes`` for one someone else uploaded, which reads only the upload's
own files and bounds what it reads (:mod:`jaxterity.robot.upload`).
"""

from __future__ import annotations

import posixpath
import warnings
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Mapping

import jax.numpy as jnp
import numpy as np

from ..errors import JaxterityError
from .frame import Frame, FramedQuantity, Position, Transform
from .structure import CollisionGeom, Joint, JointLimits, JointType, Link
from .upload import UploadError, UploadLimits, _place, _Upload

if TYPE_CHECKING:
    from .robot import Robot

_MJ_JOINT = {
    JointType.REVOLUTE: "hinge",
    JointType.CONTINUOUS: "hinge",
    JointType.PRISMATIC: "slide",
}


def _fmt(vec) -> str:
    return " ".join(repr(float(x)) for x in np.asarray(vec).ravel())


def _matrix_to_quat(rot) -> np.ndarray:
    """A 3x3 rotation matrix to a MuJoCo ``(w, x, y, z)`` quaternion.

    Inverse of :func:`_quat_to_matrix` (Shepperd's method — numerically stable
    across all rotations). Used to carry a joint's origin rotation onto the MJCF
    ``<body quat=...>`` so the joint frame (and thus its axis) is oriented
    correctly; dropping it silently flattens every joint onto the parent frame.
    """
    m = np.asarray(rot, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w, x, y, z = (
            0.25 * s,
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (
            (m[2, 1] - m[1, 2]) / s,
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
        )
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (
            (m[0, 2] - m[2, 0]) / s,
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
        )
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (
            (m[1, 0] - m[0, 1]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
        )
    return np.array([w, x, y, z])


def _inertial_xml(link: Link) -> str:
    com = np.asarray(link.com).ravel()
    inertia = np.asarray(link.inertia)
    mass = float(link.mass)
    # MuJoCo requires a positive mass and positive inertia eigenvalues. Frame-only
    # links (common in real URDFs, e.g. a gripper TCP frame) carry zero inertia;
    # floor them to a tiny valid value. Real links (already positive-definite) are
    # untouched. A welded frame link's tiny inertia does not affect the dynamics.
    if mass <= 1e-9 or float(np.min(np.linalg.eigvalsh(inertia))) <= 1e-12:
        mass = max(mass, 1e-9)
        inertia = np.eye(3) * 1e-9
    full = [
        inertia[0, 0],
        inertia[1, 1],
        inertia[2, 2],
        inertia[0, 1],
        inertia[0, 2],
        inertia[1, 2],
    ]
    return f'<inertial pos="{_fmt(com)}" mass="{mass!r}" fullinertia="{_fmt(full)}"/>'


def _collision_geoms(link: Link) -> tuple[CollisionGeom, ...]:
    """The link's lowerable collision primitives (empty for opaque handles).

    URDF import stores mesh filename strings in ``Link.collision``; those stay
    opaque (inertials drive the dynamics). Only a tuple/list of
    :class:`~jaxterity.robot.CollisionGeom` is lowered to MJCF ``<geom>``
    elements.
    """
    collision = link.collision
    if isinstance(collision, (tuple, list)) and all(
        isinstance(g, CollisionGeom) for g in collision
    ):
        return tuple(collision)
    return ()


def _geom_xml(geom: CollisionGeom, pad: str) -> str:
    """Emit one MuJoCo ``<geom>`` for a :class:`CollisionGeom`."""
    attrs = [f'type="{geom.kind}"', f'size="{_fmt(geom.size)}"']
    if geom.name is not None:
        attrs.insert(0, f'name="{geom.name}"')
    if any(abs(v) > 0.0 for v in geom.pos):
        attrs.append(f'pos="{_fmt(geom.pos)}"')
    if geom.quat is not None:
        attrs.append(f'quat="{_fmt(geom.quat)}"')
    if geom.friction is not None:
        attrs.append(f'friction="{_fmt(geom.friction)}"')
    # The geom is collision-only: density 0 would zero its mass anyway, but
    # explicit <inertial> elements already own the mass properties, so MuJoCo
    # ignores geom densities here. condim 3 (the default) gives regularized
    # sliding friction, which is what foot–ground contact needs.
    return f"{pad}<geom {' '.join(attrs)}/>"


def _body_xml(
    link: Link,
    joint: Joint | None,
    links: dict[str, Link],
    children: dict[str, list[Joint]],
    indent: int,
    freejoint: Joint | None = None,
) -> str:
    """Recursively emit the MJCF ``<body>`` for ``link`` (entered via ``joint``).

    ``freejoint`` (set only on a floating base) makes the body a free 6-DOF body
    via ``<freejoint>`` instead of a fixed attachment to the world.
    """
    pad = "  " * indent
    pos = _fmt(np.asarray(joint.origin.translation)) if joint is not None else "0 0 0"
    # Carry the joint origin's rotation onto the body frame so the joint axis is
    # oriented correctly. Without this every joint frame collapses onto its
    # parent's, so a real multi-axis arm (whose URDF expresses each axis in a
    # rotated joint frame) ends up with all axes parallel — and an arm with all
    # axes along gravity cannot move (a silent, golden-hiding failure).
    quat_attr = ""
    if joint is not None:
        quat = _matrix_to_quat(np.asarray(joint.origin.rotation))
        if not np.allclose(quat, [1.0, 0.0, 0.0, 0.0]):
            quat_attr = f' quat="{_fmt(quat)}"'
    lines = [f'{pad}<body name="{link.name}" pos="{pos}"{quat_attr}>']

    if freejoint is not None:
        # A floating base: 6 DOF (3 translation + 3 rotation) to the world.
        lines.append(f'{pad}  <freejoint name="{freejoint.name}"/>')

    if joint is not None and joint.joint_type is not JointType.FIXED:
        mj_type = _MJ_JOINT.get(joint.joint_type)
        if mj_type is None:
            raise JaxterityError(
                f"Joint {joint.name!r} has type {joint.joint_type.value!r}, which "
                "is not supported by the MJCF backend yet (planar joints are future "
                "work). Use revolute/continuous/prismatic/fixed, or FLOATING for a "
                "free base."
            )
        axis = _fmt(np.asarray(joint.axis.value.xyz))
        limited = "true" if joint.joint_type is not JointType.CONTINUOUS else "false"
        rng = (
            f' range="{joint.limits.lower!r} {joint.limits.upper!r}"'
            if joint.joint_type is not JointType.CONTINUOUS
            else ""
        )
        lines.append(
            f'{pad}  <joint name="{joint.name}" type="{mj_type}" axis="{axis}" '
            f'pos="0 0 0" limited="{limited}"{rng} '
            f'damping="{float(joint.damping)!r}" '
            f'frictionloss="{float(joint.friction)!r}" '
            f'armature="{float(joint.armature)!r}"/>'
        )

    lines.append(f"{pad}  {_inertial_xml(link)}")
    for geom in _collision_geoms(link):
        lines.append(_geom_xml(geom, pad + "  "))

    for child_joint in children.get(link.name, []):
        lines.append(
            _body_xml(
                links[child_joint.child_link],
                child_joint,
                links,
                children,
                indent + 1,
            )
        )
    lines.append(f"{pad}</body>")
    return "\n".join(lines)


def to_mjcf(
    links: dict[str, Link],
    joints: dict[str, Joint],
    *,
    name: str = "robot",
    gravity: float = 9.81,
    ground_plane: bool = False,
) -> str:
    """Lower a fixed-base ``Joint``/``Link`` tree to an MJCF string.

    Args
    ----
    links : dict[str, Link]
        Links by name.
    joints : dict[str, Joint]
        Joints by name (each names its parent and child link).
    name : str
        Model name.
    gravity : float
        Gravitational acceleration magnitude (m/s²); applied along -z.
    ground_plane : bool
        Emit an infinite ``<geom name="floor" type="plane">`` at ``z = 0``
        (world frame). Links carrying :class:`CollisionGeom` entries then make
        contact with it — the foot–ground case. Default False (the
        historical geometry-free model; the handle-stable choice).

    Returns
    -------
    str
        An MJCF document parseable by ``mujoco.MjModel.from_xml_string``.

    Raises
    ------
    JaxterityError
        If the tree has no unique root link, or uses an unsupported joint type.

    Notes
    -----
    A single :class:`~jaxterity.robot.JointType.FLOATING` joint (parent
    ``"world"``, child = the root link) makes the model floating-base: the root
    body gets a ``<freejoint>`` (6 DOF, ``nq = nv + 1`` per free joint — a unit
    quaternion). The articulation tree below it is unchanged.
    """
    # A FLOATING joint attaches the root link to the world (parent "world"); it
    # is not part of the articulation adjacency.
    floating = {
        j.child_link: j for j in joints.values() if j.joint_type is JointType.FLOATING
    }
    if len(floating) > 1:
        raise JaxterityError(
            f"At most one floating base is supported, found {sorted(floating)}."
        )

    children: dict[str, list[Joint]] = {}
    child_links = set()
    for joint in joints.values():
        if joint.joint_type is JointType.FLOATING:
            continue
        children.setdefault(joint.parent_link, []).append(joint)
        child_links.add(joint.child_link)

    roots = [name_ for name_ in links if name_ not in child_links]
    if len(roots) != 1:
        raise JaxterityError(
            f"Expected exactly one root link (a link that is no joint's child), "
            f"found {roots}. Trees must have a single root (the floating base, if "
            "any). Multi-root models are future work."
        )
    if floating and roots[0] not in floating:
        raise JaxterityError(
            f"The floating joint's child {sorted(floating)} must be the root link "
            f"{roots[0]!r}; floating a non-root link is not supported."
        )

    body = _body_xml(
        links[roots[0]],
        None,
        links,
        children,
        indent=3,
        freejoint=floating.get(roots[0]),
    )
    # MuJoCo plane size: two zeros = infinite extent; the third is a render
    # half-thickness only (no dynamics effect).
    floor = '      <geom name="floor" type="plane" size="0 0 0.01"/>\n'
    worldbody = f"{floor if ground_plane else ''}{body}"
    return (
        f'<mujoco model="{name}">\n'
        # MuJoCo defaults to angle="degree"; Jaxterity is SI/radian everywhere
        # (ADR-006), so joint ranges and any rpy must be read as radians.
        f'  <compiler angle="radian"/>\n'
        f'  <option gravity="0 0 {-abs(gravity)!r}"/>\n'
        f"  <worldbody>\n{worldbody}\n  </worldbody>\n"
        f"</mujoco>\n"
    )


class MjcfWarning(UserWarning):
    """An unsupported or lossy MJCF feature was encountered during import."""


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """MuJoCo (w, x, y, z) quaternion to a 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def from_mjcf(path) -> "Robot":
    """Parse an MJCF file into a :class:`~jaxterity.robot.Robot`.

    Uses MuJoCo to parse the MJCF (no Gazebo), then reads its kinematic tree:
    each body becomes a :class:`~jaxterity.robot.Link` (mass, COM, inertia tensor
    reconstructed from MuJoCo's principal-frame representation) and each joint a
    :class:`~jaxterity.robot.Joint`. Bodies welded to a parent (no joint) become
    ``FIXED`` joints. ``free``/``ball`` joints raise :class:`MjcfWarning` and are
    skipped.

    Args
    ----
    path : str | pathlib.Path
        Path to the ``.xml`` / ``.mjcf`` model.

    Returns
    -------
    Robot
        An uncalibrated robot.

    Units / Frame
    -------------
    MuJoCo is SI; angles are read as radians (the model's own ``compiler``
    setting governs parsing). Inertia is returned as a full 3x3 tensor in the
    link body frame.
    """
    import mujoco

    return _robot_from_model(mujoco.MjModel.from_xml_path(str(path)), str(path))


def _robot_from_model(m, source: str) -> "Robot":
    """Read a compiled ``MjModel``'s kinematic tree into a ``Robot``."""
    import mujoco

    from .robot import Robot

    mj_type = {
        int(mujoco.mjtJoint.mjJNT_HINGE): None,  # REVOLUTE/CONTINUOUS by jnt_limited
        int(mujoco.mjtJoint.mjJNT_SLIDE): JointType.PRISMATIC,
    }

    links: list[Link] = []
    joints: list[Joint] = []
    for b in range(1, m.nbody):  # skip body 0 (world)
        name = m.body(b).name or f"body{b}"
        R = _quat_to_matrix(m.body_iquat[b])
        inertia = R @ np.diag(np.asarray(m.body_inertia[b])) @ R.T
        links.append(
            Link(
                name=name,
                body_frame=Frame(name),
                mass=jnp.asarray(float(m.body_mass[b])),
                com=jnp.asarray(np.asarray(m.body_ipos[b])),
                inertia=jnp.asarray(inertia),
            )
        )
        parent = m.body(int(m.body_parentid[b])).name or "world"
        if parent == "world":
            continue  # root link: welded to the world (fixed base), no joint

        origin = Transform(
            rotation=jnp.asarray(_quat_to_matrix(m.body_quat[b])),
            translation=jnp.asarray(np.asarray(m.body_pos[b])),
            source=Frame(name),
            target=Frame(parent),
        )
        if int(m.body_jntnum[b]) == 0:
            joints.append(_fixed_joint(f"{parent}_to_{name}", parent, name, origin))
            continue
        for k in range(int(m.body_jntnum[b])):
            j = int(m.body_jntadr[b]) + k
            jt = int(m.jnt_type[j])
            mapped = mj_type.get(jt)
            if jt == int(mujoco.mjtJoint.mjJNT_HINGE):
                mapped = (
                    JointType.REVOLUTE
                    if bool(m.jnt_limited[j])
                    else JointType.CONTINUOUS
                )
            if mapped is None:
                warnings.warn(
                    f"MJCF joint {m.joint(j).name!r} has unsupported type "
                    f"(free/ball); skipping it.",
                    MjcfWarning,
                    stacklevel=3,
                )
                continue
            dof = int(m.jnt_dofadr[j])
            lo, hi = (float(v) for v in m.jnt_range[j])
            joints.append(
                Joint(
                    name=m.joint(j).name or f"joint{j}",
                    joint_type=mapped,
                    parent_link=parent,
                    child_link=name,
                    axis=FramedQuantity(
                        Position(jnp.asarray(np.asarray(m.jnt_axis[j]))), Frame(parent)
                    ),
                    limits=JointLimits(lower=lo, upper=hi, effort=0.0, velocity=0.0),
                    origin=origin,
                    damping=jnp.asarray(float(m.dof_damping[dof])),
                    friction=jnp.asarray(float(m.dof_frictionloss[dof])),
                    armature=jnp.asarray(float(m.dof_armature[dof])),
                )
            )
    return Robot(
        links=tuple(links),
        joints=tuple(joints),
        name=m.names.split(b"\x00")[0].decode() or "robot",
        source=source,
        transmissions=(),  # MJCF has no URDF transmissions
    )


#: Elements an upload may not carry: a MuJoCo plugin runs compiled code, and an
#: attached sub-model is a second model resolved outside this guard.
_REFUSED_ELEMENTS = ("extension", "plugin", "model", "attach")
_DIR_ATTRIBUTES = ("meshdir", "texturedir", "assetdir")


def from_mjcf_bytes(
    data: bytes,
    members: Mapping[str, bytes] | None = None,
    *,
    filename: str = "model.xml",
    limits: UploadLimits | None = None,
) -> "Robot":
    """Parse an uploaded MJCF's bytes (and its upload's files) into a ``Robot``.

    The form of :func:`from_mjcf` for a file someone else uploaded: it reads the
    given bytes and ``members`` and nothing else. Every ``<include>`` must name
    a member and is put in place before MuJoCo sees the model; ``meshdir`` /
    ``texturedir`` / ``assetdir`` and every asset ``file`` must stay inside the
    upload, and each file is handed to MuJoCo from ``members`` under its path in
    the upload, so MuJoCo opens nothing on disk. DTD entities, MuJoCo plugins
    and attached sub-models are refused, and the upload is bounded (size,
    members, elements, depth). A mesh whose file is not a member stays an opaque
    handle: its asset and the geoms and sites drawing it are left out, with an
    :class:`MjcfWarning`, unless a body's inertia would come from such a geom.
    With every file present the robot is the one :func:`from_mjcf` builds from
    the same files on disk, with ``source`` set to ``"upload:<filename>"``.

    Args
    ----
    data : bytes
        The main MJCF file's bytes.
    members : Mapping[str, bytes] | None
        The upload's other files by their path inside it: included MJCF files,
        meshes, textures (e.g. from :func:`~jaxterity.robot.read_archive`).
    filename : str
        The main file's path inside the upload. Includes and asset directories
        resolve from its directory, as MuJoCo resolves them from the model's.
    limits : UploadLimits | None
        The bounds (default :class:`~jaxterity.robot.UploadLimits`).

    Returns
    -------
    Robot
        An uncalibrated robot, as :func:`from_mjcf` returns.

    Raises
    ------
    UploadError
        With a ``reason`` and a ``place`` (``file:line <element ...>``):
        ``"outside-upload"``, ``"not-in-upload"``, ``"repeated-include"``,
        ``"entity-declaration"``, ``"external-entity"``, ``"not-well-formed"``,
        ``"not-a-model"``, ``"unsupported-element"``,
        ``"mesh-needed-for-inertia"``, ``"mujoco-refused"`` (MuJoCo's own
        compiler message), or a bound.

    Units / Frame
    -------------
    As :func:`from_mjcf`: SI, angles per the model's ``compiler``; inertia as a
    full 3x3 tensor in the link body frame.

    Examples
    --------
    >>> xml = b'''<mujoco model="pendulum"><worldbody><body name="base">
    ...   <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
    ...   <body name="bob"><joint name="pivot" type="hinge" axis="0 1 0"/>
    ...     <inertial pos="0 0 -0.5" mass="1" diaginertia="0.1 0.1 0.1"/>
    ...   </body></body></worldbody></mujoco>'''
    >>> robot = from_mjcf_bytes(xml)
    >>> [j.name for j in robot.joints]
    ['pivot']
    """
    import mujoco

    upload = _Upload(data, members, filename, limits)
    root, places = upload.parse(upload.data, upload.main)
    model_dir = posixpath.dirname(upload.main)
    if root.tag != "mujoco":
        raise UploadError(
            "not-a-model",
            places.get(id(root), upload.main),
            f"expected an MJCF <mujoco> root element, got <{root.tag}>.",
        )
    _put_includes_in_place(root, places, upload, model_dir)
    upload.check_depth(root, upload.main)
    for el in root.iter():
        if el.tag in _REFUSED_ELEMENTS:
            raise UploadError(
                "unsupported-element",
                _place(places.get(id(el), upload.main), el),
                f"<{el.tag}> is not read from an upload: a MuJoCo plugin runs "
                "compiled code and an attached model is resolved outside the upload.",
            )
    assets, opaque = _confine_assets(root, places, upload, model_dir)
    try:
        model = mujoco.MjModel.from_xml_string(
            ET.tostring(root, encoding="unicode"), assets=assets
        )
    except ValueError as exc:
        raise UploadError("mujoco-refused", upload.main, str(exc).strip()) from None
    for mesh, ref in opaque:
        warnings.warn(
            f"MJCF mesh {mesh!r} ({ref!r}) is not in the upload: kept as an opaque "
            "handle, not loaded; the geoms and sites drawing it are left out.",
            MjcfWarning,
            stacklevel=2,
        )
    return _robot_from_model(model, f"upload:{upload.main}")


def _put_includes_in_place(
    root: ET.Element, places: dict[int, str], upload: _Upload, model_dir: str
) -> None:
    """Replace each ``<include>`` by its member's children, as MuJoCo does."""
    included: set[str] = set()
    while True:
        includes = list(root.iter("include"))
        if not includes:
            return
        parents = {id(child): parent for parent in root.iter() for child in parent}
        for inc in includes:
            place = _place(places.get(id(inc), upload.main), inc, "file")
            ref = inc.get("file")
            if ref is None:
                raise UploadError(
                    "not-in-upload", place, "an <include> without a file."
                )
            key = upload.resolve(model_dir, ref, place)
            if key in included:
                raise UploadError(
                    "repeated-include", place, f"{key!r} is already included."
                )
            if key not in upload.members:
                raise UploadError(
                    "not-in-upload",
                    place,
                    f"{key!r} is not one of the upload's "
                    "files. Fix: upload the included file with the model.",
                )
            included.add(key)
            sub, sub_places = upload.parse(upload.members[key], key)
            if sub.tag != "mujoco":
                raise UploadError(
                    "not-a-model",
                    sub_places.get(id(sub), key),
                    f"an included file's root is <mujoco>, not <{sub.tag}>.",
                )
            places.update(sub_places)
            parent = parents[id(inc)]
            at = list(parent).index(inc)
            parent.remove(inc)
            for offset, child in enumerate(list(sub)):
                parent.insert(at + offset, child)


def _confine_assets(
    root: ET.Element, places: dict[int, str], upload: _Upload, model_dir: str
) -> tuple[dict[str, bytes], list[tuple[str, str]]]:
    """Point every asset file at its member, or drop an absent mesh; the files.

    Returns the files MuJoCo is handed (``{member path: bytes}``) and the meshes
    kept as opaque handles (``(name, file)``). The directory attributes are
    resolved here and removed, so MuJoCo combines no path of its own.
    """
    dirs: dict[str, str | None] = dict.fromkeys(_DIR_ATTRIBUTES)
    strip = False
    inertia_from_geom = "auto"
    for compiler in root.iter("compiler"):
        where = places.get(id(compiler), upload.main)
        for attr in _DIR_ATTRIBUTES:
            if attr in compiler.attrib:
                value = compiler.attrib[attr]
                upload.resolve(model_dir, value or ".", _place(where, compiler, attr))
                dirs[attr] = value
        if "strippath" in compiler.attrib:
            strip = compiler.attrib["strippath"] == "true"
        inertia_from_geom = compiler.attrib.get("inertiafromgeom", inertia_from_geom)
    mesh_dir = dirs["meshdir"] if dirs["meshdir"] is not None else dirs["assetdir"]
    texture_dir = (
        dirs["texturedir"] if dirs["texturedir"] is not None else dirs["assetdir"]
    )
    parents = {id(child): parent for parent in root.iter() for child in parent}
    assets: dict[str, bytes] = {}
    absent: dict[str, str] = {}
    for el in list(root.iter()):
        for attr in [a for a in el.attrib if a.startswith("file")]:
            ref = el.attrib[attr]
            place = _place(places.get(id(el), upload.main), el, attr)
            folder = posixpath.join(
                model_dir, (texture_dir if el.tag == "texture" else mesh_dir) or ""
            )
            # As written, from its directory, whether or not strippath drops it.
            key = upload.resolve(folder, ref, place)
            if strip:
                key = upload.resolve(
                    folder, posixpath.basename(ref.replace("\\", "/")), place
                )
            if key in upload.members:
                el.set(attr, key)
                assets[key] = upload.members[key]
                continue
            parent = parents.get(id(el))
            if el.tag == "mesh" and parent is not None and parent.tag == "asset":
                stem = posixpath.splitext(posixpath.basename(ref.replace("\\", "/")))
                absent[el.get("name") or stem[0]] = ref
                parent.remove(el)
                continue
            raise UploadError(
                "not-in-upload",
                place,
                f"{key!r} is not one of the upload's files. "
                "Fix: upload it with the model.",
            )
    for compiler in root.iter("compiler"):
        for attr in (*_DIR_ATTRIBUTES, "strippath"):
            compiler.attrib.pop(attr, None)
    if absent:
        _leave_out_absent_meshes(root, places, upload, absent, inertia_from_geom)
    return assets, sorted(absent.items())


def _leave_out_absent_meshes(
    root: ET.Element,
    places: dict[int, str],
    upload: _Upload,
    absent: dict[str, str],
    inertia_from_geom: str,
) -> None:
    """Remove the geoms and sites that draw an absent mesh, or refuse."""
    parents = {id(child): parent for parent in root.iter() for child in parent}
    for el in list(root.iter()):
        if el.get("mesh") not in absent:
            continue
        place = _place(places.get(id(el), upload.main), el, "mesh")
        parent = parents[id(el)]
        if el.tag not in ("geom", "site") or parent.tag == "default":
            raise UploadError(
                "not-in-upload",
                place,
                f"mesh {el.get('mesh')!r} is not in the "
                f"upload and <{el.tag}> cannot be left out without it. Fix: upload "
                "the mesh file.",
            )
        if el.tag == "geom":
            body = parent
            while body.tag not in ("body", "worldbody"):
                body = parents[id(body)]
            if inertia_from_geom == "true" or (
                inertia_from_geom == "auto"
                and body.tag == "body"
                and body.find("inertial") is None
            ):
                raise UploadError(
                    "mesh-needed-for-inertia",
                    place,
                    f"mesh "
                    f"{el.get('mesh')!r} is not in the upload and its body's "
                    "inertia is computed from this geom. Fix: upload the mesh, or "
                    "give the body an <inertial>.",
                )
        parent.remove(el)


def _fixed_joint(name: str, parent: str, child: str, origin: Transform) -> Joint:
    return Joint(
        name=name,
        joint_type=JointType.FIXED,
        parent_link=parent,
        child_link=child,
        axis=FramedQuantity(Position(jnp.array([0.0, 0.0, 1.0])), Frame(parent)),
        limits=JointLimits(lower=0.0, upper=0.0, effort=0.0, velocity=0.0),
        origin=origin,
        damping=jnp.asarray(0.0),
        friction=jnp.asarray(0.0),
        armature=jnp.asarray(0.0),
    )


__all__ = ["to_mjcf", "from_mjcf", "from_mjcf_bytes", "MjcfWarning"]
