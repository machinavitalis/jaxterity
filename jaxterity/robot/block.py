# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A robot as one block a diagram, and a diagram document, can hold.

This module owns :class:`RobotBlock`, the robot's MJX forward dynamics as a
Jaxonomy ``LeafSystem`` with the ports a canvas wires: the joint commands in
(``tau``, one generalised force per degree of freedom), the joint positions
(``q``) and velocities (``qd``) out. Its parameters are the robot's
identifiable ones (link mass, COM and principal inertia; joint damping,
friction and armature), each a Jaxonomy dynamic parameter.

For a model format, :data:`KINDS` names the block: the kind
``"jaxterity.Robot"`` maps to :func:`robot_kind`, a builder in code that a
loader looks up by that name. A document never names a module or a class.
Its node holds only literals: the robot file's ``format`` and ``filename``,
an ``asset`` reference the loader's own ``resolve`` turns into the upload's
bytes, which are read by :func:`~jaxterity.robot.from_urdf_bytes` /
:func:`~jaxterity.robot.from_mjcf_bytes`, and the ``parameter_names`` and
``parameter_values``, ``q0`` and ``qd0`` to apply.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping

import numpy as np

from ..errors import JaxterityError
from ._system import _RobotSystem
from .mjcf import from_mjcf_bytes
from .robot import Robot
from .upload import UploadLimits
from .urdf import from_urdf_bytes

#: The kind a model format names a robot block by.
ROBOT_KIND = "jaxterity.Robot"


class RobotBlock(_RobotSystem):
    """A robot's MJX dynamics as one block: ``tau`` in, ``q`` and ``qd`` out.

    Args
    ----
    robot : Robot
        The robot, calibrated or not; its current parameters are the block's
        defaults.
    q0, qd0 : array-like | None
        Initial joint positions (rad on a hinge, m on a slide; length ``nq``)
        and velocities (length ``nv``). Default: MuJoCo's reference pose, at
        rest.
    name : str | None
        The block's name (default the robot's).

    Ports
    -----
    Input 0, ``tau``: the generalised force per degree of freedom (length
    ``nv``; N·m on a hinge, N on a slide), applied as MuJoCo's
    ``qfrc_applied``. Output 0, ``q`` (length ``nq``), and output 1, ``qd``
    (length ``nv``): read from the state, with no feedthrough from ``tau``.

    Parameters and state
    --------------------
    Dynamic parameters ``<link>.mass`` (kg), ``<link>.com`` (m, in the body
    frame), ``<link>.inertia_diag`` (kg·m², principal moments) and, per moving
    joint, ``<joint>.damping``, ``<joint>.friction``, ``<joint>.armature``.
    Every moving joint keeps a dry-friction row, so a friction given as a
    parameter acts on a joint its file gives none, and a new fit's values run
    the program compiled before them. The constants MuJoCo derives from the
    masses, inertias and armatures (each joint's and body's inverse weight at
    the reference pose, which set how soft a limit, friction or contact row
    is) are computed in the program from the dynamic values, so a mass, COM,
    inertia or armature given as a parameter moves the block as the robot built
    with it does. Continuous state ``[q, qd]``.

    Examples
    --------
    >>> from jaxterity import zoo
    >>> block = RobotBlock(zoo.load("so100"))
    >>> [p.name for p in block.input_ports], [p.name for p in block.output_ports]
    (['tau'], ['q', 'qd'])
    """

    def __init__(
        self,
        robot: Robot,
        q0=None,
        qd0=None,
        *,
        name: str | None = None,
        ui_id: str | None = None,
    ):
        super().__init__(
            robot,
            q0=q0,
            qd0=qd0,
            actuation=True,
            split_outputs=True,
            friction_rows=True,
            derived_constants=True,
            name=name,
            ui_id=ui_id,
        )
        self.robot = robot


def robot_from_upload(
    members: Mapping[str, bytes],
    *,
    format: str,
    filename: str,
    limits: UploadLimits | None = None,
) -> Robot:
    """Read a robot from an upload's files by its format, with the bytes forms.

    Args
    ----
    members : Mapping[str, bytes]
        The upload's files by their path inside it, the robot file among them.
    format : str
        ``"urdf"`` or ``"mjcf"``.
    filename : str
        The robot file's path inside the upload.
    limits : UploadLimits | None
        The bounds (default :class:`~jaxterity.robot.UploadLimits`).

    Returns
    -------
    Robot
        The robot, read from ``members`` alone.

    Raises
    ------
    JaxterityError
        If ``format`` is neither, or ``filename`` is not one of ``members``;
        :class:`~jaxterity.robot.UploadError` if the upload is refused.
    """
    if filename not in members:
        raise JaxterityError(
            f"robot_from_upload: {filename!r} is not one of the upload's files "
            f"({sorted(members)[:8]}). Fix: name the robot file by its path inside "
            "the upload."
        )
    reader = {"urdf": from_urdf_bytes, "mjcf": from_mjcf_bytes}.get(format)
    if reader is None:
        raise JaxterityError(
            f"robot_from_upload: format {format!r} is neither 'urdf' nor 'mjcf'."
        )
    return reader(members[filename], members, filename=filename, limits=limits)


def _parameter_values(names: Any, values: Any) -> dict[str, Any]:
    """The node's ``parameter_names`` and ``parameter_values``, paired.

    Two literal lists, so a document holds no object: the names in the
    :meth:`Robot.with_parameters` convention, each value a finite number or a
    list of finite numbers.
    """
    if names is None and values is None:
        return {}
    names = [] if names is None else list(names)
    values = [] if values is None else list(values)
    if len(names) != len(values):
        raise JaxterityError(
            f"robot block: {len(names)} parameter_names but {len(values)} "
            "parameter_values; give one value per name."
        )
    out: dict[str, Any] = {}
    for key, value in zip(names, values):
        if not isinstance(key, str):
            raise JaxterityError(
                f"robot block: parameter name {key!r} is not a string; names are "
                "'<link or joint>.<field>'."
            )
        try:
            arr = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            arr = np.asarray(np.nan)
        if not np.all(np.isfinite(arr)):
            raise JaxterityError(
                f"robot block: parameter {key!r} is {value!r}; a finite number "
                "or a list of finite numbers is required."
            )
        out[key] = arr
    return out


def robot_kind(
    resolve: Callable[[str], Mapping[str, bytes]],
    *,
    limits: UploadLimits | None = None,
) -> Callable[..., RobotBlock]:
    """The builder a model loader calls for a ``jaxterity.Robot`` node.

    The loader supplies ``resolve``, which turns the node's ``asset`` (a
    reference such as a content hash, never a path the document chooses) into
    the upload's files from the loader's own store. The builder reads the
    robot from those files with the bytes forms, applies the node's parameter
    values, and returns the :class:`RobotBlock`.

    Args
    ----
    resolve : Callable[[str], Mapping[str, bytes]]
        ``asset -> {path inside the upload: bytes}``.
    limits : UploadLimits | None
        The bounds the upload is read within.

    Returns
    -------
    Callable[..., RobotBlock]
        ``build(*, asset, format, filename, parameter_names=None,
        parameter_values=None, q0=None, qd0=None, name=None, ui_id=None)``, every
        argument a literal: ``parameter_names`` are ``"<link or joint>.<field>"``
        as :meth:`Robot.with_parameters` takes them, ``parameter_values`` one
        number (or list of numbers) for each. This is the call a model loader
        makes for a kind its caller supplies: keyword arguments only, the
        node's ``name`` and ``ui_id`` and its parameters as parsed literals.

    Raises
    ------
    JaxterityError
        From ``build``: an unknown argument, names and values of different
        lengths, a value that is not a finite number or list of numbers, or a
        parameter the robot does not have.

    Examples
    --------
    >>> from importlib.resources import files
    >>> urdf = (files("jaxterity.zoo.so100") / "so101.urdf").read_bytes()
    >>> build = robot_kind(lambda asset: {"so101.urdf": urdf})
    >>> block = build(asset="sha256:...", format="urdf", filename="so101.urdf",
    ...               parameter_names=["shoulder_pan.damping"],
    ...               parameter_values=[0.415])
    >>> float(block.robot.joint_map["shoulder_pan"].damping)
    0.415
    """

    def build(
        *,
        asset: str,
        format: str,
        filename: str,
        parameter_names: Any = None,
        parameter_values: Any = None,
        q0=None,
        qd0=None,
        name: str | None = None,
        ui_id: str | None = None,
        **unknown: Any,
    ) -> RobotBlock:
        if unknown:
            raise JaxterityError(
                f"robot block: unknown argument(s) {sorted(unknown)}; a "
                f"{ROBOT_KIND} node takes {[p.name for p in KINDS[ROBOT_KIND].params]}."
            )
        robot = robot_from_upload(
            resolve(asset), format=format, filename=filename, limits=limits
        )
        values = _parameter_values(parameter_names, parameter_values)
        if values:
            robot = robot.with_parameters(values)
        return RobotBlock(
            robot,
            q0=None if q0 is None else np.asarray(q0, dtype=float),
            qd0=None if qd0 is None else np.asarray(qd0, dtype=float),
            name=name,
            ui_id=ui_id,
        )

    return build


@dataclasses.dataclass(frozen=True)
class KindParameter:
    """One parameter of a model-format kind, as a block table lists it."""

    name: str
    type: str
    required: bool
    doc: str
    choices: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class BlockKind:
    """A model-format kind this package defines: what a block table needs.

    ``factory(resolve, limits=None)`` gives the builder for one loader (see
    :func:`robot_kind`). ``inputs`` / ``outputs`` are the port names in order;
    their widths are the robot's (``nv`` in; ``nq`` and ``nv`` out), known
    once its file is read.
    """

    name: str
    doc: str
    params: tuple[KindParameter, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    factory: Callable[..., Callable[..., Any]]


#: The model-format kinds this package defines, by name. A loader looks a node's
#: kind up here, in code; nothing in a document names a module or class.
KINDS: Mapping[str, BlockKind] = {
    ROBOT_KIND: BlockKind(
        name=ROBOT_KIND,
        doc="A robot's MJX forward dynamics, read from its uploaded URDF or MJCF.",
        params=(
            KindParameter(
                "asset",
                "string",
                True,
                "The upload holding the robot file, by reference.",
            ),
            KindParameter(
                "format", "enum", True, "'urdf' or 'mjcf'.", ("urdf", "mjcf")
            ),
            KindParameter(
                "filename", "string", True, "The robot file's path inside the upload."
            ),
            KindParameter(
                "parameter_names",
                "array",
                False,
                "The parameters to set, as '<link or joint>.<field>' (SI): a "
                "calibration's damping and friction, say.",
            ),
            KindParameter(
                "parameter_values",
                "array",
                False,
                "One number (or list of numbers) for each of parameter_names.",
            ),
            KindParameter(
                "q0", "array", False, "Initial joint positions (rad or m; length nq)."
            ),
            KindParameter(
                "qd0", "array", False, "Initial joint velocities (length nv)."
            ),
        ),
        inputs=("tau",),
        outputs=("q", "qd"),
        factory=robot_kind,
    ),
}


__all__ = [
    "BlockKind",
    "KINDS",
    "KindParameter",
    "ROBOT_KIND",
    "RobotBlock",
    "robot_from_upload",
    "robot_kind",
]
