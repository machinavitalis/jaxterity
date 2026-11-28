# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Robot model abstractions — ``Robot``, ``Joint``, ``Link``, ``Transmission``
(with its ``ActuatorThermal``), ``Frame``, ``FramedQuantity``, and the URDF/MJCF
importers (``from_urdf_bytes`` / ``from_mjcf_bytes`` for a file someone else
uploaded), and ``RobotBlock`` with its model-format kinds (``KINDS``).
"""

from ..parameter import ParameterSpec
from .frame import (
    Frame,
    FramedQuantity,
    Position,
    Transform,
    Twist,
    Wrench,
)
from .implicit import constraint_residual, implicit_qacc
from .mjcf import MjcfWarning, from_mjcf, from_mjcf_bytes, to_mjcf
from .robot import CalibrationState, Robot
from .structure import (
    ActuatorThermal,
    CollisionGeom,
    Joint,
    JointLimits,
    JointType,
    Link,
    Transmission,
)
from .upload import UploadError, UploadLimits, read_archive
from .urdf import UrdfWarning, from_urdf, from_urdf_bytes, to_urdf

__all__ = [
    "Frame",
    "FramedQuantity",
    "Position",
    "Twist",
    "Wrench",
    "Transform",
    "Joint",
    "Link",
    "JointType",
    "JointLimits",
    "CollisionGeom",
    "Transmission",
    "ActuatorThermal",
    "ParameterSpec",
    "Robot",
    "CalibrationState",
    "implicit_qacc",
    "constraint_residual",
    "to_mjcf",
    "from_mjcf",
    "from_mjcf_bytes",
    "MjcfWarning",
    "from_urdf",
    "from_urdf_bytes",
    "to_urdf",
    "UrdfWarning",
    "UploadError",
    "UploadLimits",
    "read_archive",
    "RobotBlock",
    "KINDS",
    "ROBOT_KIND",
    "robot_kind",
    "robot_from_upload",
]


#: Names :mod:`.block` defines, loaded on first use: ``RobotBlock`` is an engine
#: ``LeafSystem``, so importing the package (to load, read or plan a robot) does
#: not import the engine until a robot block is asked for.
_BLOCK_NAMES = frozenset(
    {"KINDS", "ROBOT_KIND", "RobotBlock", "robot_from_upload", "robot_kind"}
)


def __getattr__(name):
    if name in _BLOCK_NAMES:
        from . import block

        return getattr(block, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
