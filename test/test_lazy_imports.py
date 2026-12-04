# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The packages' public names load on first use, and the planner's path does not
import the engine.

``jaxterity.robot``, ``jaxterity.checkup``, ``jaxterity.calibrate`` and
``jaxterity.sysid`` import a submodule only when one of its names is first read
(:mod:`jaxterity._lazy`, PEP 562). Every public name stays where it was. A capture
plan, which needs the robot's structure and NumPy, then runs without importing
``jaxonomy``: its process imported the engine before, 1.1 to 1.4 s and 29 small
compiles of the engine's module constants. A robot loaded before the engine gets
the engine's float64 default all the same.

Each check runs in a fresh interpreter: this process has long imported the engine.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import jaxterity

_ROOT = str(Path(jaxterity.__file__).resolve().parents[1])
_CALIB = Path(__file__).parent / "calibrate/data/lekiwi/calibration_final.json"
#: The tucked start pose of the robotics layer's own rig, as the width tests plan.
_HOME = {
    "shoulder_pan": 1.916,
    "shoulder_lift": -0.8311,
    "elbow_flex": -1.5417,
    "wrist_flex": 0.1449,
    "wrist_roll": -0.5704,
}
_PACKAGES = (
    "jaxterity.robot",
    "jaxterity.checkup",
    "jaxterity.calibrate",
    "jaxterity.sysid",
    "jaxterity.zoo",
)


def _fresh(code: str, tmp_path: Path) -> dict:
    """``code`` in a fresh interpreter on this checkout; it prints one JSON line."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [_ROOT, env.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("package", _PACKAGES)
def test_every_public_name_is_read_from_where_it_was(package, tmp_path):
    """Each name in the package's ``__all__`` resolves on the package, and a star
    import gives them all."""
    out = _fresh(
        f"import json, importlib\n"
        f"m = importlib.import_module({package!r})\n"
        f"missing = [n for n in m.__all__ if not hasattr(m, n)]\n"
        f"ns = {{}}\n"
        f"exec('from {package} import *', ns)\n"
        f"starred = sorted(set(m.__all__) - set(ns))\n"
        f"n = len(m.__all__)\n"
        f"print(json.dumps({{'missing': missing, 'starred': starred, 'n': n}}))",
        tmp_path,
    )
    assert out["n"] > 0
    assert out["missing"] == [] and out["starred"] == []


def test_a_submodule_is_reachable_as_an_attribute(tmp_path):
    """``package.submodule`` reads as it did when the package imported it eagerly,
    and a name moved to a lighter module is the same object where it was."""
    out = _fresh(
        "import json, jaxterity.calibrate as c, jaxterity.robot.robot as rr\n"
        "from jaxterity.calibrate._dofs import dof_joint_names\n"
        "print(json.dumps({'active': c.active.__name__,"
        " 'same': c.active.dof_joint_names is dof_joint_names"
        " and c.dof_joint_names is dof_joint_names,"
        " 'system': rr._RobotSystem.__name__}))",
        tmp_path,
    )
    assert out == {
        "active": "jaxterity.calibrate.active",
        "same": True,
        "system": "_RobotSystem",
    }


def test_a_capture_plan_does_not_import_the_engine(tmp_path):
    """Importing the planner, loading the SO-101 and planning its captures import
    no ``jaxonomy`` module; the robot's arrays are float64 all the same."""
    pytest.importorskip("mujoco")
    out = _fresh(
        "import json, sys\n"
        "eng = lambda: sorted(m for m in sys.modules if m.startswith('jaxonomy'))\n"
        "import jaxterity.checkup.plan\n"
        "after_import = eng()\n"
        "from jaxterity import zoo\n"
        "from jaxterity.checkup.plan import build_capture_plan\n"
        "from jaxterity.checkup.stability import LEKIWI_BASE\n"
        "robot = zoo.load('so100')\n"
        f"plan = build_capture_plan(robot, {str(_CALIB)!r}, serial='LK-TEST',"
        f" base=LEKIWI_BASE, pose_rad={_HOME!r})\n"
        "print(json.dumps({'after_import': after_import,"
        " 'after_plan': eng(),"
        " 'entries': len(plan.entries), 'dtype': str(robot.links[1].mass.dtype)}))",
        tmp_path,
    )
    assert out["after_import"] == [] and out["after_plan"] == []
    assert out["entries"] > 0
    assert out["dtype"] == "float64"


def test_loading_an_airframe_does_not_import_the_engine(tmp_path):
    """Loading the X500 and reading its hover speeds needs no rotor block, so no
    engine: the rotor layer is imported by the functions that simulate."""
    pytest.importorskip("mujoco")
    out = _fresh(
        "import json, sys\n"
        "from jaxterity import zoo\n"
        "robot = zoo.load('x500')\n"
        "speeds = zoo.x500.hover_rotor_speeds()\n"
        "eng = sorted(m for m in sys.modules if m.startswith('jaxonomy'))\n"
        "print(json.dumps({'engine': eng, 'dtype': str(speeds.dtype),"
        " 'links': len(robot.links)}))",
        tmp_path,
    )
    assert out == {"engine": [], "dtype": "float64", "links": 1}
