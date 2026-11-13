# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The unit's-life walk-through runs as written (shippable-surface rule).

Runs ``examples/unit_life_so101.py`` end to end on the committed real LeKiwi
captures, and executes the code block of ``SKILL.md``'s "A physical unit's
life" section from the repository root.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_the_example_walks_a_unit_from_capture_to_a_drift_alert():
    spec = importlib.util.spec_from_file_location(
        "unit_life_so101", _ROOT / "examples" / "unit_life_so101.py"
    )
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    out = demo.main()
    assert len(out["plan_widths"]) == 6 and all(out["plan_widths"].values())
    assert out["twin_serial"] == "LK-0001" and len(out["unit_handle"]) == 64
    assert out["parted_at"] is not None and out["parted_at"][0] in ("q", "qd")
    assert set(out["carried_forward"]) == {"elbow_flex.friction"}
    assert out["best"] == {"shoulder_pan": "recalibration"}
    assert out["stale"] and out["moved"] == {}
    pan = next(a for a in out["alerts"] if a.series == "shoulder_pan.damping")
    assert pan.pose_changed and pan.explained_by_pose


def test_the_skill_md_walk_through_runs_on_the_committed_data(capsys):
    text = (_ROOT / "SKILL.md").read_text()
    section = text.split("## A physical unit's life", 1)[1].split("\n## ", 1)[0]
    code = re.search(r"```python\n(.*?)```", section, re.S)
    assert code is not None
    cwd = os.getcwd()
    try:
        os.chdir(_ROOT)
        exec(compile(code.group(1), "SKILL.md", "exec"), {})
    finally:
        os.chdir(cwd)
    printed = capsys.readouterr().out
    assert "('elbow_flex.friction',)" in printed
    assert "identity changed, nothing moved beyond" in printed
    assert "follows the pose, not wear" in printed
