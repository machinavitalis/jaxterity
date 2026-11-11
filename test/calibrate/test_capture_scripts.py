# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The on-device capture scripts stamp each capture with its own wall time.

The scripts need the servo bus (``scservo_sdk``) to run, so this reads them:
each one takes ``datetime.now(timezone.utc)`` as its first sample is taken and
writes it as the capture's top-level ``captured_utc`` (RFC 3339 UTC). A file's
modification time on a workstation is only an upper bound on when it was
measured: a copy moves it.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

_SCRIPTS = pathlib.Path(__file__).parents[2] / "scripts"
_CAPTURES = sorted(_SCRIPTS.glob("lekiwi_*_capture.py"))


def test_every_capture_script_is_checked():
    assert {p.stem for p in _CAPTURES} == {
        "lekiwi_backlash_capture",
        "lekiwi_commanded_capture",
        "lekiwi_load_capture",
        "lekiwi_thermal_capture",
        "lekiwi_wheel_capture",
    }


@pytest.mark.parametrize("path", _CAPTURES, ids=lambda p: p.stem)
def test_the_capture_carries_its_own_utc_time(path):
    tree = ast.parse(path.read_text())
    stamps = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "captured_utc" for t in node.targets
        )
    ]
    assert len(stamps) == 1, "one stamp, as the first sample is taken"
    stamp = ast.unparse(stamps[0].value)
    assert stamp == "datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')"
    outputs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        and any(isinstance(k, ast.Constant) and k.value == "schema" for k in node.keys)
        and any(
            isinstance(k, ast.Constant) and k.value == "captured_utc" for k in node.keys
        )
    ]
    assert len(outputs) == 1, "the capture document carries captured_utc"
    value = outputs[0].values[
        [getattr(k, "value", None) for k in outputs[0].keys].index("captured_utc")
    ]
    assert isinstance(value, ast.Name) and value.id == "captured_utc"
