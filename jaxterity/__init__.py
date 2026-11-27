# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Jaxterity — the JAX-native robotics layer on top of Jaxonomy.

The core is in place: ``jaxterity.robot`` (``Robot``, ``Joint``,
``Link``, ``Frame``, URDF/MJCF import, MJX-backed ``to_diagram``), ``jaxterity.sysid``
(``SysidResult`` and forward-mode ``parameter_jacobian``), ``jaxterity.zoo``
(reference robots), the attestation handle, calibrated actuator/sensor libraries,
sysid recipes, and whole-body control. See ``AGENTS/CONTEXT.md``
for the architecture.

Submodules import heavy optional deps (JAX, MuJoCo) lazily, so importing the top
package stays cheap; pull in what you need (e.g. ``from jaxterity.robot import
Robot``).
"""

import os as _os
import sys as _sys

# The engine's float64 default, applied as the engine applies it (``JAX_ENABLE_X64``,
# true unless set to false). The robotics layer imports the engine only where a
# robot is simulated, so a robot loaded first, to read or plan it, gets the arrays
# it got when every robot import also imported the engine.
_os.environ.setdefault("JAX_ENABLE_X64", "true")
if "jax" in _sys.modules:
    _sys.modules["jax"].config.update(
        "jax_enable_x64", _os.environ["JAX_ENABLE_X64"].lower() != "false"
    )

__version__ = "1.3.0"

__all__ = ["__version__"]
