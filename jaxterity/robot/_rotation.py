# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Rotation of a floating base's quaternion, in JAX.

Shared by what turns body quantities into world ones for a free body (ADR-018:
the quaternion is MuJoCo's ``(w, x, y, z)``, body to world). Needs JAX only, so
loading a robot can use it without importing the engine.
"""

from __future__ import annotations

import jax.numpy as jnp


def quat_to_matrix(quat: jnp.ndarray) -> jnp.ndarray:
    """The body-to-world rotation matrix of a ``(w, x, y, z)`` quaternion.

    The quaternion is normalised first, so one that integration has drifted off
    unit length still gives a rotation.
    """
    w, x, y, z = quat / jnp.linalg.norm(quat)
    return jnp.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
