# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The air around the vehicle: density from altitude.

Density is Jaxonomy's standard atmosphere at the field's elevation plus the
vehicle's height (``jaxonomy.library.isa_density``).

Frame
-----
world (z up).

Units
-----
m, kg/m³.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxonomy.framework.leaf_system import LeafSystem
from jaxonomy.library import isa_density


class AirData(LeafSystem):
    """Air density at the vehicle.

    Input ``q`` (7, a floating base's position and quaternion); output
    ``density`` (kg/m³).

    Args
    ----
    field_elevation : float
        Height of the world origin above mean sea level, m (dynamic parameter).
    name : str
        Block name.

    Frame
    -----
    world.

    Units
    -----
    m, kg/m³.

    Examples
    --------
    >>> air = AirData(field_elevation=100.0)
    >>> [p.name for p in air.output_ports]
    ['density']
    """

    def __init__(self, *, field_elevation: float = 0.0, name: str = "air"):
        super().__init__(name=name)
        self.declare_dynamic_parameter(
            "field_elevation", jnp.asarray(field_elevation, dtype=float)
        )
        self.declare_input_port(name="q")
        self.declare_output_port(
            self._density, name="density", default_value=jnp.asarray(1.225)
        )

    def _density(self, time, state, q, **params):
        return isa_density(params["field_elevation"] + q[2])


__all__ = ["AirData"]
