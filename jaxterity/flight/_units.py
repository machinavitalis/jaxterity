# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Give a block's ports and parameters their units.

Jaxonomy checks the units of two connected ports when both declare them. A port
that carries mixed quantities (a floating base's ``q`` or ``qd``) declares none;
its docstring says what each part is.
"""

from __future__ import annotations

from jaxonomy.framework.units import parse_unit


def declare_units(block, *, inputs=None, outputs=None, parameters=None) -> None:
    """Set units by port or parameter name on an already declared block."""
    for ports, units in ((block.input_ports, inputs), (block.output_ports, outputs)):
        by_name = {port.name: port for port in ports}
        for name, unit in (units or {}).items():
            by_name[name].units = parse_unit(unit)
    for name, unit in (parameters or {}).items():
        block.dynamic_parameters[name].units = parse_unit(unit)


__all__ = ["declare_units"]
