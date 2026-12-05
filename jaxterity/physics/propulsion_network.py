# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Propulsion units from Jaxonomy's compiled components, sharing one pack.

Each unit is ``jaxonomy.acausal.propulsion.electric_propulsion_unit`` (speed
controller, DC motor with its inductance, propeller). The pack is a network of
its own, ``electrical.Battery`` with a current source drawing the units' total,
and feeds each unit's supply through a voltage source. The total current passes
through a first-order lag (``current_lag``) between the two, which breaks the
algebraic loop.

The pack ends at zero charge, all at once: from then the units get duty 0, which
shorts their motors and draws nothing, and the ``soc`` port is never below 0.
(The averaged block instead fades over its last 0.1 % and leaves its motors
open.) Both are blocks around the compiled components, which have no such limit
of their own.

Why not one network: calling the unit builder several times on one battery fails
to compile (parallel grounds and sensors), and a hand-wired network of four
motors on one battery did not finish compiling in ten minutes.

This is the reference the fast block
:class:`jaxterity.flight.ElectricPropulsion` is tested against. It is a stiff
differential-algebraic system: simulate it with the ``bdf`` solver. It runs far
slower than real time in a flight loop.

Frame
-----
shaft and pack terminals.

Units
-----
SI.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax.numpy as jnp
import jaxonomy
from jaxonomy.framework.leaf_system import LeafSystem
from jaxonomy.library import Adder, Demultiplexer, Gain, Integrator, Multiplexer

from ..errors import JaxterityError

if TYPE_CHECKING:
    from ..flight.propulsion import PackSpec, PropulsionSpec


class PropulsionNetwork(NamedTuple):
    """The ports of :func:`add_propulsion_network`, once added to a builder."""

    duty: Any  #: input port, duty ratios (n)
    density: Any  #: input port, air density, kg/m³
    speeds: Any  #: output port, shaft speeds (n), rad/s
    soc: Any  #: output port, state of charge
    voltage: Any  #: output port, pack terminal voltage, V
    current: Any  #: output port, pack current, A
    units: tuple  #: the compiled unit systems
    pack: Any  #: the compiled pack system


class _FromPack(LeafSystem):
    """One signal made from others, with no events of its own."""

    def __init__(self, calc, inputs, default, *, name: str):
        super().__init__(name=name)
        for port in inputs:
            self.declare_input_port(name=port)
        self.declare_output_port(
            lambda time, state, *values, **params: calc(*values),
            name="out",
            default_value=default,
        )


def _acausal():
    try:
        import sympy  # noqa: F401
    except ImportError as e:  # pragma: no cover - exercised only without sympy
        raise JaxterityError(
            "The propulsion network needs sympy (Jaxonomy's acausal layer). "
            "Fix: pip install 'jaxterity[acausal]'."
        ) from e
    from jaxonomy import acausal

    return acausal


def add_propulsion_network(
    builder: jaxonomy.DiagramBuilder,
    unit: PropulsionSpec,
    pack: PackSpec,
    n_units: int = 4,
    *,
    w0=None,
    soc0: float = 1.0,
    current0: float = 0.0,
    motor_inductance: float = 2e-5,
    current_lag: float = 5e-4,
) -> PropulsionNetwork:
    """Add ``n_units`` upstream propulsion units and their pack to ``builder``.

    Args
    ----
    builder : jaxonomy.DiagramBuilder
        Receives the blocks, all connected except ``duty`` and ``density``.
    unit : PropulsionSpec
        One motor, propeller and supply.
    pack : PackSpec
        The shared pack.
    n_units : int
        How many units.
    w0 : array-like ``(n,)`` or None
        Initial shaft speeds, rad/s.
    soc0 : float
        Initial state of charge.
    current0 : float
        The pack current the lag starts at, A.
    motor_inductance : float
        Each motor's inductance, H (the fast block leaves it out).
    current_lag : float
        Time constant of the lag on the pack current, s.

    Returns
    -------
    PropulsionNetwork
        The two input ports to connect and the four output ports.

    Raises
    ------
    JaxterityError
        Without the ``acausal`` extra.

    Frame
    -----
    shaft and pack terminals.

    Units
    -----
    SI.

    Examples
    --------
    >>> import jaxonomy
    >>> from jaxterity.zoo import x500
    >>> builder = jaxonomy.DiagramBuilder()
    >>> net = add_propulsion_network(builder, x500.propulsion(), x500.battery())
    >>> len(net.units)
    4
    """
    acausal = _acausal()
    electrical, rotational = acausal.electrical, acausal.rotational
    w0 = [0.0] * n_units if w0 is None else [float(w) for w in w0]

    ev, ad = acausal.EqnEnv(), acausal.AcausalDiagram()
    battery = electrical.Battery(
        ev,
        name="battery",
        AH=float(pack.capacity),
        OCV_soc=pack.soc_points,
        OCV_volts=pack.voltage_points,
        R=float(pack.resistance),
        Rp=float(pack.polarisation_resistance),
        Cp=float(pack.polarisation_capacitance),
        initial_soc=float(soc0),
        initial_soc_fixed=True,
        enable_soc_port=True,
    )
    load = electrical.CurrentSource(ev, name="load", enable_current_port=True)
    sensor = electrical.VoltageSensor(ev, name="terminals")
    ground = electrical.Ground(ev, name="ground")
    ad.connect(battery, "p", load, "p")
    ad.connect(battery, "n", load, "n")
    ad.connect(battery, "n", ground, "p")
    ad.connect(sensor, "p", battery, "p")
    ad.connect(sensor, "n", battery, "n")
    pack_system = acausal.AcausalCompiler(ev, ad)(name="pack")
    builder.add(pack_system)

    def pin(component, port, ports, table):
        return ports[table[component.get_sym_by_port_name(port)]]

    voltage = pin(sensor, "v", pack_system.output_ports, pack_system.outsym_to_portid)
    soc = pin(battery, "soc", pack_system.output_ports, pack_system.outsym_to_portid)
    load_in = pin(load, "i", pack_system.input_ports, pack_system.insym_to_portid)

    # An empty pack drives no duty, and its charge reads no lower than empty.
    driven = builder.add(
        _FromPack(
            lambda duty, charge: jnp.where(charge > 0.0, duty, 0.0),
            ("duty", "soc"),
            jnp.zeros(n_units),
            name="driven_duty",
        )
    )
    charge = builder.add(
        _FromPack(
            lambda charge: jnp.maximum(charge, 0.0),
            ("soc",),
            jnp.asarray(float(soc0)),
            name="charge",
        )
    )
    duty = builder.add(Demultiplexer(n_units, name="unit_duties"))
    builder.connect(soc, driven.input_ports[1])
    builder.connect(soc, charge.input_ports[0])
    builder.connect(driven.output_ports[0], duty.input_ports[0])
    density = builder.add(Gain(1.0, name="unit_density"))
    speeds = builder.add(Multiplexer(n_units, name="unit_speeds"))
    total = builder.add(Adder(n_units, name="total_current"))
    units = []
    for i in range(n_units):
        ev, ad = acausal.EqnEnv(), acausal.AcausalDiagram()
        handle = acausal.propulsion.electric_propulsion_unit(
            ev,
            ad,
            battery=electrical.VoltageSource(
                ev, name="supply", enable_voltage_port=True
            ),
            motor=electrical.IdealMotor(
                ev,
                name="motor",
                R=float(unit.motor_resistance),
                K=float(unit.motor_constant),
                L=float(motor_inductance),
                J=float(unit.inertia),
                initial_velocity=w0[i],
                initial_velocity_fixed=True,
            ),
            propeller=rotational.Propeller(
                ev,
                name="propeller",
                D=float(unit.diameter),
                CT=float(unit.thrust_coefficient),
                CQ=float(unit.torque_coefficient),
                enable_density_port=True,
            ),
            supply_resistance=float(unit.supply_resistance),
        )
        system = acausal.AcausalCompiler(ev, ad)(name=f"unit{i}")
        builder.add(system)
        units.append(system)
        supply = pin(handle.battery, "v", system.input_ports, system.insym_to_portid)
        builder.connect(duty.output_ports[i], handle.input_port(system, "duty"))
        builder.connect(density.output_ports[0], handle.input_port(system, "density"))
        builder.connect(voltage, supply)
        builder.connect(handle.output_port(system, "speed"), speeds.input_ports[i])
        builder.connect(
            handle.output_port(system, "battery_current"), total.input_ports[i]
        )

    # The lag: i_f' = (I − i_f) / tau.
    error = builder.add(Adder(2, operators="+-", name="current_error"))
    rate = builder.add(Gain(1.0 / current_lag, name="current_rate"))
    lagged = builder.add(Integrator(float(current0), name="pack_current"))
    builder.connect(total.output_ports[0], error.input_ports[0])
    builder.connect(lagged.output_ports[0], error.input_ports[1])
    builder.connect(error.output_ports[0], rate.input_ports[0])
    builder.connect(rate.output_ports[0], lagged.input_ports[0])
    builder.connect(lagged.output_ports[0], load_in)
    return PropulsionNetwork(
        duty=driven.input_ports[0],
        density=density.input_ports[0],
        speeds=speeds.output_ports[0],
        soc=charge.output_ports[0],
        voltage=voltage,
        current=total.output_ports[0],
        units=tuple(units),
        pack=pack_system,
    )


__all__ = ["add_propulsion_network", "PropulsionNetwork"]
