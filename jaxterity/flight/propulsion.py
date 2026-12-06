# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Electric propulsion: motors and propellers on one battery, averaged.

Each of ``n`` units is a speed controller (an averaged chopper with duty ratio
``d``), a DC motor and a fixed-pitch propeller; all of them draw from one pack.
These are the equations of Jaxonomy's ``electric_propulsion_unit`` with an
``electrical.Battery``, with one term dropped, the motor inductance, whose time
constant (well under a millisecond here) is far below a flight loop's step.
What is left is an ordinary differential equation that an explicit solver steps
at the flight loop's rate. :mod:`jaxterity.physics.propulsion_network` builds the
same chain from Jaxonomy's compiled components, and the tests hold the two to
each other.

Model — for unit *k*, with pack terminal voltage ``V``::

    i_k   = s (d_k V − K ω_k) / (R_m + d_k² R_s)           motor current, A
    I     = Σ d_k i_k                                      pack current, A
    V     = V_oc(soc) − u_p − R_b I                        solved exactly
    J ω̇_k = K i_k − C_Q ρ n_k |n_k| D⁵                     n = ω / 2π, rev/s
    soc'  = −I / (3600 Q)
    u_p'  = I / C_p − u_p / (R_p C_p)
    s     = soc / 0.001, held to [0, 1]                    1 until the pack ends

and thrust ``C_T ρ n² D⁴`` along the propeller's axis. ``C_T``, ``C_Q`` are the
static coefficients, so thrust does not fall with airspeed.

The pack ends. Over its last 0.1 % of charge the controllers connect their
motors to it for a falling share ``s`` of the time, so no more is drawn than it
holds. An empty pack gives no current and the motors are open: the rotors run
down against their propellers alone. The terminal voltage then reads the curve's
value at zero charge, less what is left on the RC pair. The fall is continuous,
so the gradient of a flight that empties its pack follows the moment it empties.

Not modelled: switching, controller and motor losses other than winding and
supply resistance (no iron loss or no-load current), heating, the dependence of
the pack on temperature and age, a low-voltage cut-off (the pack delivers down
to zero charge, whatever its voltage under load), propeller inflow.

Frame
-----
shaft (speeds are magnitudes about each propeller's own axis).

Units
-----
SI: V, A, ohm, rad/s, kg·m², N, N·m, kg/m³; capacity in A·h, state of charge in
``[0, 1]``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxonomy.framework.dependency_graph import DependencyTicket
from jaxonomy.framework.leaf_system import LeafSystem

from ..errors import JaxterityError
from ._units import declare_units
from ._values import require

#: Air density of the standard atmosphere at sea level, kg/m³.
SEA_LEVEL_DENSITY = 1.225
#: Smooths ``n |n|`` through zero, rev/s (as Jaxonomy's ``Propeller`` does).
_REV_FLOOR = 1e-9
#: The state of charge under which a pack's delivery falls to nothing at zero.
_LAST_CHARGE = 1e-3


def _delivered(soc):
    """The share of the commanded current a pack at charge ``soc`` delivers."""
    return jnp.clip(soc / _LAST_CHARGE, 0.0, 1.0)


def _array(x):
    return jnp.asarray(x, dtype=float)


def _check_positive(label: str, value) -> None:
    if not isinstance(value, jax.core.Tracer) and not np.all(np.asarray(value) > 0):
        raise JaxterityError(f"{label} must be > 0, got {value}.")


class PropulsionSpec(eqx.Module):
    """One motor and propeller, and the resistance of its supply.

    Args
    ----
    motor_resistance : float
        Winding resistance ``R_m``, ohm.
    motor_constant : float
        ``K``: torque per ampere, N·m/A, which equals the back-EMF per shaft
        speed, V·s/rad. A speed constant ``Kv`` in rpm/V gives
        ``K = 60 / (2 π Kv)``.
    inertia : float
        Motor rotor and propeller about the shaft, kg·m².
    supply_resistance : float
        Wiring and controller between the pack and the motor, ohm.
    diameter : float
        Propeller diameter ``D``, m.
    thrust_coefficient, torque_coefficient : float
        ``C_T = T / (ρ n² D⁴)`` and ``C_Q = Q / (ρ n² D⁵)``, ``n`` in rev/s.

    Raises
    ------
    JaxterityError
        If a value is not positive.

    Frame
    -----
    shaft.

    Units
    -----
    ohm, V·s/rad, kg·m², m; the coefficients are dimensionless.

    Examples
    --------
    >>> unit = PropulsionSpec.for_rotor_constants(
    ...     8.5e-6, 1.4e-7, diameter=0.254, motor_resistance=0.14,
    ...     motor_constant=0.0104, inertia=3.5e-5, supply_resistance=0.02)
    >>> bool(abs(unit.rotor_constants()[0] - 8.5e-6) < 1e-15)
    True
    """

    motor_resistance: jax.Array
    motor_constant: jax.Array
    inertia: jax.Array
    supply_resistance: jax.Array
    diameter: jax.Array
    thrust_coefficient: jax.Array
    torque_coefficient: jax.Array

    def __init__(
        self,
        motor_resistance,
        motor_constant,
        inertia,
        supply_resistance,
        diameter,
        thrust_coefficient,
        torque_coefficient,
    ):
        for name, value in (
            ("motor_resistance", motor_resistance),
            ("motor_constant", motor_constant),
            ("inertia", inertia),
            ("supply_resistance", supply_resistance),
            ("diameter", diameter),
            ("thrust_coefficient", thrust_coefficient),
            ("torque_coefficient", torque_coefficient),
        ):
            _check_positive(f"PropulsionSpec.{name}", value)
            object.__setattr__(self, name, _array(value))

    @classmethod
    def for_rotor_constants(
        cls, k_f, k_m, *, diameter, density: float = SEA_LEVEL_DENSITY, **motor
    ) -> "PropulsionSpec":
        """The unit whose propeller gives ``T = k_f ω²`` and ``Q = k_m ω²``.

        The inverse of Jaxonomy's ``propeller_rotor_constants``, for an
        airframe whose rotor coefficients are the data in hand.

        Args
        ----
        k_f, k_m : float
            N·s²/rad² and N·m·s²/rad², at air density ``density``.
        diameter : float
            Propeller diameter, m.
        density : float
            Air density the coefficients were taken at, kg/m³.
        **motor
            ``motor_resistance``, ``motor_constant``, ``inertia``,
            ``supply_resistance``.

        Frame
        -----
        shaft.

        Units
        -----
        SI.
        """
        per_rev = density / (4.0 * math.pi**2)
        return cls(
            diameter=diameter,
            thrust_coefficient=k_f / (per_rev * diameter**4),
            torque_coefficient=k_m / (per_rev * diameter**5),
            **motor,
        )

    def rotor_constants(self, density: float = SEA_LEVEL_DENSITY):
        """``(k_f, k_m)`` of ``T = k_f ω²``, ``Q = k_m ω²`` at ``density``.

        Frame
        -----
        shaft.

        Units
        -----
        N·s²/rad², N·m·s²/rad².
        """
        per_rev = density / (4.0 * math.pi**2)
        return (
            self.thrust_coefficient * per_rev * self.diameter**4,
            self.torque_coefficient * per_rev * self.diameter**5,
        )


class PackSpec(eqx.Module):
    """A battery pack as an open-circuit curve, a resistance and one RC pair.

    The parameters of Jaxonomy's ``electrical.Battery``, for a whole pack.

    Args
    ----
    capacity : float
        A·h.
    soc_points, voltage_points : array-like
        Open-circuit voltage (V) against state of charge, linearly interpolated
        and held beyond the ends. ``soc_points`` increasing.
    resistance : float
        Series resistance ``R_b``, ohm.
    polarisation_resistance : float
        ``R_p``, ohm.
    polarisation_capacitance : float
        ``C_p``, F.

    Raises
    ------
    JaxterityError
        If a value is not positive or the curve is not increasing in charge.

    Frame
    -----
    pack terminals (current positive when discharging).

    Units
    -----
    A·h, V, ohm, F.

    Examples
    --------
    >>> pack = PackSpec(capacity=5.0, soc_points=[0.0, 1.0],
    ...                 voltage_points=[13.0, 16.8], resistance=0.015,
    ...                 polarisation_resistance=0.02,
    ...                 polarisation_capacitance=500.0)
    >>> float(open_circuit_voltage(pack, 0.5))
    14.9
    """

    capacity: jax.Array
    soc_points: jax.Array
    voltage_points: jax.Array
    resistance: jax.Array
    polarisation_resistance: jax.Array
    polarisation_capacitance: jax.Array

    def __init__(
        self,
        capacity,
        soc_points,
        voltage_points,
        resistance,
        polarisation_resistance,
        polarisation_capacitance,
    ):
        for name, value in (
            ("capacity", capacity),
            ("voltage_points", voltage_points),
            ("resistance", resistance),
            ("polarisation_resistance", polarisation_resistance),
            ("polarisation_capacitance", polarisation_capacitance),
        ):
            _check_positive(f"PackSpec.{name}", value)
            object.__setattr__(self, name, _array(value))
        soc = _array(soc_points)
        if soc.ndim != 1 or soc.size < 2 or soc.shape != self.voltage_points.shape:
            raise JaxterityError(
                "PackSpec needs soc_points and voltage_points as equal-length 1-D "
                f"arrays of two points or more, got {soc.shape} and "
                f"{self.voltage_points.shape}."
            )
        if not isinstance(soc, jax.core.Tracer) and not np.all(np.diff(soc) > 0):
            raise JaxterityError(f"PackSpec.soc_points must increase, got {soc}.")
        object.__setattr__(self, "soc_points", soc)


def open_circuit_voltage(pack: PackSpec, soc):
    """The pack's open-circuit voltage at state of charge ``soc``, V.

    Frame
    -----
    pack terminals.

    Units
    -----
    V.
    """
    return jnp.interp(soc, pack.soc_points, pack.voltage_points)


def propeller_thrust(unit: PropulsionSpec, speed, density=SEA_LEVEL_DENSITY):
    """Static thrust ``C_T ρ n² D⁴`` of each propeller, N.

    Args
    ----
    speed : array-like
        Shaft speed, rad/s.
    density : array-like
        Air density, kg/m³.

    Frame
    -----
    shaft (along the thrust axis).

    Units
    -----
    N.
    """
    n = jnp.asarray(speed) / (2.0 * math.pi)
    return unit.thrust_coefficient * density * n**2 * unit.diameter**4


def propeller_torque(unit: PropulsionSpec, speed, density=SEA_LEVEL_DENSITY):
    """Torque ``C_Q ρ n |n| D⁵`` each propeller takes from its shaft, N·m.

    Frame
    -----
    shaft.

    Units
    -----
    N·m.
    """
    n = jnp.asarray(speed) / (2.0 * math.pi)
    return (
        unit.torque_coefficient
        * density
        * n
        * jnp.hypot(n, _REV_FLOOR)
        * unit.diameter**5
    )


class Circuit(NamedTuple):
    """The pack and the motors at one instant, from :func:`solve_circuit`."""

    voltage: jax.Array  #: pack terminal voltage, V
    current: jax.Array  #: pack current, A, positive discharging
    motor_current: jax.Array  #: per unit, A


def solve_circuit(
    unit: PropulsionSpec, pack: PackSpec, duty, speed, soc, polarisation
) -> Circuit:
    """Pack voltage and currents for given duty ratios and shaft speeds.

    Args
    ----
    duty : array-like ``(n,)``
        Duty ratios, clipped to ``[0, 1]``.
    speed : array-like ``(n,)``
        Shaft speeds, rad/s.
    soc : float
        State of charge. Under 0.001 every motor's current is scaled by
        ``soc / 0.001``; at 0 and below there is none.
    polarisation : float
        Voltage across the pack's RC pair, V.

    Returns
    -------
    Circuit
        The exact solution of the pack's and the motors' equations together.

    Frame
    -----
    pack terminals.

    Units
    -----
    V, A.
    """
    d = jnp.clip(duty, 0.0, 1.0)
    share = _delivered(soc)
    source = open_circuit_voltage(pack, soc) - polarisation
    resistance = unit.motor_resistance + d**2 * unit.supply_resistance
    back_emf = unit.motor_constant * speed
    a = jnp.sum(d**2 / resistance) * share
    b = jnp.sum(d * back_emf / resistance) * share
    voltage = (source + pack.resistance * b) / (1.0 + pack.resistance * a)
    motor_current = (d * voltage - back_emf) / resistance * share
    return Circuit(voltage, jnp.sum(d * motor_current), motor_current)


def propulsion_derivative(
    unit: PropulsionSpec,
    pack: PackSpec,
    duty,
    speed,
    soc,
    polarisation,
    density=SEA_LEVEL_DENSITY,
):
    """Time derivatives of the shaft speeds, charge and polarisation voltage.

    Returns
    -------
    (speed_rate, soc_rate, polarisation_rate)
        rad/s², 1/s and V/s.

    Frame
    -----
    shaft.

    Units
    -----
    rad/s², 1/s, V/s.
    """
    circuit = solve_circuit(unit, pack, duty, speed, soc, polarisation)
    torque = unit.motor_constant * circuit.motor_current
    speed_rate = (torque - propeller_torque(unit, speed, density)) / unit.inertia
    soc_rate = -circuit.current / (3600.0 * pack.capacity)
    polarisation_rate = (
        circuit.current - polarisation / pack.polarisation_resistance
    ) / pack.polarisation_capacitance
    return speed_rate, soc_rate, polarisation_rate


def duty_for_speed(
    unit: PropulsionSpec, speed, voltage, density=SEA_LEVEL_DENSITY
) -> jax.Array:
    """The duty ratio that holds ``speed`` steadily at pack voltage ``voltage``.

    Solves ``d (V − d R_s i) = K ω + R_m i`` with ``i = Q(ω) / K``; clipped to
    ``[0, 1]``, 1 where the pack cannot reach the speed.

    Frame
    -----
    shaft.

    Units
    -----
    dimensionless.
    """
    current = propeller_torque(unit, speed, density) / unit.motor_constant
    need = unit.motor_constant * speed + unit.motor_resistance * current
    sag = unit.supply_resistance * current
    root = jnp.sqrt(jnp.maximum(voltage**2 - 4.0 * sag * need, 0.0))
    return jnp.clip(2.0 * need / (voltage + root), 0.0, 1.0)


class HoverPoint(NamedTuple):
    """A steady operating point of ``n`` equally loaded units on one pack."""

    speed: jax.Array  #: shaft speed, rad/s
    duty: jax.Array  #: duty ratio
    motor_current: jax.Array  #: per motor, A
    current: jax.Array  #: pack current, A
    voltage: jax.Array  #: pack terminal voltage, V
    power: jax.Array  #: drawn from the pack's terminals, W


def hover_point(
    unit: PropulsionSpec,
    pack: PackSpec,
    thrust,
    *,
    n_units: int = 4,
    soc=1.0,
    density=SEA_LEVEL_DENSITY,
) -> HoverPoint:
    """The steady point at which each of ``n_units`` gives ``thrust``.

    The pack's polarisation is taken as settled (``u_p = R_p I``), as it is
    after a few of its time constants of hover.

    Args
    ----
    thrust : float
        Per unit, N.
    n_units : int
        Units drawing from the pack.
    soc : float
        State of charge.
    density : float
        Air density, kg/m³.

    Returns
    -------
    HoverPoint
        ``duty`` is 1 or ``nan`` where the pack cannot deliver the thrust.

    Frame
    -----
    shaft and pack terminals.

    Units
    -----
    rad/s, A, V, W.

    Examples
    --------
    >>> from jaxterity.zoo import x500
    >>> point = hover_point(x500.propulsion(), x500.battery(), x500.MASS * 9.81 / 4)
    >>> bool(0.4 < float(point.duty) < 0.8)
    True
    """
    n = jnp.sqrt(
        thrust / (unit.thrust_coefficient * density * unit.diameter**4)
    )  # rev/s
    speed = 2.0 * math.pi * n
    motor_current = propeller_torque(unit, speed, density) / unit.motor_constant
    source = open_circuit_voltage(pack, soc)
    need = unit.motor_constant * speed + unit.motor_resistance * motor_current
    # V = V_oc − (R_b + R_p) n d i, and the motor sees d (V − d R_s i).
    resistance = n_units * (pack.resistance + pack.polarisation_resistance)
    sag = (resistance + unit.supply_resistance) * motor_current
    duty = 2.0 * need / (source + jnp.sqrt(source**2 - 4.0 * sag * need))
    current = n_units * duty * motor_current
    voltage = source - (pack.resistance + pack.polarisation_resistance) * current
    return HoverPoint(speed, duty, motor_current, current, voltage, voltage * current)


def hover_endurance(
    unit: PropulsionSpec,
    pack: PackSpec,
    thrust,
    *,
    n_units: int = 4,
    soc_start: float = 1.0,
    soc_end: float = 0.2,
    density=SEA_LEVEL_DENSITY,
    n_points: int = 201,
):
    """How long the pack holds a hover from ``soc_start`` down to ``soc_end``, s.

    Quasi-static: ``∫ 3600 Q / I(soc) d soc`` over :func:`hover_point`, so the
    first seconds, in which the polarisation settles, are not counted.

    Frame
    -----
    pack terminals.

    Units
    -----
    s.
    """
    soc = jnp.linspace(soc_end, soc_start, n_points)
    current = jax.vmap(
        lambda s: (
            hover_point(
                unit, pack, thrust, n_units=n_units, soc=s, density=density
            ).current
        )
    )(soc)
    return 3600.0 * pack.capacity * jnp.trapezoid(1.0 / current, soc)


_UNIT_FIELDS = (
    "motor_resistance",
    "motor_constant",
    "inertia",
    "supply_resistance",
    "diameter",
    "thrust_coefficient",
    "torque_coefficient",
)
_PACK_FIELDS = (
    "capacity",
    "soc_points",
    "voltage_points",
    "resistance",
    "polarisation_resistance",
    "polarisation_capacitance",
)
_UNIT_UNITS = {
    "motor_resistance": "ohm",
    "motor_constant": "V*s/rad",
    "inertia": "kg*m^2",
    "supply_resistance": "ohm",
    "diameter": "m",
    "thrust_coefficient": "1",
    "torque_coefficient": "1",
}
_PACK_UNITS = {
    "capacity": "A*h",
    "soc_points": "1",
    "voltage_points": "V",
    "resistance": "ohm",
    "polarisation_resistance": "ohm",
    "polarisation_capacitance": "F",
}


class _Powered(LeafSystem):
    """A block whose dynamic parameters are a unit's and a pack's leaves."""

    def _declare(self, unit: PropulsionSpec, pack: PackSpec | None = None) -> None:
        self.unit, self.pack = unit, pack
        for name in _UNIT_FIELDS:
            self.declare_dynamic_parameter(name, getattr(unit, name))
        for name in _PACK_FIELDS if pack is not None else ():
            self.declare_dynamic_parameter(name, getattr(pack, name))

    @staticmethod
    def _unit(params) -> PropulsionSpec:
        spec = object.__new__(PropulsionSpec)  # values may be traced: no checks
        for name in _UNIT_FIELDS:
            object.__setattr__(spec, name, params[name])
        return spec

    @staticmethod
    def _pack(params) -> PackSpec:
        spec = object.__new__(PackSpec)
        for name in _PACK_FIELDS:
            object.__setattr__(spec, name, params[name])
        return spec


class ElectricPropulsion(_Powered):
    """``n`` motors and propellers on one pack, as a diagram block.

    Inputs ``duty`` (``n``, clipped to ``[0, 1]``) and ``density`` (kg/m³, a
    scalar or ``n``). Continuous state ``[ω(n), soc, u_p]``. Outputs ``speeds``
    (rad/s) and ``soc`` (never below 0), which follow from the state alone, and
    ``voltage`` (V), ``current`` (A, positive discharging) and
    ``motor_current`` (A, ``n``), which follow the duty at once.

    The fields of ``unit`` and ``pack`` are the block's dynamic parameters.

    Under a charge of 0.001 the pack delivers a falling share of the commanded
    current, and at zero none: ``current`` and ``motor_current`` are then 0 and
    the rotors run down. See :func:`solve_circuit`.

    Args
    ----
    unit : PropulsionSpec
        One motor, propeller and supply; all units are alike.
    pack : PackSpec
        The shared pack.
    n_units : int
        How many units.
    w0 : array-like ``(n,)`` or None
        Initial shaft speeds, rad/s (default: at rest).
    soc0 : float
        Initial state of charge. The polarisation voltage starts at zero.
    name : str
        Block name.

    Raises
    ------
    JaxterityError
        If ``soc0`` is outside ``[0, 1]``.

    Frame
    -----
    shaft and pack terminals.

    Units
    -----
    rad/s, V, A, kg/m³.

    Examples
    --------
    >>> from jaxterity.zoo import x500
    >>> power = ElectricPropulsion(x500.propulsion(), x500.battery())
    >>> [p.name for p in power.output_ports]
    ['speeds', 'soc', 'voltage', 'current', 'motor_current']
    """

    def __init__(
        self,
        unit: PropulsionSpec,
        pack: PackSpec,
        n_units: int = 4,
        *,
        w0=None,
        soc0: float = 1.0,
        name: str = "propulsion",
    ):
        super().__init__(name=name)
        if not 0.0 <= soc0 <= 1.0:
            raise JaxterityError(f"{name}: soc0 must be in [0, 1], got {soc0}.")
        self.n_units = int(n_units)
        self._declare(unit, pack)
        w0 = jnp.zeros(n_units) if w0 is None else _array(w0)
        x0 = jnp.concatenate([w0, _array([soc0, 0.0])])
        self.declare_input_port(name="duty")
        self.declare_input_port(name="density")
        self.declare_continuous_state(default_value=x0, ode=self._ode)
        for port, calc, default in (
            ("speeds", self._speeds, w0),
            ("soc", self._soc, _array(soc0)),
        ):
            self.declare_output_port(
                calc,
                name=port,
                requires_inputs=False,
                prerequisites_of_calc=[DependencyTicket.xc],
                default_value=default,
            )
        for port, calc, default in (
            ("voltage", self._voltage, open_circuit_voltage(pack, soc0)),
            ("current", self._current, _array(0.0)),
            ("motor_current", self._motor_current, jnp.zeros(n_units)),
        ):
            self.declare_output_port(calc, name=port, default_value=default)
        declare_units(
            self,
            inputs={"duty": "1", "density": "kg/m^3"},
            outputs={
                "speeds": "rad/s",
                "soc": "1",
                "voltage": "V",
                "current": "A",
                "motor_current": "A",
            },
            parameters={**_UNIT_UNITS, **_PACK_UNITS},
        )

    def _circuit(self, state, duty, params) -> Circuit:
        x = state.continuous_state
        n = self.n_units
        return solve_circuit(
            self._unit(params), self._pack(params), duty, x[:n], x[n], x[n + 1]
        )

    def _ode(self, time, state, duty, density, **params):
        x = state.continuous_state
        n = self.n_units
        speed_rate, soc_rate, polarisation_rate = propulsion_derivative(
            self._unit(params),
            self._pack(params),
            duty,
            x[:n],
            x[n],
            x[n + 1],
            density,
        )
        return jnp.concatenate([speed_rate, jnp.stack([soc_rate, polarisation_rate])])

    def _speeds(self, time, state, *inputs, **params):
        return state.continuous_state[: self.n_units]

    def _soc(self, time, state, *inputs, **params):
        # A coarse step can carry the state a little past empty.
        return jnp.maximum(state.continuous_state[self.n_units], 0.0)

    def _voltage(self, time, state, duty, density, **params):
        return self._circuit(state, duty, params).voltage

    def _current(self, time, state, duty, density, **params):
        return self._circuit(state, duty, params).current

    def _motor_current(self, time, state, duty, density, **params):
        return self._circuit(state, duty, params).motor_current


def set_soc(context, propulsion: ElectricPropulsion, soc):
    """``context`` with the pack at charge ``soc``.

    The start charge of a built :class:`ElectricPropulsion` is a state of its
    context, not a constructor argument only: this sets it, and the polarisation
    voltage stays at its start, 0. The result is traceable, so ``jax.vmap`` and
    ``jax.grad`` run over ``soc``.

    What was fixed when the block was built stays: the shaft speeds and the
    speed controller's duty a flight starts armed with, which are those of a
    hover at the charge it was built for. A flight that starts disarmed, as under
    a mission, has none, and flies as a diagram built at ``soc`` does, bit for
    bit.

    Args
    ----
    context : jaxonomy context
        Of the diagram that holds ``propulsion``.
    propulsion : ElectricPropulsion
        The block.
    soc : float
        State of charge, in ``[0, 1]`` (checked when it is concrete).

    Raises
    ------
    JaxterityError
        If a concrete ``soc`` is outside ``[0, 1]``.

    Frame
    -----
    n/a.

    Units
    -----
    state of charge, 1.
    """
    require(
        "set_soc: soc",
        soc,
        lambda v: np.isfinite(v) & (v >= 0.0) & (v <= 1.0),
        "in [0, 1]",
    )
    block = context[propulsion.system_id]
    state = block.continuous_state.at[propulsion.n_units].set(_array(soc))
    return context.with_subcontext(
        propulsion.system_id, block.with_continuous_state(state)
    )


class SpeedController(_Powered):
    """Speed commands to duty ratios: a feed-forward map and a proportional loop.

    ``d = duty_for_speed(ω_cmd, V) + gain (ω_cmd − ω)``, clipped to ``[0, 1]``,
    sampled at ``rate_hz`` and applied from the next sample on. A command of 0
    gives duty 0. The feed-forward map assumes sea-level density, which the
    proportional loop makes up for in part: at other densities the speed
    settles slightly off the command, and a flight loop's integrators take up
    the difference.

    Inputs ``speed_command`` (rad/s, ``n``), ``speeds`` (rad/s, ``n``, as a
    controller measures them) and ``voltage`` (V); output ``duty`` (``n``).

    Args
    ----
    unit : PropulsionSpec
        The motor the feed-forward map is computed for.
    n_units : int
        How many units.
    gain : float
        Duty per rad/s of speed error (dynamic parameter ``gain``). The default
        gives the X500 entry's units a speed time constant of about 12 ms.
    rate_hz : float
        Sample rate.
    duty0 : array-like ``(n,)`` or None
        Duty applied until the first sample takes effect (default 0).
    name : str
        Block name.

    Raises
    ------
    JaxterityError
        If ``rate_hz`` is not positive.

    Frame
    -----
    shaft.

    Units
    -----
    rad/s, V, Hz.

    Examples
    --------
    >>> from jaxterity.zoo import x500
    >>> controller = SpeedController(x500.propulsion())
    >>> controller.dt
    0.001
    """

    def __init__(
        self,
        unit: PropulsionSpec,
        n_units: int = 4,
        *,
        gain: float = 2.0e-3,
        rate_hz: float = 1000.0,
        duty0=None,
        name: str = "speed_controller",
    ):
        super().__init__(name=name)
        if not rate_hz > 0:
            raise JaxterityError(f"{name}: rate_hz must be > 0, got {rate_hz}.")
        self.dt = 1.0 / float(rate_hz)
        self._declare(unit)
        self.declare_dynamic_parameter("gain", _array(gain))
        duty0 = jnp.zeros(n_units) if duty0 is None else _array(duty0)
        for port in ("speed_command", "speeds", "voltage"):
            self.declare_input_port(name=port)
        self.declare_discrete_state(default_value=duty0)
        self.declare_periodic_update(self._update, period=self.dt, offset=0.0)
        self.declare_output_port(
            self._duty,
            name="duty",
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
            default_value=duty0,
        )
        declare_units(
            self,
            inputs={"speed_command": "rad/s", "speeds": "rad/s", "voltage": "V"},
            outputs={"duty": "1"},
            parameters={**_UNIT_UNITS, "gain": "s/rad"},
        )

    def _update(self, time, state, command, speeds, voltage, **params):
        feedforward = duty_for_speed(self._unit(params), command, voltage)
        duty = feedforward + params["gain"] * (command - speeds)
        return jnp.where(command > 0.0, jnp.clip(duty, 0.0, 1.0), 0.0)

    def _duty(self, time, state, *inputs, **params):
        return state.discrete_state


__all__ = [
    "SEA_LEVEL_DENSITY",
    "PropulsionSpec",
    "PackSpec",
    "open_circuit_voltage",
    "propeller_thrust",
    "propeller_torque",
    "Circuit",
    "solve_circuit",
    "propulsion_derivative",
    "duty_for_speed",
    "HoverPoint",
    "hover_point",
    "hover_endurance",
    "ElectricPropulsion",
    "set_soc",
    "SpeedController",
]
