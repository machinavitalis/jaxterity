# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The air around the vehicle: its density and its motion.

**Density** is Jaxonomy's standard atmosphere at the field's elevation plus the
vehicle's height (``jaxonomy.library.isa_density``).

**Wind** (:class:`Wind`) is the sum of three parts, evaluated at the vehicle:

- a steady wind that grows with height above ground by a shear law
  (``jaxonomy.library.wind_shear``), ground being the world's ``z = 0``;
- Dryden turbulence of MIL-F-8785C with the handbook's low-altitude scale
  lengths and intensities (``DrydenTurbulence``, ``dryden_low_altitude``),
  taken at one nominal height and airspeed for the whole run;
- an optional "1 − cosine" gust (``DiscreteGust``).

Jaxonomy gives wind in an east-north-up frame; the airframe's world is x north,
y west, z up. :func:`enu_to_world` is the one place that converts.

The speed and direction are dynamic parameters, but the turbulence's
intensities and airspeed and a gust's default bearing and airspeed are derived
from them when the blocks are built: :func:`set_wind` derives them again for a
context, so one built diagram flies many winds.

Not modelled: the gust field's variation over the airframe, turbulence that
changes with the vehicle's height or airspeed, thermals, terrain.

Frame
-----
world (x north, y west, z up).

Units
-----
m, s, m/s, kg/m³; directions in rad, clockwise from north, naming where the
wind comes *from*.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxonomy.framework.leaf_system import LeafSystem
from jaxonomy.library import (
    DiscreteGust,
    DrydenTurbulence,
    dryden_low_altitude,
    isa_density,
    wind_shear,
)

from ..errors import JaxterityError
from ..sensors._noise import block_key
from ._units import declare_units
from ._values import require

#: 20 ft: the height at which MIL-F-8785C names the low-altitude wind, m.
_TWENTY_FEET = 6.096
#: Slowest airspeed the turbulence is drawn at, m/s (the block needs one > 0).
_MIN_AIRSPEED = 1.0


def enu_to_world(velocity):
    """An east-north-up vector in the airframe's world frame (x N, y W, z up).

    Args
    ----
    velocity : array-like ``(..., 3)``
        ``[east, north, up]``.

    Returns
    -------
    Array ``(..., 3)``
        ``[north, west, up]``, in the same units.

    Frame
    -----
    in: east-north-up; out: world (x north, y west, z up).

    Units
    -----
    that of the input.

    Examples
    --------
    >>> enu_to_world([1.0, 0.0, 0.0]).tolist()  # eastward is minus west
    [0.0, -1.0, 0.0]
    """
    velocity = jnp.asarray(velocity)
    return jnp.stack([velocity[..., 1], -velocity[..., 0], velocity[..., 2]], axis=-1)


def ned_to_world(vector):
    """A north-east-down vector in the airframe's world frame (x N, y W, z up).

    The same flips take a front-right-down body vector (PX4's body frame) to the
    airframe's front-left-up body frame, see :func:`frd_to_body`.

    Args
    ----
    vector : array-like ``(..., 3)``
        ``[north, east, down]``.

    Returns
    -------
    Array ``(..., 3)``
        ``[north, west, up]``, in the same units.

    Frame
    -----
    in: north-east-down; out: world (x north, y west, z up).

    Units
    -----
    that of the input.

    Examples
    --------
    >>> ned_to_world([0.0, 1.0, 0.0]).tolist()  # eastward is minus west
    [0.0, -1.0, 0.0]
    """
    return jnp.asarray(vector) * jnp.array([1.0, -1.0, -1.0])


def frd_to_body(vector):
    """A front-right-down body vector in the airframe's front-left-up frame.

    Frame
    -----
    in: body front-right-down; out: body front-left-up.

    Units
    -----
    that of the input.
    """
    return jnp.asarray(vector) * jnp.array([1.0, -1.0, -1.0])


def px4_attitude_to_world(quaternion):
    """PX4's attitude (front-right-down body to NED) in the airframe's frames.

    Args
    ----
    quaternion : array-like ``(..., 4)``
        ``(w, x, y, z)``, as ``vehicle_attitude.q``.

    Returns
    -------
    Array ``(..., 4)``
        ``(w, x, y, z)`` from the front-left-up body to the north-west-up world.

    Frame
    -----
    in: FRD body to NED; out: body to world.

    Units
    -----
    dimensionless.
    """
    return jnp.asarray(quaternion) * jnp.array([1.0, 1.0, -1.0, -1.0])


@dataclasses.dataclass(frozen=True)
class Gust:
    """A "1 − cosine" gust that the air carries past the vehicle.

    Args
    ----
    amplitude : float
        Speed the gust adds, m/s; it holds after it has built up.
    length : float
        Distance over which it builds up, m.
    start_time : float
        When it reaches the vehicle, s.
    from_direction : float or None
        Compass bearing it comes from, rad (default: the steady wind's).
    airspeed : float or None
        Speed at which it arrives, m/s (default: the steady wind's at the
        turbulence's nominal height, at least 1 m/s).

    Raises
    ------
    JaxterityError
        If a value is not finite, or ``length`` or ``airspeed`` is not
        positive.

    Frame
    -----
    world.

    Units
    -----
    m, s, m/s, rad.
    """

    amplitude: float
    length: float = 20.0
    start_time: float = 0.0
    from_direction: float | None = None
    airspeed: float | None = None

    def __post_init__(self):
        for name in ("amplitude", "start_time", "from_direction"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise JaxterityError(f"Gust.{name} must be finite, got {value}.")
        for name in ("length", "airspeed"):
            value = getattr(self, name)
            if value is not None and not 0.0 < value < math.inf:
                raise JaxterityError(
                    f"Gust.{name} must be finite and > 0, got {value}."
                )


@dataclasses.dataclass(frozen=True)
class Wind:
    """What the air does around a flight.

    Args
    ----
    speed : float
        Steady wind speed at ``reference_height``, m/s.
    from_direction : float
        Compass bearing the wind comes from, rad clockwise from north: 0 is a
        northerly, π/2 an easterly.
    reference_height : float
        Height of ``speed`` above ground, m.
    law : str
        ``"power"`` or ``"log"``.
    exponent : float
        Of the power law.
    roughness_length : float
        Of the logarithmic law, m.
    turbulence : bool
        Add Dryden turbulence.
    nominal_height : float
        Height above ground the turbulence's lengths, intensities and airspeed
        are taken at, m.
    sample_time : float
        Period of the turbulence samples, s.
    gust : Gust or None
        An added discrete gust.

    Raises
    ------
    JaxterityError
        If ``speed`` or ``exponent`` is negative, a height, length or time is
        not positive, ``law`` is unknown or a value is not finite.

    Frame
    -----
    world.

    Units
    -----
    m, s, m/s, rad.

    Examples
    --------
    >>> wind = Wind(speed=5.0)
    >>> round(float(turbulence_parameters(wind)["sigma_w"]), 3)  # m/s
    0.466
    """

    speed: float
    from_direction: float = 0.0
    reference_height: float = 10.0
    law: str = "power"
    exponent: float = 1.0 / 7.0
    roughness_length: float = 0.03
    turbulence: bool = True
    nominal_height: float = 10.0
    sample_time: float = 0.01
    gust: Gust | None = None

    def __post_init__(self):
        for name in ("speed", "exponent"):
            if not 0.0 <= getattr(self, name) < math.inf:
                raise JaxterityError(
                    f"Wind.{name} must be finite and >= 0, got {getattr(self, name)}."
                )
        for name in (
            "reference_height",
            "roughness_length",
            "nominal_height",
            "sample_time",
        ):
            if not 0.0 < getattr(self, name) < math.inf:
                raise JaxterityError(
                    f"Wind.{name} must be finite and > 0, got {getattr(self, name)}."
                )
        if not math.isfinite(self.from_direction):
            raise JaxterityError(
                f"Wind.from_direction must be finite, got {self.from_direction}."
            )
        if self.law not in ("power", "log"):
            raise JaxterityError(
                f"Wind.law must be 'power' or 'log', got {self.law!r}."
            )

    def steady(self, height) -> jax.Array:
        """The steady wind at ``height`` above ground, world frame, m/s.

        Frame
        -----
        world.

        Units
        -----
        m/s.
        """
        return enu_to_world(
            wind_shear(
                height,
                self.speed,
                self.reference_height,
                self.from_direction,
                self.law,
                self.exponent,
                self.roughness_length,
            )
        )


def _speed_at(wind: Wind, height: float) -> float:
    return float(np.linalg.norm(np.asarray(wind.steady(height))))


def turbulence_parameters(wind: Wind) -> dict:
    """The Dryden lengths, intensities and airspeed :class:`Wind` uses.

    Returns
    -------
    dict
        ``sigma_u``, ``sigma_v``, ``sigma_w`` (m/s), ``length_u``,
        ``length_v``, ``length_w`` (m) and ``airspeed`` (m/s).

    Frame
    -----
    turbulence axes (u along the steady wind, w up).

    Units
    -----
    m, m/s.
    """
    parameters = {
        name: float(value)
        for name, value in dryden_low_altitude(
            wind.nominal_height, _speed_at(wind, _TWENTY_FEET)
        ).items()
    }
    parameters["airspeed"] = max(_speed_at(wind, wind.nominal_height), _MIN_AIRSPEED)
    return parameters


def _toward(from_direction):
    """Unit vector the air moves along, east-north-up."""
    return jnp.stack(
        [
            -jnp.sin(from_direction),
            -jnp.cos(from_direction),
            jnp.zeros_like(from_direction),
        ]
    )


class WindAtVehicle(LeafSystem):
    """The wind where the vehicle is: shear, turbulence and gust, in one frame.

    Inputs ``q`` (7, a floating base's position and quaternion), then, if
    enabled, ``turbulence`` (3, m/s: along the steady wind, across it to the
    left of where it blows, up) and ``gust`` (m/s). Output ``wind`` (3, world,
    m/s).

    The shear's ``speed``, ``from_direction``, ``reference_height``,
    ``exponent`` and ``roughness_length`` and the gust's
    ``gust_from_direction`` are dynamic parameters.

    Args
    ----
    wind : Wind
        The setting.
    turbulence, gust : bool
        Whether the block has those inputs.
    name : str
        Block name.

    Frame
    -----
    world (x north, y west, z up).

    Units
    -----
    m, m/s, rad.
    """

    def __init__(
        self,
        wind: Wind,
        *,
        turbulence: bool = False,
        gust: bool = False,
        name: str = "wind_at_vehicle",
    ):
        super().__init__(name=name)
        self._law = wind.law
        self._turbulence, self._gust = bool(turbulence), bool(gust)
        direction = wind.from_direction
        if wind.gust is not None and wind.gust.from_direction is not None:
            direction = wind.gust.from_direction
        for parameter, value in (
            ("speed", wind.speed),
            ("from_direction", wind.from_direction),
            ("reference_height", wind.reference_height),
            ("exponent", wind.exponent),
            ("roughness_length", wind.roughness_length),
            ("gust_from_direction", direction),
        ):
            self.declare_dynamic_parameter(parameter, jnp.asarray(value, dtype=float))
        inputs = ["q"] + ["turbulence"] * self._turbulence + ["gust"] * self._gust
        for port in inputs:
            self.declare_input_port(name=port)
        self.declare_output_port(self._wind, name="wind", default_value=jnp.zeros(3))
        declare_units(
            self,
            inputs={p: "m/s" for p in inputs if p != "q"},
            outputs={"wind": "m/s"},
            parameters={
                "speed": "m/s",
                "from_direction": "rad",
                "reference_height": "m",
                "roughness_length": "m",
                "exponent": "1",
                "gust_from_direction": "rad",
            },
        )

    def _wind(self, time, state, q, *parts, **params):
        direction = params["from_direction"]
        total = wind_shear(
            q[2],
            params["speed"],
            params["reference_height"],
            direction,
            self._law,
            params["exponent"],
            params["roughness_length"],
        )
        parts = list(parts)
        if self._turbulence:
            u, v, w = parts.pop(0)
            along = _toward(direction)
            up = jnp.array([0.0, 0.0, 1.0])
            total = total + u * along + v * jnp.cross(up, along) + w * up
        if self._gust:
            total = total + parts.pop(0) * _toward(params["gust_from_direction"])
        return enu_to_world(total)


class WindBlocks(NamedTuple):
    """The blocks :func:`add_wind` adds."""

    wind: WindAtVehicle  #: its output port is the wind
    turbulence: Any  #: ``DrydenTurbulence`` or None
    gust: Any  #: ``DiscreteGust`` or None


def add_wind(builder, wind: Wind, q) -> WindBlocks:
    """Add the blocks of a :class:`Wind` to ``builder``.

    Args
    ----
    builder : jaxonomy.DiagramBuilder
        Receives the blocks.
    wind : Wind
        The setting.
    q : OutputPort
        A floating base's ``q``, for the vehicle's height.

    Returns
    -------
    WindBlocks
        ``wind.output_ports[0]`` is the wind at the vehicle, world frame.

    Frame
    -----
    world.

    Units
    -----
    m/s.
    """
    turbulence = gust = None
    parameters = turbulence_parameters(wind)
    if wind.turbulence:
        turbulence = builder.add(
            DrydenTurbulence(wind.sample_time, seed=0, name="turbulence", **parameters)
        )
    if wind.gust is not None:
        airspeed = wind.gust.airspeed
        gust = builder.add(
            DiscreteGust(
                amplitude=float(wind.gust.amplitude),
                length=float(wind.gust.length),
                airspeed=float(
                    parameters["airspeed"] if airspeed is None else airspeed
                ),
                start_time=float(wind.gust.start_time),
                name="gust",
            )
        )
    mix = builder.add(
        WindAtVehicle(wind, turbulence=turbulence is not None, gust=gust is not None)
    )
    sources = [q] + [b.output_ports[0] for b in (turbulence, gust) if b is not None]
    for source, port in zip(sources, mix.input_ports):
        builder.connect(source, port)
    return WindBlocks(mix, turbulence, gust)


def _steady_speed(height, speed, shear, direction, law):
    """Speed of the steady wind at ``height``, from the shear law, m/s."""
    return jnp.linalg.norm(
        wind_shear(
            height,
            speed,
            shear["reference_height"],
            direction,
            law,
            shear["exponent"],
            shear["roughness_length"],
        )
    )


def set_wind(
    context, blocks: WindBlocks, wind: Wind, *, speed=None, from_direction=None
):
    """``context`` with the wind's speed and direction changed.

    One call sets what the speed and direction mean to every block built by
    :func:`add_wind`, so one built diagram flies any wind: the steady wind's
    ``speed`` and ``from_direction``; the Dryden turbulence's intensities and
    airspeed, which :func:`turbulence_parameters` takes from the speed at the
    heights the setting names; and, when the gust names no bearing or airspeed
    of its own, the gust's, which then follow the steady wind. The turbulence's
    lengths depend on its nominal height alone and stay. The result is
    traceable, so ``jax.vmap`` and ``jax.grad`` run over ``speed`` and
    ``from_direction``.

    The turbulence and the gust are the diagram's, not the shear's: setting
    the shear block's ``speed`` or ``from_direction`` parameter by itself
    leaves them at the values they were built with.

    Args
    ----
    context : jaxonomy context
        Of the diagram that holds the blocks.
    blocks : WindBlocks
        From :func:`add_wind` (``system.wind_blocks`` of a
        :func:`~jaxterity.flight.quadrotor_system` built with a :class:`Wind`).
    wind : Wind
        The setting the blocks were built from: it names the height the
        turbulence is taken at and which of the gust's bearing and airspeed
        follow the steady wind.
    speed : float or None
        Steady wind speed at the setting's ``reference_height``, m/s; None
        keeps the context's.
    from_direction : float or None
        Compass bearing the wind comes from, rad clockwise from north; None
        keeps the context's.

    Returns
    -------
    context
        Equal to the input where nothing is given. For a concrete ``speed`` the
        turbulence's values agree with those of a diagram built at that speed to
        rounding (some 1e-14 of their value), not bit for bit.

    Raises
    ------
    JaxterityError
        If a concrete ``speed`` is negative or not finite, a concrete
        ``from_direction`` is not finite, or the blocks hold a gust that ``wind``
        does not describe.

    Frame
    -----
    world.

    Units
    -----
    m/s, rad.
    """
    if speed is None and from_direction is None:
        return context
    require(
        "set_wind: speed",
        speed,
        lambda v: np.isfinite(v) & (v >= 0.0),
        "finite and >= 0",
    )
    require("set_wind: from_direction", from_direction, np.isfinite, "finite")
    mix = blocks.wind
    shear = context[mix.system_id].parameters
    speed = shear["speed"] if speed is None else jnp.asarray(speed, dtype=float)
    direction = (
        shear["from_direction"]
        if from_direction is None
        else jnp.asarray(from_direction, dtype=float)
    )
    updates: dict = {mix: {"speed": speed, "from_direction": direction}}
    airspeed = jnp.maximum(
        _steady_speed(wind.nominal_height, speed, shear, direction, mix._law),
        _MIN_AIRSPEED,
    )
    if blocks.turbulence is not None:
        built = dryden_low_altitude(
            wind.nominal_height,
            _steady_speed(_TWENTY_FEET, speed, shear, direction, mix._law),
        )
        updates[blocks.turbulence] = {
            "airspeed": airspeed,
            **{k: built[k] for k in ("sigma_u", "sigma_v", "sigma_w")},
        }
    if blocks.gust is not None:
        own = wind.gust
        if own is None:
            raise JaxterityError(
                "set_wind: the blocks hold a gust and this Wind setting has none. "
                "Fix: the Wind the blocks were built from."
            )
        if own.from_direction is None:
            updates[mix]["gust_from_direction"] = direction
        if own.airspeed is None:
            updates[blocks.gust] = {"airspeed": airspeed}
    for block, values in updates.items():
        leaf = context[block.system_id].with_parameters(values)
        context = context.with_subcontext(block.system_id, leaf)
    return context


def seed_turbulence(context, turbulence, key=None):
    """``context`` with the turbulence's gust stream taken from ``key``.

    The block's stream is the key folded with the block's name, as the sampled
    sensors' are; its start is a draw of the filters' stationary state from
    that stream. One key always gives the same gusts, so a flight is
    reproduced from its key alone, and two keys give independent gusts:
    ``jax.random.PRNGKey(k)`` and ``PRNGKey(k + 1)`` are as independent as any
    two keys.

    ``key`` may be traced: under ``jax.vmap`` over keys one context flies a
    different gust history per member, each the one :meth:`QuadrotorSystem.
    context` gives for that key.

    Args
    ----
    context : jaxonomy context
        Of the diagram that holds ``turbulence``.
    turbulence : DrydenTurbulence
        The block, from :class:`WindBlocks`.
    key : jax.random.PRNGKey or None
        The flight's key, raw (``PRNGKey(seed)``) or typed
        (``jax.random.key(seed)``); None is ``PRNGKey(0)``.

    Frame
    -----
    turbulence axes.

    Units
    -----
    dimensionless.
    """
    seed = jax.random.randint(
        block_key(key, turbulence.name), (), 0, np.iinfo(np.int32).max
    )
    try:
        state = turbulence.rng_state_for_seed(int(seed))
    except jax.errors.ConcretizationTypeError:
        state = _turbulence_start(context[turbulence.system_id].discrete_state, seed)
    block = context[turbulence.system_id].with_discrete_state(state)
    return context.with_subcontext(turbulence.system_id, block)


def _turbulence_start(state, seed):
    """``turbulence.rng_state_for_seed(seed)`` for a traced ``seed``.

    The engine's method takes a Python integer. This is the same draw on a
    traced one in ``[0, 2**31)``: the key ``PRNGKey(seed)`` makes, split once,
    and the filters' stationary state at unit intensity from the subkey, in
    the block's ``state`` (its discrete state on a context).
    A test holds the two equal, bit for bit.
    """
    raw = jnp.stack([jnp.zeros((), jnp.uint32), jnp.asarray(seed).astype(jnp.uint32)])
    key, subkey = jax.random.split(raw)
    z = jax.random.normal(subkey, (5,))
    r = np.sqrt(0.5)
    x = jnp.stack(
        [
            z[0],
            r * z[1],
            0.5 * r * (z[1] + z[2]),
            r * z[3],
            0.5 * r * (z[3] + z[4]),
        ]
    )
    return state._replace(key=key, x=x)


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
        if not math.isfinite(float(field_elevation)):
            raise JaxterityError(f"{name}: field_elevation must be finite.")
        self.declare_dynamic_parameter(
            "field_elevation", jnp.asarray(field_elevation, dtype=float)
        )
        self.declare_input_port(name="q")
        self.declare_output_port(
            self._density, name="density", default_value=jnp.asarray(1.225)
        )
        declare_units(
            self, outputs={"density": "kg/m^3"}, parameters={"field_elevation": "m"}
        )

    def _density(self, time, state, q, **params):
        return isa_density(params["field_elevation"] + q[2])


__all__ = [
    "AirData",
    "Gust",
    "Wind",
    "WindAtVehicle",
    "WindBlocks",
    "add_wind",
    "enu_to_world",
    "seed_turbulence",
    "set_wind",
    "turbulence_parameters",
]
