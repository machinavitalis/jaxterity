# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""MCP tools for flight: the X500 to a setpoint, hover, mission, calibration.

Each tool is pure JSON in and out. It answers by simulating the nominal X500
entry (:mod:`jaxterity.flight`), not a calibrated vehicle, and says so in its
answer.
"""

from __future__ import annotations

import functools
from typing import Any, Sequence

import numpy as np

from ..errors import JaxterityError

#: Longest flight one call simulates, s.
_MAX_DURATION_S = 60.0


@functools.lru_cache(maxsize=1)
def _vehicle():
    """One diagram per server process: later calls change only its setpoints."""
    from ..flight import quadrotor_diagram, x500_airframe

    return quadrotor_diagram(x500_airframe(), position_setpoint=[0.0, 0.0, 0.0])


def _triple(value: Sequence[float], name: str) -> np.ndarray:
    out = np.asarray(value, dtype=float)
    if out.shape != (3,) or not np.all(np.isfinite(out)):
        raise JaxterityError(f"{name} must be three finite numbers, got {value}.")
    return out


def flight_x500_response(
    position_m: list[float],
    yaw_deg: float = 0.0,
    duration_s: float = 5.0,
    wind_mps: list[float] | None = None,
    force_n: list[float] | None = None,
) -> dict[str, Any]:
    """Fly the X500 from a level hover at the origin to a position and heading.

    Simulates the cascaded controller on the nominal X500 (full state feedback,
    no estimator, not a calibrated vehicle) and reports how it got there.

    Args
    ----
    position_m : list of 3 floats
        World position to fly to and hold, m (x, y, z; z up).
    yaw_deg : float
        Heading to hold, degrees about world up.
    duration_s : float
        Length of the flight, s, at most 60.
    wind_mps : list of 3 floats, optional
        Velocity of the air, world axes, m/s.
    force_n : list of 3 floats, optional
        A constant extra force on the vehicle, world axes, N.

    Returns
    -------
    dict
        ``final_position_m``, ``final_error_m``, ``final_yaw_deg``;
        ``overshoot_fraction`` and ``settling_time_s`` (to within 2 % of the
        distance flown; ``None`` if it is not inside at the end, and both
        ``None`` for a hover); ``max_error_m``; ``saturated`` (whether any rotor
        hit a bound); ``vehicle``.

    Examples
    --------
    >>> out = flight_x500_response([1.0, 0.0, 0.0], duration_s=4.0)
    >>> out["settling_time_s"] < 3.0, out["saturated"]
    (True, False)
    """
    import jax.numpy as jnp
    import jaxonomy
    from jaxonomy import SimulatorOptions

    target = _triple(position_m, "position_m")
    wind = _triple((0, 0, 0) if wind_mps is None else wind_mps, "wind_mps")
    force = _triple((0, 0, 0) if force_n is None else force_n, "force_n")
    if not np.isfinite(yaw_deg):
        raise JaxterityError(f"yaw_deg must be a finite number, got {yaw_deg}.")
    if not 0.0 < duration_s <= _MAX_DURATION_S:
        raise JaxterityError(
            f"duration_s must be in (0, {_MAX_DURATION_S:g}], got {duration_s}."
        )
    diagram, blocks = _vehicle()
    context = diagram.create_context()
    for block, value in (
        (blocks.position_setpoint, target),
        (blocks.yaw_setpoint, np.radians(float(yaw_deg))),
        (blocks.wind, wind),
        (blocks.disturbance, np.concatenate([force, np.zeros(3)])),
    ):
        sub = context[block.system_id].with_parameter("value", jnp.asarray(value))
        context = context.with_subcontext(block.system_id, sub)
    result = jaxonomy.simulate(
        diagram,
        context,
        (0.0, float(duration_s)),
        options=SimulatorOptions(
            math_backend="jax",
            ode_solver_method="rk4",
            max_minor_step_size=1e-3,
            save_time_series=True,
        ),
        recorded_signals={
            "q": blocks.body.output_ports[0],
            "saturation": blocks.allocator.output_ports[1],
        },
    )
    time = np.asarray(result.time)
    q = np.asarray(result.outputs["q"])
    error = np.linalg.norm(q[:, :3] - target, axis=1)
    distance = float(np.linalg.norm(target))
    overshoot = settling = None
    if distance > 1e-6:
        along = q[:, :3] @ target / distance
        overshoot = max(0.0, float(along.max() / distance - 1.0))
        outside = np.flatnonzero(error > 0.02 * distance)
        if outside.size == 0:
            settling = 0.0
        elif outside[-1] + 1 < time.size:
            settling = float(time[outside[-1] + 1])
    w, x, y, z = q[-1, 3:7]
    return {
        "vehicle": "zoo x500, nominal parameters, full state feedback",
        "final_position_m": [float(v) for v in q[-1, :3]],
        "final_error_m": float(error[-1]),
        "final_yaw_deg": float(
            np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        ),
        "overshoot_fraction": overshoot,
        "settling_time_s": settling,
        "max_error_m": float(error.max()),
        "saturated": bool(np.any(np.asarray(result.outputs["saturation"]))),
    }


def flight_x500_hover_power(
    soc: float = 1.0,
    soc_end: float = 0.2,
    field_elevation_m: float = 0.0,
) -> dict[str, Any]:
    """The X500's hover point on its electric propulsion model, and endurance.

    Nominal values and an illustrative pack: not a calibrated vehicle, and not
    compared with a flight.

    Args
    ----
    soc : float
        State of charge the hover is taken at, in ``(0, 1]``.
    soc_end : float
        Charge at which the hover ends, below ``soc``.
    field_elevation_m : float
        Height above mean sea level, m; it sets the air density.

    Returns
    -------
    dict
        ``rotor_speed_rad_s``, ``duty``, ``motor_current_a``,
        ``pack_current_a``, ``pack_voltage_v``, ``power_w``,
        ``air_density_kg_m3``, ``endurance_s`` (quasi-static, from ``soc`` to
        ``soc_end``) and ``vehicle``.

    Examples
    --------
    >>> out = flight_x500_hover_power()
    >>> 0.4 < out["duty"] < 0.8, out["endurance_s"] > 300.0
    (True, True)
    """
    from jaxonomy.library import isa_density

    from ..flight import hover_endurance, hover_point
    from ..zoo import x500

    if not 0.0 <= soc_end < soc <= 1.0:
        raise JaxterityError(
            f"need 0 <= soc_end < soc <= 1, got soc={soc}, soc_end={soc_end}."
        )
    if not -500.0 <= field_elevation_m <= 6000.0:
        raise JaxterityError(
            f"field_elevation_m must be in [-500, 6000], got {field_elevation_m}."
        )
    density = float(isa_density(float(field_elevation_m)))
    unit, pack = x500.propulsion(), x500.battery()
    thrust = x500.MASS * 9.81 / 4.0
    point = hover_point(unit, pack, thrust, soc=soc, density=density)
    if not 0.0 < float(point.duty) < 1.0:
        raise JaxterityError(
            f"the pack cannot hover the X500 at soc={soc}, "
            f"field_elevation_m={field_elevation_m}."
        )
    endurance = hover_endurance(
        unit, pack, thrust, soc_start=soc, soc_end=soc_end, density=density
    )
    return {
        "vehicle": "zoo x500, nominal parameters, illustrative pack",
        "rotor_speed_rad_s": float(point.speed),
        "duty": float(point.duty),
        "motor_current_a": float(point.motor_current),
        "pack_current_a": float(point.current),
        "pack_voltage_v": float(point.voltage),
        "power_w": float(point.power),
        "air_density_kg_m3": density,
        "endurance_s": float(endurance),
    }


#: Longest mission one call simulates, s.
_MAX_MISSION_S = 180.0


def flight_x500_mission(
    waypoints_m: list[list[float]] | None = None,
    wind_mps: float = 0.0,
    wind_from_deg: float = 0.0,
    soc: float = 1.0,
    gnss_dropout_s: list[float] | None = None,
    geofence_radius_m: float = 60.0,
    seed: int = 0,
    duration_s: float = 60.0,
) -> dict[str, Any]:
    """Fly the electric X500 through a mission and report the flight record.

    The whole aircraft in simulation: propulsion units on one pack, sensors and
    a state estimator, optional wind with turbulence, and the flight manager
    with its failsafes. Nominal values, illustrative sensor errors, pack and
    mission numbers; nothing compared with a flight. A call takes tens of
    seconds.

    Args
    ----
    waypoints_m : list of [x, y, z], optional
        Positions relative to home, none below it, m (x north, y west, z up);
        default three points within 25 m.
    wind_mps : float
        Mean wind at 10 m, m/s, with shear and turbulence; 0 is still air.
    wind_from_deg : float
        Direction the wind blows from, clockwise from north (the compass
        convention), degrees.
    soc : float
        State of charge at take-off, in ``(0, 1]``.
    gnss_dropout_s : [start, end], optional
        A window without GNSS fixes, s; an ``end`` beyond the flight is never.
    geofence_radius_m : float
        Horizontal distance from home beyond which the vehicle returns, while
        it is flying the waypoints.
    seed : int
        Seed of every random source.
    duration_s : float
        Simulated time, s, at most 180.

    Returns
    -------
    dict
        ``transitions`` (``time_s``, ``from``, ``to``, ``cause``,
        ``waypoint``), ``landed``, ``distance_from_home_m``, ``final_soc``,
        ``max_distance_m``, ``max_height_m``, ``saturated`` (whether any rotor
        was asked for more than it gives while armed) and ``vehicle``.

    Examples
    --------
    >>> out = flight_x500_mission(duration_s=2.0)  # doctest: +SKIP
    >>> out["transitions"][0]["cause"]  # doctest: +SKIP
    'START'
    """
    import jax
    import jaxonomy
    from jaxonomy import SimulatorOptions
    from jaxonomy.simulation.types import ResultsMode, ResultsOptions

    from ..flight import (
        Mission,
        Mode,
        SensorSettings,
        Wind,
        quadrotor_system,
        x500_airframe,
    )
    from ..zoo import x500

    if not 0.0 < duration_s <= _MAX_MISSION_S:
        raise JaxterityError(
            f"duration_s must be in (0, {_MAX_MISSION_S:g}], got {duration_s}."
        )
    if not 0.0 < soc <= 1.0:
        raise JaxterityError(f"soc must be in (0, 1], got {soc}.")
    if not (0.0 <= wind_mps <= 15.0 and np.isfinite(wind_from_deg)):
        raise JaxterityError(
            f"wind_mps must be in [0, 15] and wind_from_deg finite, got "
            f"{wind_mps} and {wind_from_deg}."
        )
    mission_arguments: dict[str, Any] = {"geofence_radius": float(geofence_radius_m)}
    if waypoints_m is not None:
        mission_arguments["waypoints"] = [
            _triple(w, "each of waypoints_m") for w in waypoints_m
        ]
    dropouts: tuple[tuple[float, float], ...] = ()
    if gnss_dropout_s is not None:
        window = np.asarray(gnss_dropout_s, dtype=float)
        if window.shape != (2,) or not 0.0 <= window[0] < window[1]:
            raise JaxterityError(
                f"gnss_dropout_s must be [start, end], got {gnss_dropout_s}."
            )
        dropouts = ((float(window[0]), float(window[1])),)
    wind: Any = (0.0, 0.0, 0.0)
    if wind_mps > 0.0:
        # The library's azimuth is from north towards east, as the compass's.
        wind = Wind(float(wind_mps), from_direction=float(np.radians(wind_from_deg)))
    system = quadrotor_system(
        x500_airframe(),
        x500.propulsion(),
        x500.battery(),
        mission=Mission(**mission_arguments),
        sensors=SensorSettings(gnss_dropouts=dropouts),
        wind=wind,
        soc0=float(soc),
    )
    manager = {port.name: port for port in system.manager.output_ports}
    result = jaxonomy.simulate(
        system.diagram,
        system.context(jax.random.PRNGKey(int(seed))),
        (0.0, float(duration_s)),
        options=SimulatorOptions(
            math_backend="jax",
            ode_solver_method="rk4",
            max_minor_step_size=1e-3,
            max_major_steps=int(duration_s * 1000) + 10,
        ),
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=0.0025
        ),
        recorded_signals={
            "q": system.body.output_ports[0],
            "mode": manager["mode"],
            "saturation": system.allocator.output_ports[1],
            "soc": system.propulsion.output_ports[1],
        },
        postprocess=False,
    )
    time = np.asarray(result.time)
    kept = np.isfinite(time)
    out = {name: np.asarray(v)[kept] for name, v in result.outputs.items()}
    q = out["q"]
    armed = out["mode"] != Mode.DISARMED
    entries = system.transitions(result.context)
    return {
        "vehicle": "zoo x500, nominal parameters, simulated sensors and pack",
        "transitions": [
            {
                "time_s": entry.time_ns / 1e9,
                "from": entry.source.name,
                "to": entry.dest.name,
                "cause": entry.cause.name,
                "waypoint": entry.waypoint,
            }
            for entry in entries
        ],
        "landed": bool(entries) and entries[-1].cause.name == "TOUCHDOWN",
        "distance_from_home_m": float(np.linalg.norm(q[-1, :2])),
        "final_soc": float(out["soc"][-1]),
        "max_distance_m": float(np.linalg.norm(q[:, :2], axis=1).max()),
        "max_height_m": float(q[:, 2].max()),
        "saturated": bool(np.any(out["saturation"][armed])),
    }


#: The factors on nominal one call may plant: what the identification flight
#: still flies, with room for the motors.
_PLANT_RANGES = {
    "thrust_constant": (0.9, 1.2),
    "torque_constant": (0.8, 1.2),
    "motor_inertia": (0.6, 1.6),
    "drag_coefficient": (0.5, 2.5),
    "inertia": (0.8, 1.25),
    "pack_resistance": (0.5, 1.5),
}


def flight_x500_calibration(
    thrust_constant: float = 0.92,
    torque_constant: float = 1.10,
    motor_inertia: float = 1.40,
    drag_coefficient: float = 2.0,
    inertia: float = 1.15,
    pack_resistance: float = 1.30,
    seed: int = 0,
) -> dict[str, Any]:
    """Plant values on the X500, fly the identification flight, and fit them.

    All simulation: shows what the multirotor recipe recovers, from which a
    real flight's numbers may differ. Not a calibration of any vehicle. Each
    argument but ``seed`` multiplies a nominal value of the vehicle that flies;
    the controllers keep the nominal ones. A call takes tens of seconds.

    Args
    ----
    thrust_constant : float
        In ``[0.9, 1.2]``.
    torque_constant : float
        In ``[0.8, 1.2]``.
    motor_inertia : float
        Rotating inertia of motor and propeller (the motor lag), ``[0.6, 1.6]``.
    drag_coefficient : float
        Rotor drag, ``[0.5, 2.5]``.
    inertia : float
        All three principal inertias, ``[0.8, 1.25]``.
    pack_resistance : float
        ``[0.5, 1.5]``.
    seed : int
        Seeds the sensor noise.

    Returns
    -------
    dict
        ``parameters``: per name ``planted``, ``fitted``, ``interval95`` and
        ``unit``; ``warnings``; ``held_out``: the root-mean-square errors of the
        ``nominal`` and ``fitted`` models on a second, different flight
        (``position_m``, ``attitude_rad``, ``pack_voltage_v``,
        ``rotor_speed_rad_s``); and ``vehicle``.

    Examples
    --------
    >>> out = flight_x500_calibration()  # doctest: +SKIP
    """
    import jax

    from ..calibrate.multirotor import (
        multirotor_prediction_error,
        simulate_identification_flight,
    )
    from ..flight import validation_plan, x500_airframe
    from ..sysid import (
        MULTIROTOR_PARAMETERS,
        MultirotorRecipe,
        SysidResult,
        fitted_multirotor,
    )
    from ..zoo import x500

    factors = {
        "thrust_constant": thrust_constant,
        "torque_constant": torque_constant,
        "motor_inertia": motor_inertia,
        "drag_coefficient": drag_coefficient,
        "inertia": inertia,
        "pack_resistance": pack_resistance,
    }
    for name, (low, high) in _PLANT_RANGES.items():
        if not low <= factors[name] <= high:
            raise JaxterityError(
                f"{name} must be a factor in [{low}, {high}], got {factors[name]}."
            )
    if not 0 <= seed < 2**31:
        raise JaxterityError(f"seed must be in [0, 2**31), got {seed}.")
    airframe, unit, pack = x500_airframe(), x500.propulsion(), x500.battery()
    nominal = {
        "thrust_constant": float(np.mean(np.asarray(airframe.rotors.k_f))),
        "torque_constant": float(np.mean(np.asarray(airframe.rotors.k_m))),
        "motor_inertia": float(unit.inertia),
        "drag_coefficient": float(airframe.drag_coefficient),
        "inertia_xx": float(airframe.inertia[0]),
        "inertia_yy": float(airframe.inertia[1]),
        "inertia_zz": float(airframe.inertia[2]),
        "pack_resistance": float(pack.resistance),
    }
    truth = {
        name: value * factors["inertia" if name.startswith("inertia") else name]
        for name, value in nominal.items()
    }
    plant = fitted_multirotor(SysidResult(fitted=truth), airframe, unit, pack)

    def fly(key, **kwargs):
        return simulate_identification_flight(
            airframe,
            unit,
            pack,
            plant=plant[0],
            plant_propulsion=plant[1],
            plant_battery=plant[2],
            key=key,
            **kwargs,
        )

    key = jax.random.PRNGKey(seed)
    recipe = MultirotorRecipe(airframe, unit, pack)
    result = recipe(fly(key), airframe.robot)
    held = fly(jax.random.fold_in(key, 1), plan=validation_plan())

    def errors(model):
        found = multirotor_prediction_error(held, *model)
        return {
            "position_m": found.position,
            "attitude_rad": found.attitude,
            "pack_voltage_v": found.voltage,
            "rotor_speed_rad_s": found.rotor_speed,
        }

    interval = result.interval(0.95)
    assert interval is not None  # the recipe always gives variances
    return {
        "vehicle": "zoo x500 with planted values, simulated; no real vehicle",
        "parameters": {
            name: {
                "planted": truth[name],
                "fitted": float(value),
                "interval95": list(interval[name]),
                "unit": MULTIROTOR_PARAMETERS[name],
            }
            for name, value in result.fitted.items()
        },
        "warnings": list(result.warnings),
        "held_out": {
            "nominal": errors((airframe, unit, pack)),
            "fitted": errors(fitted_multirotor(result, airframe, unit, pack)),
        },
    }


FLIGHT_TOOLS = (
    flight_x500_response,
    flight_x500_hover_power,
    flight_x500_mission,
    flight_x500_calibration,
)

__all__ = [
    "flight_x500_response",
    "flight_x500_hover_power",
    "flight_x500_mission",
    "flight_x500_calibration",
    "FLIGHT_TOOLS",
]
