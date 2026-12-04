# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""MCP tool for the flight cascade: fly the X500 to a setpoint and report.

The tool is pure JSON in and out. It answers from the nominal X500 entry with
full state feedback (:mod:`jaxterity.flight`), not from a calibrated vehicle,
and says so in its answer.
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


FLIGHT_TOOLS = (flight_x500_response,)

__all__ = ["flight_x500_response", "FLIGHT_TOOLS"]
