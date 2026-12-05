# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Calibrating a multirotor from its own flight.

:func:`simulate_identification_flight` flies a
:class:`~jaxterity.flight.ManoeuvrePlan` in simulation, on a vehicle whose true
parameters may differ from the ones its controllers were designed for, and
records the :class:`~jaxterity.data.MultirotorTelemetry` that
:class:`~jaxterity.sysid.MultirotorRecipe` fits.
:func:`multirotor_prediction_error` then holds a model to a flight the fit never
saw.

Everything here is simulation: it shows that planted values are recovered, not
that any real vehicle is calibrated.

Frame
-----
world (x north, y west, z up), body (front, left, up).

Units
-----
SI.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
from jaxonomy import SimulatorOptions
from jaxonomy.simulation.types import ResultsMode, ResultsOptions

from ..actuators.rotor import rotor_drag_wrench, rotor_wrench
from ..data.schema import MultirotorTelemetry
from ..errors import CalibrationError
from ..flight.excitation import ManoeuvrePlan, identification_plan
from ..flight.navigation import SensorSettings
from ..flight.propulsion import PackSpec, PropulsionSpec, open_circuit_voltage
from ..flight.quadrotor import Airframe
from ..flight.system import quadrotor_system
from ..robot._rotation import quat_to_matrix

_GRAVITY = 9.80665


@dataclasses.dataclass(frozen=True)
class EscNoise:
    """The errors of the speed controllers' and the power module's readings.

    Illustrative values, the standard deviation of each sample; the inertial
    sensors' errors are :class:`~jaxterity.flight.SensorSettings`.

    Args
    ----
    rotor_speed : float
        rad/s.
    motor_current : float
        A.
    pack_voltage : float
        V.
    pack_current : float
        A.

    Frame
    -----
    n/a.

    Units
    -----
    rad/s, A, V, A.
    """

    rotor_speed: float = 1.0
    motor_current: float = 0.2
    pack_voltage: float = 0.02
    pack_current: float = 0.2

    def __post_init__(self):
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if not (math.isfinite(value) and value >= 0.0):
                raise CalibrationError(
                    f"EscNoise.{field.name} must be finite and >= 0, got {value}."
                )


def simulate_identification_flight(
    airframe: Airframe,
    propulsion: PropulsionSpec,
    battery: PackSpec,
    *,
    plant: Airframe | None = None,
    plant_propulsion: PropulsionSpec | None = None,
    plant_battery: PackSpec | None = None,
    plan: ManoeuvrePlan | None = None,
    key=None,
    sensors: SensorSettings | None = None,
    noise: EscNoise = EscNoise(),
    start=(0.0, 0.0, 30.0),
    yaw0: float = 0.0,
    soc0: float = 1.0,
    field_elevation: float = 0.0,
    wind=(0.0, 0.0, 0.0),
    sample_rate_hz: float = 250.0,
) -> MultirotorTelemetry:
    """Fly a manoeuvre plan in simulation and record what the vehicle reports.

    The controllers and the estimator are designed for ``airframe``; the vehicle
    that flies is the ``plant`` set, where given. Attitude, velocity and
    position are the estimator's, the rates and specific force the sensors',
    shaft speeds, currents and pack voltage the plant's with ``noise`` added,
    and the state of charge and air density the plant's own.

    Args
    ----
    airframe, propulsion, battery
        The nominal vehicle (:func:`~jaxterity.flight.quadrotor_system`).
    plant, plant_propulsion, plant_battery : optional
        The vehicle that flies.
    plan : ManoeuvrePlan or None
        None flies :func:`~jaxterity.flight.identification_plan`.
    key : jax.random.PRNGKey or None
        The run's key: every noise stream comes from it. None is
        ``PRNGKey(0)``.
    sensors : SensorSettings or None
        None is ``SensorSettings()``.
    noise : EscNoise
        Errors of the speed-controller and power readings.
    start : array-like ``(3,)``
        Where the flight begins, hovering, world, m.
    yaw0 : float
        Its heading, rad; the plan's headings are relative to it, its positions
        are along the world axes.
    soc0 : float
        State of charge at the start.
    field_elevation : float
        Height of the world origin above sea level, m.
    wind : array-like ``(3,)`` or Wind
        As :func:`~jaxterity.flight.quadrotor_system` takes it.
    sample_rate_hz : float
        Rate of the record.

    Returns
    -------
    MultirotorTelemetry

    Raises
    ------
    CalibrationError
        If ``sample_rate_hz`` does not divide 1000, or the simulation ends early
        or leaves a non-finite sample.

    Frame
    -----
    world and body.

    Units
    -----
    SI.
    """
    # Recorded at the rate loop's 1 kHz: the winding and pack currents switch
    # with every duty update, and the speed controllers and the power module
    # report their mean over a sample period, not an instant of it.
    rate = float(sample_rate_hz)
    over = int(round(1000.0 / rate)) if 0.0 < rate <= 1000.0 else 0
    if over < 1 or not math.isclose(over * rate, 1000.0):
        raise CalibrationError(
            "simulate_identification_flight: sample_rate_hz must divide 1000, got "
            f"{sample_rate_hz}."
        )
    plan = identification_plan() if plan is None else plan
    key = jax.random.PRNGKey(0) if key is None else key
    q0 = [*map(float, start), math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
    system = quadrotor_system(
        airframe,
        propulsion,
        battery,
        plant=plant,
        plant_propulsion=plant_propulsion,
        plant_battery=plant_battery,
        excitation=plan,
        sensors=SensorSettings() if sensors is None else sensors,
        q0=q0,
        yaw_setpoint=yaw0,
        soc0=soc0,
        field_elevation=field_elevation,
        wind=wind,
    )
    motors, navigation = system.propulsion, system.navigation
    signals = {
        "gyro": navigation.gyro.output_ports[0],
        "accel": navigation.accel.output_ports[0],
        "q": navigation.estimate.output_ports[0],
        "qd": navigation.estimate.output_ports[1],
        "rotor_speed": motors.output_ports[0],
        "soc": motors.output_ports[1],
        "pack_voltage": motors.output_ports[2],
        "pack_current": motors.output_ports[3],
        "motor_current": motors.output_ports[4],
        "air_density": system.air.output_ports[0],
        "duty": system.speed_controller.output_ports[0],
    }
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=int(plan.duration * 1000) + 10,
    )
    result = jaxonomy.simulate(
        system.diagram,
        system.context(key),
        (0.0, plan.duration),
        options=options,
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=1e-3
        ),
        recorded_signals=signals,
        postprocess=False,
    )
    time = np.asarray(result.time, dtype=float)
    kept = np.isfinite(time)
    time = time[kept]
    if time.size == 0 or time[-1] < plan.duration - 2e-3:
        raise CalibrationError(
            "simulate_identification_flight: the record ends at "
            f"{time[-1] if time.size else 0.0:.3f} s of {plan.duration:.3f} s."
        )
    raw = {name: np.asarray(v)[kept] for name, v in result.outputs.items()}
    # Within a millisecond the duty holds while the shaft speeds up, so the
    # winding current falls from its recorded value: take the hold's mean.
    unit = propulsion if plant_propulsion is None else plant_propulsion
    gain = np.diff(raw["rotor_speed"], axis=0, append=raw["rotor_speed"][-1:])
    resistance = float(unit.motor_resistance) + raw["duty"] ** 2 * float(
        unit.supply_resistance
    )
    raw["motor_current"] = raw["motor_current"] - (
        0.5 * float(unit.motor_constant) * gain / resistance
    )
    # The samples, away from the ends so each has a whole period round it. A
    # value recorded at a millisecond holds until the next, so the period centred
    # on a sample is the ``over`` values from half a period before it.
    at = np.arange(over, time.size - over, over)
    out = {name: v[at] for name, v in raw.items()}
    for name in ("motor_current", "pack_voltage", "pack_current"):
        out[name] = np.mean([raw[name][at - over // 2 + j] for j in range(over)], 0)
    time = time[at]
    keys = iter(jax.random.split(jax.random.fold_in(key, 0x45534321), 4))

    def noisy(name, sigma):
        draw = jax.random.normal(next(keys), out[name].shape)
        return out[name] + sigma * np.asarray(draw, dtype=float)

    readings = {
        "rotor_speed": noisy("rotor_speed", noise.rotor_speed),
        "motor_current": noisy("motor_current", noise.motor_current),
        "pack_voltage": noisy("pack_voltage", noise.pack_voltage),
        "pack_current": noisy("pack_current", noise.pack_current),
    }
    for name, array in [*out.items(), *readings.items()]:
        if not np.all(np.isfinite(array)):
            raise CalibrationError(
                f"simulate_identification_flight: {name} is not finite."
            )
    return MultirotorTelemetry(
        time=time.astype(np.float64),
        sample_rate_hz=float(sample_rate_hz),
        accel=out["accel"],
        gyro=out["gyro"],
        attitude=out["q"][:, 3:7],
        velocity=out["qd"][:, :3],
        position=out["q"][:, :3],
        soc=out["soc"].reshape(time.size),
        air_density=out["air_density"].reshape(time.size),
        rotor_speed=readings["rotor_speed"],
        motor_current=readings["motor_current"],
        pack_voltage=readings["pack_voltage"].reshape(time.size),
        pack_current=readings["pack_current"].reshape(time.size),
    )


class PredictionError(NamedTuple):
    """A model's root-mean-square error on a flight.

    Fields
    ------
    position : float
        m.
    attitude : float
        Angle between predicted and recorded attitude, rad.
    voltage : float
        Pack voltage, V.
    rotor_speed : float
        Shaft speed predicted from the winding currents, rad/s.

    Frame
    -----
    world.

    Units
    -----
    m, rad, V, rad/s.
    """

    position: float
    attitude: float
    voltage: float
    rotor_speed: float


def _multiply(a, b):
    """The quaternion product ``a ⊗ b``, ``(w, x, y, z)``."""
    w = a[0] * b[0] - a[1:] @ b[1:]
    v = a[0] * b[1:] + b[0] * a[1:] + jnp.cross(a[1:], b[1:])
    return jnp.concatenate([w[None], v])


def multirotor_prediction_error(
    telemetry: MultirotorTelemetry,
    airframe: Airframe,
    propulsion: PropulsionSpec,
    battery: PackSpec,
    *,
    horizon: float = 1.0,
    mass: float | None = None,
    reference_density: float = 1.225,
) -> PredictionError:
    """Hold a vehicle model to a recorded flight.

    The record is cut into stretches of ``horizon``. In each the model's rigid
    body starts at the recorded position, velocity, attitude and rate and is
    integrated with the recorded shaft speeds; each motor's shaft starts at its
    recorded speed and is integrated with the recorded winding current. The pack
    voltage is predicted over the whole record from the recorded current and
    charge, the pack taken as rested at the first sample. Calm air. A stretch
    with a gap in its time stamps is left out; one on the ground is not, so give
    it a record of flight.

    Args
    ----
    telemetry : MultirotorTelemetry
        A flight with ``rotor_speed`` and ``motor_current``; one the model was
        not fitted to, for the number to mean anything.
    airframe, propulsion, battery
        The model: nominal, or from :func:`~jaxterity.sysid.fitted_multirotor`.
    horizon : float
        Length of each stretch, s.
    mass : float or None
        The weighed mass; None takes the airframe's.
    reference_density : float
        Air density the rotor constants refer to, kg/m^3.

    Returns
    -------
    PredictionError

    Raises
    ------
    CalibrationError
        Without shaft speeds or winding currents, or with no stretch free of
        gaps.

    Frame
    -----
    world.

    Units
    -----
    m, rad, V, rad/s.
    """
    if telemetry.rotor_speed is None or telemetry.motor_current is None:
        raise CalibrationError(
            "multirotor_prediction_error: needs rotor_speed and motor_current. "
            "Fix: record them from the speed controllers."
        )
    time = np.asarray(telemetry.time, dtype=float)
    rows = int(round(horizon * telemetry.sample_rate_hz))
    count = (time.size - 1) // rows if rows > 0 else 0
    first = np.arange(count) * rows
    index = first[:, None] + np.arange(max(rows, 0))[None, :]
    if count:
        steps = np.diff(time)
        whole = ~np.any(steps[index] > 2.5 * np.median(steps), axis=1)
        first, index = first[whole], index[whole]
    if not first.size:
        raise CalibrationError(
            f"multirotor_prediction_error: no stretch of {horizon} s without a gap "
            f"fits in a record of {time[-1] - time[0]:.2f} s."
        )
    mass = float(airframe.mass if mass is None else mass)
    rotors = airframe.rotors
    drag = float(airframe.drag_coefficient)
    inertia = jnp.asarray(airframe.inertia, dtype=float)
    motor_constant = float(propulsion.motor_constant)
    rotating = float(propulsion.inertia)
    load = jnp.asarray(rotors.k_m)
    density = (
        np.full(time.size, reference_density)
        if telemetry.air_density is None
        else np.asarray(telemetry.air_density)
    )
    gravity = jnp.array([0.0, 0.0, -_GRAVITY])

    def derivative(state, speeds, current, relative):
        position, velocity, quat, rate, shaft = state
        rotation = quat_to_matrix(quat)
        scaled = eqx.tree_at(
            lambda r: (r.k_f, r.k_m),
            rotors,
            (rotors.k_f * relative, rotors.k_m * relative),
        )
        wrench = rotor_wrench(scaled, speeds) + rotor_drag_wrench(
            rotors, speeds, drag, rotation.T @ velocity, body_rate=rate
        )
        return (
            velocity,
            rotation @ wrench[:3] / mass + gravity,
            0.5 * _multiply(quat, jnp.concatenate([jnp.zeros(1), rate])),
            (wrench[3:] - jnp.cross(rate, inertia * rate)) / inertia,
            (motor_constant * current - load * relative * shaft**2) / rotating,
        )

    def step(state, inputs):
        dt, speed_a, speed_b, current_a, current_b, relative = inputs
        half = (0.5 * (speed_a + speed_b), 0.5 * (current_a + current_b))

        def at(h, slope):
            return jax.tree_util.tree_map(lambda s, k: s + h * k, state, slope)

        k1 = derivative(state, speed_a, current_a, relative)
        k2 = derivative(at(0.5 * dt, k1), *half, relative)
        k3 = derivative(at(0.5 * dt, k2), *half, relative)
        k4 = derivative(at(dt, k3), speed_b, current_b, relative)
        new = jax.tree_util.tree_map(
            lambda s, a, b, c, d: s + dt / 6.0 * (a + 2 * b + 2 * c + d),
            state,
            k1,
            k2,
            k3,
            k4,
        )
        new = (*new[:2], new[2] / jnp.linalg.norm(new[2]), *new[3:])
        return new, new

    def stretch(initial, inputs):
        return jax.lax.scan(step, initial, inputs)[1]

    speed = np.asarray(telemetry.rotor_speed, dtype=float)
    current = np.asarray(telemetry.motor_current, dtype=float)
    initial = tuple(
        jnp.asarray(np.asarray(a, dtype=float)[first])
        for a in (
            telemetry.position,
            telemetry.velocity,
            telemetry.attitude,
            telemetry.gyro,
            speed,
        )
    )
    inputs = tuple(
        jnp.asarray(a)
        for a in (
            np.diff(time)[index],
            speed[index],
            speed[index + 1],
            current[index],
            current[index + 1],
            density[index] / reference_density,
        )
    )
    position, _, quat, _, shaft = jax.jit(jax.vmap(stretch))(initial, inputs)

    after = index + 1
    position_error = np.asarray(position) - np.asarray(telemetry.position)[after]
    overlap = np.abs(
        np.sum(np.asarray(quat) * np.asarray(telemetry.attitude)[after], axis=-1)
    )
    angle = 2.0 * np.arccos(np.clip(overlap, 0.0, 1.0))
    shaft_error = np.asarray(shaft) - speed[after]

    tau = float(battery.polarisation_resistance) * float(
        battery.polarisation_capacitance
    )
    pack = np.asarray(telemetry.pack_current, dtype=float)
    lagged = np.zeros(time.size)
    for k, a in enumerate(np.exp(-np.diff(time) / tau)):
        lagged[k + 1] = a * lagged[k] + (1.0 - a) * pack[k]
    voltage = (
        np.asarray(open_circuit_voltage(battery, jnp.asarray(telemetry.soc)))
        - float(battery.polarisation_resistance) * lagged
        - float(battery.resistance) * pack
    )
    return PredictionError(
        position=float(np.sqrt(np.mean(np.sum(position_error**2, axis=-1)))),
        attitude=float(np.sqrt(np.mean(angle**2))),
        voltage=float(
            np.sqrt(np.mean((voltage - np.asarray(telemetry.pack_voltage)) ** 2))
        ),
        rotor_speed=float(np.sqrt(np.mean(shaft_error**2))),
    )


__all__ = [
    "EscNoise",
    "PredictionError",
    "simulate_identification_flight",
    "multirotor_prediction_error",
]
