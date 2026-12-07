# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Flying on what the vehicle measures: sensors and a state estimator.

The true state feeds four sensors, and a controller gets only what an estimator
makes of their readings::

    truth → IMU, magnetometer (+ sampled noise), GNSS, barometer
          → extended Kalman filter → position, velocity, attitude, body rate

The sensors are :class:`~jaxterity.sensors.imu.IMU`,
:class:`~jaxterity.sensors.magnetometer.Magnetometer` (both with a noise-free
forward model, followed here by :class:`SampledNoise`),
:class:`~jaxterity.sensors.gnss.GNSS` and
:class:`~jaxterity.sensors.barometer.Barometer`. The filter is Jaxonomy's
``ExtendedKalmanFilter`` at the IMU's rate, with state::

    x = [p (3), v (3), quaternion (4), gyro bias (3), accel bias (3),
         barometer bias (1)]

propagated by the gyro and accelerometer readings and corrected by each GNSS
fix, barometer reading and magnetometer reading once, at the first filter step
that sees it. A lost fix is left out of the correction.

The filter is told the sensors' noise values. It starts from the true initial
position, velocity and attitude with zero biases, as a vehicle aligned at rest.

Not modelled or not estimated: GNSS latency (not compensated) and GNSS position
bias, magnetometer bias and field error (they go straight into the heading),
IMU misalignment and scale errors, the IMU's offset from the centre of mass,
vibration, innovation gating, an estimator fault.

Frame
-----
world (x north, y west, z up) and body.

Units
-----
SI: m, m/s, rad/s, m/s², T, s.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxonomy.framework.leaf_system import LeafSystem
from jaxonomy.library import ExtendedKalmanFilter

from ..errors import JaxterityError
from ..robot._rotation import quat_to_matrix
from ..robot.robot import _quat_mul
from ..sensors import GNSS, IMU, Barometer, Magnetometer
from ..sensors._noise import block_key, key_data, key_from_data
from ._units import declare_units

#: Standard gravity [m/s²] of the default MJX model.
_G = 9.81
#: State layout of the filter.
_P, _V, _Q = slice(0, 3), slice(3, 6), slice(6, 10)
_BG, _BA, _BB = slice(10, 13), slice(13, 16), 16
_N_STATE = 17
#: Smallest variance a measurement is given (a noiseless sensor setting).
_VARIANCE_FLOOR = 1e-12


def _tuple3(value) -> tuple[float, float, float]:
    x, y, z = (float(v) for v in np.broadcast_to(value, (3,)))
    return x, y, z


@dataclasses.dataclass(frozen=True)
class SensorSettings:
    """Rates and errors of the sensors a flight is flown on.

    The defaults are illustrative values of a small vehicle's sensors, not any
    product's. Noise is the standard deviation of each sample.

    Args
    ----
    imu_rate_hz : float
        Gyro, accelerometer and filter rate.
    gyro_noise : float
        rad/s.
    gyro_bias : array-like ``(3,)``
        Constant, rad/s.
    accel_noise : float
        m/s².
    accel_bias : array-like ``(3,)``
        Constant, m/s².
    mag_rate_hz : float
        Magnetometer rate.
    mag_noise : float
        T.
    magnetic_field : array-like ``(3,)``
        Earth's field in the world frame, T (the default points north and down,
        a mid-latitude field).
    gnss_rate_hz : float
        GNSS rate.
    gnss_position_noise : array-like ``(3,)``
        m.
    gnss_velocity_noise : float
        m/s.
    gnss_latency : float
        s; the filter does not compensate it.
    gnss_dropouts : sequence of (start, end)
        Windows, s, whose fixes are lost.
    baro_rate_hz : float
        Barometer rate.
    baro_noise : float
        m.
    baro_bias : float
        m, at the start.
    baro_bias_walk : float
        m/√s.

    Raises
    ------
    JaxterityError
        If a rate is not a whole fraction of ``imu_rate_hz``, a noise or the
        latency is negative, or a value is not finite.

    Frame
    -----
    world and body.

    Units
    -----
    as above.

    Examples
    --------
    >>> SensorSettings().filter_steps("gnss_rate_hz")
    25
    """

    imu_rate_hz: float = 250.0
    gyro_noise: float = 0.005
    gyro_bias: tuple = (0.01, -0.008, 0.006)
    accel_noise: float = 0.1
    accel_bias: tuple = (0.05, -0.04, 0.03)
    mag_rate_hz: float = 50.0
    mag_noise: float = 5e-7
    magnetic_field: tuple = (2.0e-5, 0.0, -4.5e-5)
    gnss_rate_hz: float = 10.0
    gnss_position_noise: tuple = (0.5, 0.5, 0.8)
    gnss_velocity_noise: float = 0.1
    gnss_latency: float = 0.0
    gnss_dropouts: tuple = ()
    baro_rate_hz: float = 50.0
    baro_noise: float = 0.2
    baro_bias: float = 0.5
    baro_bias_walk: float = 0.01

    def __post_init__(self):
        for name in ("gyro_bias", "accel_bias", "magnetic_field"):
            object.__setattr__(self, name, _tuple3(getattr(self, name)))
        object.__setattr__(
            self, "gnss_position_noise", _tuple3(self.gnss_position_noise)
        )
        object.__setattr__(
            self,
            "gnss_dropouts",
            tuple((float(a), float(b)) for a, b in self.gnss_dropouts),
        )
        for name in ("imu_rate_hz", "mag_rate_hz", "gnss_rate_hz", "baro_rate_hz"):
            if not 0.0 < getattr(self, name) < math.inf:
                raise JaxterityError(
                    f"SensorSettings.{name} must be finite and > 0, got "
                    f"{getattr(self, name)}."
                )
        for name in (
            "gyro_bias",
            "accel_bias",
            "magnetic_field",
            "gnss_latency",
            "baro_bias",
        ):
            if not np.all(np.isfinite(getattr(self, name))):
                raise JaxterityError(f"SensorSettings.{name} must be finite.")
        if self.gnss_latency < 0.0:
            raise JaxterityError("SensorSettings.gnss_latency must be >= 0.")
        for name in ("mag_rate_hz", "gnss_rate_hz", "baro_rate_hz"):
            steps = self.imu_rate_hz / getattr(self, name)
            if not (steps >= 1 and abs(steps - round(steps)) < 1e-9):
                raise JaxterityError(
                    f"SensorSettings.{name} must divide imu_rate_hz="
                    f"{self.imu_rate_hz}, got {getattr(self, name)}."
                )
        for name in (
            "gyro_noise",
            "accel_noise",
            "mag_noise",
            "gnss_position_noise",
            "gnss_velocity_noise",
            "baro_noise",
            "baro_bias_walk",
        ):
            value = np.asarray(getattr(self, name))
            if not np.all(np.isfinite(value) & (value >= 0)):
                raise JaxterityError(
                    f"SensorSettings.{name} must be finite and >= 0, got {value}."
                )

    def filter_steps(self, rate: str) -> int:
        """Filter steps per sample of the sensor whose rate field is ``rate``.

        Frame
        -----
        n/a.

        Units
        -----
        dimensionless.
        """
        return int(round(self.imu_rate_hz / getattr(self, rate)))


class SensorTruth(LeafSystem):
    """What ideal sensors at the centre of mass would read.

    Inputs ``q`` (7), ``qd`` (6) and ``force`` (6: the generalized force on the
    floating base, which leaves out gravity). Outputs ``specific_force`` (body,
    m/s²), ``rate`` (body, rad/s), ``field`` (body, T), ``position`` and
    ``velocity`` (world) and ``altitude`` (the world height, m).

    Args
    ----
    mass : float
        The vehicle's, kg (dynamic parameter).
    magnetic_field : array-like ``(3,)``
        World frame, T (dynamic parameter).
    name : str
        Block name.

    Frame
    -----
    world and body.

    Units
    -----
    SI.
    """

    def __init__(self, mass, magnetic_field, *, name: str = "sensor_truth"):
        super().__init__(name=name)
        self.declare_dynamic_parameter("mass", jnp.asarray(mass, dtype=float))
        self.declare_dynamic_parameter(
            "magnetic_field", jnp.asarray(magnetic_field, dtype=float)
        )
        for port in ("q", "qd", "force"):
            self.declare_input_port(name=port)
        for port, calc, default in (
            ("specific_force", self._specific_force, jnp.array([0.0, 0.0, _G])),
            ("rate", self._rate, jnp.zeros(3)),
            ("field", self._field, jnp.zeros(3)),
            ("position", self._position, jnp.zeros(3)),
            ("velocity", self._velocity, jnp.zeros(3)),
            ("altitude", self._altitude, jnp.asarray(0.0)),
        ):
            self.declare_output_port(calc, name=port, default_value=default)
        declare_units(
            self,
            inputs={},
            outputs={
                "specific_force": "m/s^2",
                "rate": "rad/s",
                "field": "T",
                "position": "m",
                "velocity": "m/s",
                "altitude": "m",
            },
            parameters={"mass": "kg", "magnetic_field": "T"},
        )

    def _specific_force(self, time, state, q, qd, force, **params):
        # a = g + F/m, and an accelerometer reads a − g.
        return quat_to_matrix(q[3:7]).T @ force[:3] / params["mass"]

    def _rate(self, time, state, q, qd, force, **params):
        return qd[3:6]

    def _field(self, time, state, q, qd, force, **params):
        return quat_to_matrix(q[3:7]).T @ params["magnetic_field"]

    def _position(self, time, state, q, qd, force, **params):
        return q[:3]

    def _velocity(self, time, state, q, qd, force, **params):
        return qd[:3]

    def _altitude(self, time, state, q, qd, force, **params):
        return q[2]


class SampledNoise(LeafSystem):
    """Sample a vector at a rate and add white noise, held between samples.

    The noise of sample ``k`` (at ``t = k·dt``) comes from the dynamic parameter
    ``noise_key`` and ``k``, so it does not depend on how the solver stepped.

    Args
    ----
    size : int
        Length of the vector.
    dt : float
        Sample period, s.
    noise_std : float or array-like
        Standard deviation of each sample, in the input's units.
    unit : str
        The signal's unit, given to both ports.
    key : jax.Array or None
        PRNG key of the run; the block folds its name into it.
    name : str
        Block name.

    Frame
    -----
    that of the input.

    Units
    -----
    ``unit``.
    """

    def __init__(
        self,
        size: int,
        dt: float,
        noise_std,
        *,
        unit: str,
        key=None,
        name: str = "sampled_noise",
    ):
        super().__init__(name=name)
        if not dt > 0:
            raise JaxterityError(f"{name}: dt must be > 0, got {dt}.")
        self.dt = float(dt)
        self.declare_dynamic_parameter(
            "noise_std", jnp.broadcast_to(jnp.asarray(noise_std, float), (size,))
        )
        data, self._key_impl = key_data(block_key(key, name))
        self.declare_dynamic_parameter("noise_key", data)
        self.declare_input_port(name="signal")
        self.declare_output_port(
            self._sample,
            period=self.dt,
            offset=0.0,
            name="reading",
            default_value=jnp.zeros(size),
        )
        declare_units(
            self,
            inputs={"signal": unit},
            outputs={"reading": unit},
            parameters={"noise_std": unit, "noise_key": "1"},
        )

    def _sample(self, time, state, signal, **params):
        step = jnp.round(time / self.dt).astype(jnp.int32)
        stream = key_from_data(params["noise_key"], self._key_impl)
        key = jax.random.fold_in(stream, step)
        noise = jax.random.normal(key, jnp.shape(params["noise_std"]))
        return signal + params["noise_std"] * noise


class MeasurementStack(LeafSystem):
    """The filter's measurement vector and which of its channels are new.

    Inputs ``gnss_position`` (3), ``gnss_velocity`` (3), ``gnss_valid``,
    ``barometer`` and ``magnetometer`` (3). Outputs ``y`` (10, in that order)
    and ``valid`` (10): a channel is valid at the first filter step that sees a
    new sample of its sensor, and a GNSS channel only while the fix is valid.

    The GNSS receiver and the barometer update a state at their sample instants,
    which a block reading them at that instant does not see yet; their samples
    are new one filter step later. The magnetometer's sample is new at once.

    Args
    ----
    settings : SensorSettings
        The sensors' rates.
    name : str
        Block name.

    Frame
    -----
    world and body.

    Units
    -----
    mixed: m, m/s, m, T.
    """

    def __init__(self, settings: SensorSettings, *, name: str = "measurements"):
        super().__init__(name=name)
        self.dt = 1.0 / settings.imu_rate_hz
        self._gnss = settings.filter_steps("gnss_rate_hz")
        self._baro = settings.filter_steps("baro_rate_hz")
        self._mag = settings.filter_steps("mag_rate_hz")
        for port in (
            "gnss_position",
            "gnss_velocity",
            "gnss_valid",
            "barometer",
            "magnetometer",
        ):
            self.declare_input_port(name=port)
        self.declare_output_port(self._y, name="y", default_value=jnp.zeros(10))
        self.declare_output_port(
            self._valid, name="valid", default_value=jnp.zeros(10, dtype=bool)
        )
        declare_units(
            self,
            inputs={
                "gnss_position": "m",
                "gnss_velocity": "m/s",
                "gnss_valid": "1",
                "barometer": "m",
                "magnetometer": "T",
            },
            outputs={"valid": "1"},  # y holds m, m/s, m and T
        )

    def _y(self, time, state, position, velocity, ok, baro, mag, **params):
        return jnp.concatenate([position, velocity, jnp.reshape(baro, (1,)), mag])

    def _valid(self, time, state, position, velocity, ok, baro, mag, **params):
        step = jnp.round(time / self.dt).astype(jnp.int32)
        # One step after a sample; ``(step − 1) % n == 0`` also when n is 1.
        gnss = (step > 0) & ((step - 1) % self._gnss == 0) & (ok > 0.5)
        barometer = (step > 0) & ((step - 1) % self._baro == 0)
        magnetometer = step % self._mag == 0
        return jnp.concatenate(
            [
                jnp.broadcast_to(gnss, (6,)),
                jnp.broadcast_to(barometer, (1,)),
                jnp.broadcast_to(magnetometer, (3,)),
            ]
        )


def split_state(x):
    """``(p, v, quaternion, gyro_bias, accel_bias, baro_bias)`` of a filter state.

    Frame
    -----
    world; biases in body.

    Units
    -----
    m, m/s, dimensionless, rad/s, m/s², m.
    """
    return x[_P], x[_V], x[_Q], x[_BG], x[_BA], x[_BB]


def strapdown(x, u, dt):
    """One step of the filter's process model.

    Args
    ----
    x : Array ``(17,)``
        Filter state (see :func:`split_state`).
    u : Array ``(6,)``
        Gyro (rad/s) and accelerometer (m/s²) readings, body.
    dt : float
        s.

    Returns
    -------
    Array ``(17,)``
        The state ``dt`` later: the attitude turned by the corrected gyro, the
        position and velocity moved by the corrected specific force plus
        gravity, the biases unchanged.

    Frame
    -----
    world and body.

    Units
    -----
    SI.
    """
    p, v, q, gyro_bias, accel_bias, baro_bias = split_state(x)
    q = q / jnp.linalg.norm(q)
    acceleration = quat_to_matrix(q) @ (u[3:6] - accel_bias) + jnp.array(
        [0.0, 0.0, -_G]
    )
    # exp of half the rotation vector, smooth through zero rate.
    half = 0.5 * dt * (u[:3] - gyro_bias)
    angle = jnp.sqrt(jnp.sum(half**2) + 1e-24)
    turn = jnp.concatenate([jnp.cos(angle)[None], half * jnp.sin(angle) / angle])
    turned = _quat_mul(q, turn)
    return jnp.concatenate(
        [
            p + v * dt + 0.5 * acceleration * dt**2,
            v + acceleration * dt,
            turned / jnp.linalg.norm(turned),
            gyro_bias,
            accel_bias,
            baro_bias[None],
        ]
    )


def expected_measurements(x, u, field):
    """What the sensors would read in state ``x``: ``y`` of the stack.

    Args
    ----
    x : Array ``(17,)``
        Filter state.
    u : Array ``(6,)``
        Unused.
    field : Array ``(3,)``
        Earth's field, world, T.

    Frame
    -----
    world and body.

    Units
    -----
    m, m/s, m, T.
    """
    p, v, q, _, _, baro_bias = split_state(x)
    q = q / jnp.linalg.norm(q)
    return jnp.concatenate(
        [
            p,
            v,
            (p[2] + baro_bias)[None],
            quat_to_matrix(q).T @ jnp.asarray(field),
        ]
    )


def process_variance(settings: SensorSettings) -> np.ndarray:
    """The filter's process noise per step, from the sensors' noise values.

    Velocity and attitude are given four times what the white noise alone
    would, to cover the held samples and the discretisation.

    Frame
    -----
    filter state.

    Units
    -----
    squared state units.
    """
    dt = 1.0 / settings.imu_rate_hz
    return np.concatenate(
        [
            np.full(3, (0.5 * settings.accel_noise * dt**2) ** 2 + 1e-10),
            np.full(3, 4.0 * (settings.accel_noise * dt) ** 2 + 1e-9),
            np.full(4, 4.0 * (0.5 * settings.gyro_noise * dt) ** 2 + 1e-12),
            np.full(3, (1e-5) ** 2),
            np.full(3, (1e-4) ** 2),
            [settings.baro_bias_walk**2 * dt + 1e-10],
        ]
    )


def measurement_variance(settings: SensorSettings) -> np.ndarray:
    """The variances of ``y``, from the sensors' noise values.

    Frame
    -----
    measurement.

    Units
    -----
    squared measurement units.
    """
    variance = np.concatenate(
        [
            np.square(settings.gnss_position_noise),
            np.full(3, settings.gnss_velocity_noise**2),
            [settings.baro_noise**2],
            np.full(3, settings.mag_noise**2),
        ]
    )
    return np.maximum(variance, _VARIANCE_FLOOR)


#: Initial standard deviations of the filter state.
_INITIAL_STD = np.concatenate(
    [
        np.full(3, 0.5),  # position, m
        np.full(3, 0.1),  # velocity, m/s
        np.full(4, 0.02),  # quaternion
        np.full(3, 0.02),  # gyro bias, rad/s
        np.full(3, 0.1),  # accel bias, m/s²
        [1.0],  # baro bias, m
    ]
)


def attitude_error(x, quat):
    """The rotation vector (body) from the estimate's attitude to ``quat``, rad.

    Small-angle: twice the vector part of ``q̂* ⊗ q``.

    Frame
    -----
    body.

    Units
    -----
    rad.
    """
    estimate = x[_Q] / jnp.linalg.norm(x[_Q])
    conjugate = estimate * jnp.array([1.0, -1.0, -1.0, -1.0])
    delta = _quat_mul(conjugate, jnp.asarray(quat))
    return 2.0 * jnp.sign(delta[0]) * delta[1:]


def attitude_covariance(x, covariance):
    """The covariance of :func:`attitude_error` implied by the filter's, rad².

    Frame
    -----
    body.

    Units
    -----
    rad².
    """
    jacobian = jax.jacfwd(lambda quat: attitude_error(x, quat / jnp.linalg.norm(quat)))(
        x[_Q] / jnp.linalg.norm(x[_Q])
    )
    return jacobian @ covariance[_Q, _Q] @ jacobian.T


class StateEstimate(LeafSystem):
    """The filter's state as a floating base's ``q`` and ``qd``.

    Inputs ``x`` (17, the filter's) and ``gyro`` (3, rad/s). Outputs ``q``
    (position and unit quaternion) and ``qd`` (world velocity and the gyro less
    its estimated bias).

    Frame
    -----
    world and body.

    Units
    -----
    m, m/s, rad/s.
    """

    def __init__(self, *, name: str = "state_estimate"):
        super().__init__(name=name)
        self.declare_input_port(name="x")
        self.declare_input_port(name="gyro")
        self.declare_output_port(
            self._q, name="q", default_value=jnp.array([0, 0, 0, 1.0, 0, 0, 0])
        )
        self.declare_output_port(self._qd, name="qd", default_value=jnp.zeros(6))
        declare_units(self, inputs={"gyro": "rad/s"})  # x, q, qd hold several

    def _q(self, time, state, x, gyro, **params):
        return jnp.concatenate([x[_P], x[_Q] / jnp.linalg.norm(x[_Q])])

    def _qd(self, time, state, x, gyro, **params):
        return jnp.concatenate([x[_V], gyro - x[_BG]])


class NavigationBlocks(NamedTuple):
    """The blocks :func:`add_navigation` adds."""

    truth: SensorTruth
    imu: IMU
    gyro: SampledNoise  #: the gyro reading the filter and rate loop get
    accel: SampledNoise
    magnetometer: Magnetometer
    mag: SampledNoise
    gnss: GNSS
    barometer: Barometer
    measurements: MeasurementStack
    estimator: ExtendedKalmanFilter  #: outputs ``x_hat`` and ``P_hat``
    estimate: StateEstimate  #: outputs ``q`` and ``qd`` for the controllers


def add_navigation(
    builder, settings: SensorSettings, *, q, qd, force, mass, q0, qd0
) -> NavigationBlocks:
    """Add the sensors and the estimator to ``builder``.

    Args
    ----
    builder : jaxonomy.DiagramBuilder
        Receives the blocks.
    settings : SensorSettings
        The sensors.
    q, qd : OutputPort
        The true state of the floating base.
    force : OutputPort
        The generalized force on it, gravity left out.
    mass : float
        Its mass, kg.
    q0, qd0 : array-like
        Its initial state, which the filter starts from.

    Returns
    -------
    NavigationBlocks
        ``estimate.output_ports`` are the ``q`` and ``qd`` to control on.

    Frame
    -----
    world and body.

    Units
    -----
    SI.
    """
    dt = 1.0 / settings.imu_rate_hz
    q0, qd0 = np.asarray(q0, dtype=float), np.asarray(qd0, dtype=float)
    x0 = np.zeros(_N_STATE)
    x0[_P], x0[_V], x0[_Q] = q0[:3], qd0[:3], q0[3:7]
    process = jnp.diag(jnp.asarray(process_variance(settings)))
    noise = jnp.diag(jnp.asarray(measurement_variance(settings)))
    identity = jnp.eye(_N_STATE)
    field = np.asarray(settings.magnetic_field)

    truth = builder.add(SensorTruth(mass, settings.magnetic_field))
    imu = builder.add(IMU(bias_accel=settings.accel_bias, bias_gyro=settings.gyro_bias))
    gyro = builder.add(
        SampledNoise(3, dt, settings.gyro_noise, unit="rad/s", name="gyro_noise")
    )
    accel = builder.add(
        SampledNoise(3, dt, settings.accel_noise, unit="m/s^2", name="accel_noise")
    )
    magnetometer = builder.add(Magnetometer())
    mag = builder.add(
        SampledNoise(
            3,
            1.0 / settings.mag_rate_hz,
            settings.mag_noise,
            unit="T",
            name="mag_noise",
        )
    )
    gnss = builder.add(
        GNSS(
            dt=1.0 / settings.gnss_rate_hz,
            noise_std_position=settings.gnss_position_noise,
            noise_std_velocity=settings.gnss_velocity_noise,
            latency_s=settings.gnss_latency,
            dropouts=settings.gnss_dropouts,
        )
    )
    barometer = builder.add(
        Barometer(
            dt=1.0 / settings.baro_rate_hz,
            noise_std=settings.baro_noise,
            bias=settings.baro_bias,
            bias_walk=settings.baro_bias_walk,
        )
    )
    stack = builder.add(MeasurementStack(settings))
    estimator = builder.add(
        ExtendedKalmanFilter(
            dt,
            forward=lambda x, u: strapdown(x, u, dt),
            observation=lambda x, u: expected_measurements(x, u, field),
            G_func=lambda t: identity,
            Q_func=lambda t, x, u: process,
            R_func=lambda t: noise,
            x_hat_0=jnp.asarray(x0),
            P_hat_0=jnp.diag(jnp.asarray(_INITIAL_STD**2)),
            enable_validity=True,
            enable_output_state_covariance=True,
            name="estimator",
        )
    )
    inertial = builder.add(_Concatenate(name="inertial"))
    estimate = builder.add(StateEstimate())

    for source, destination in (
        (q, truth.input_ports[0]),
        (qd, truth.input_ports[1]),
        (force, truth.input_ports[2]),
        (truth.output_ports[0], imu.input_ports[0]),
        (truth.output_ports[1], imu.input_ports[1]),
        (imu.output_ports[0], accel.input_ports[0]),
        (imu.output_ports[1], gyro.input_ports[0]),
        (truth.output_ports[2], magnetometer.input_ports[0]),
        (magnetometer.output_ports[0], mag.input_ports[0]),
        (truth.output_ports[3], gnss.input_ports[0]),
        (truth.output_ports[4], gnss.input_ports[1]),
        (truth.output_ports[5], barometer.input_ports[0]),
        (gnss.output_ports[0], stack.input_ports[0]),
        (gnss.output_ports[1], stack.input_ports[1]),
        (gnss.output_ports[2], stack.input_ports[2]),
        (barometer.output_ports[0], stack.input_ports[3]),
        (mag.output_ports[0], stack.input_ports[4]),
        (gyro.output_ports[0], inertial.input_ports[0]),
        (accel.output_ports[0], inertial.input_ports[1]),
        (inertial.output_ports[0], estimator.input_ports[0]),
        (stack.output_ports[0], estimator.input_ports[1]),
        (stack.output_ports[1], estimator.input_ports[2]),
        (estimator.output_ports[0], estimate.input_ports[0]),
        (gyro.output_ports[0], estimate.input_ports[1]),
    ):
        builder.connect(source, destination)
    return NavigationBlocks(
        truth,
        imu,
        gyro,
        accel,
        magnetometer,
        mag,
        gnss,
        barometer,
        stack,
        estimator,
        estimate,
    )


class _Concatenate(LeafSystem):
    """Two vectors, end to end (gyro, then accelerometer)."""

    def __init__(self, *, name: str):
        super().__init__(name=name)
        self.declare_input_port(name="first")
        self.declare_input_port(name="second")
        self.declare_output_port(self._both, name="both", default_value=jnp.zeros(6))

    def _both(self, time, state, first, second, **params):
        return jnp.concatenate([first, second])


def seed_sensors(context, blocks: NavigationBlocks, key=None):
    """``context`` with every sensor's noise stream taken from the run's key.

    Each sensor's stream is the key folded with the sensor's name, so the
    sensors draw independent noise, one key always gives the same noise, and
    two keys (``PRNGKey(k)`` and ``PRNGKey(k + 1)``) give independent noise.
    ``key`` may be traced: under ``jax.vmap`` over keys one context flies
    different sensor noise per member.

    Args
    ----
    context : jaxonomy context
        Of the diagram that holds the blocks.
    blocks : NavigationBlocks
        From :func:`add_navigation`.
    key : jax.Array or None
        The run's key, ``jax.random.PRNGKey(seed)`` or the typed
        ``jax.random.key(seed)``; None is ``PRNGKey(0)``.

    Raises
    ------
    JaxterityError
        If a typed key is not of the default (threefry) implementation.

    Frame
    -----
    n/a.

    Units
    -----
    n/a.
    """
    default = jax.random.key_impl(jax.random.key(0))
    if key is not None and key_data(key)[1] not in (None, default):
        raise JaxterityError(
            f"seed_sensors: the key is of implementation {key_data(key)[1]}. "
            f"Fix: pass a {default} key, e.g. jax.random.key(seed)."
        )
    noisy: tuple[LeafSystem, ...] = (
        blocks.gyro,
        blocks.accel,
        blocks.mag,
        blocks.gnss,
        blocks.barometer,
    )
    for block in noisy:
        sub = context[block.system_id].with_parameter(
            "noise_key", key_data(block_key(key, block.name))[0]
        )
        context = context.with_subcontext(block.system_id, sub)
    return context


__all__ = [
    "MeasurementStack",
    "NavigationBlocks",
    "SampledNoise",
    "SensorSettings",
    "SensorTruth",
    "StateEstimate",
    "add_navigation",
    "attitude_covariance",
    "attitude_error",
    "expected_measurements",
    "measurement_variance",
    "process_variance",
    "seed_sensors",
    "split_state",
    "strapdown",
]
