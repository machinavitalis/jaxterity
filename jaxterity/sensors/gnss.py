# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""GNSS receiver: sampled position and velocity with noise, delay and dropouts.

The receiver reports in the simulation's world frame, in metres: there is no
latitude, longitude, datum or antenna offset. At sample ``k``, taken at
``t = k·dt``::

    b[k]    = b[k−1] + walk · √dt · n_w     (position bias; bias at the first)
    fix[k]  = position + b[k] + σ_p · n_p ,  velocity + σ_v · n_v
    output  = fix[k − L] ,                       L = round(latency / dt)

with every ``n`` a fresh standard normal per axis. The output holds between
samples.

**Dropouts.** A window ``(start, end)`` in seconds loses the fixes *measured*
in ``start ≤ t < end``; ``end`` may be infinite. The output then holds the last
fix and ``valid`` is 0; because of the delay, the gap reaches the output
``latency`` later. ``valid`` is also 0 until the first fix has arrived.

**Seeding.** The noise of sample ``k`` comes from ``key``, the block's name and
``k``, so the same key gives the same output and the draws do not depend on how
the solver stepped. Pass the run's key, e.g. ``jax.random.PRNGKey(seed)``. The
stream is the dynamic parameter ``noise_key``, so contexts can differ in it
without rebuilding the diagram.

Unlike :class:`~jaxterity.sensors.imu.IMU`, whose forward model is noise-free,
this block adds its noise: a receiver's samples, delay and outages are what a
controller or estimator has to live with.

Frame
-----
world.

Units
-----
m, m/s, s; random walk in m/√s.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jaxonomy.framework.dependency_graph import DependencyTicket

from ..data.schema import GNSSTelemetry, ValidationReport
from ..errors import CalibrationError
from ..parameter import ParameterSpec
from ..sysid.protocol import SysidProtocol
from ._base import Sensor
from ._noise import (
    block_key,
    check_sample_period,
    check_scatter,
    difference_scatter,
    key_data,
    key_from_data,
)

_SYSID_PROTOCOL = SysidProtocol(
    name="gnss-static",
    excitation="static",
    required_columns=("position", "velocity"),
    duration_s=600.0,
    sample_rate_hz=10.0,
    setup_notes=(
        "Leave the receiver still, under open sky, and log local position and "
        "velocity at its output rate. The scatter of position first "
        "differences gives the white noise, the velocity scatter gives the "
        "velocity noise. The position bias and its walk need a surveyed point "
        "and a far longer log, and latency needs a second clock; none of the "
        "three is identified by this capture."
    ),
)

#: Absolute floor of the scatter checks, in m and m/s.
_FLOOR = 1e-9


def _three(value):
    return jnp.broadcast_to(jnp.asarray(value, dtype=float), (3,))


class GNSS(Sensor):
    """Sampled position and velocity fixes, delayed and sometimes lost.

    Input ports ``position`` and ``velocity`` (world frame, 3 each). Output
    ports ``position_reading``, ``velocity_reading`` and ``valid``: 1 when the
    held fix is the one due at the last sample, 0 while an older one is held.

    Args
    ----
    dt : float
        Sample period, s. Static.
    noise_std_position, noise_std_velocity : float or array-like (3,)
        White noise per sample, m and m/s. Default zero.
    bias_position : float or array-like (3,)
        Position bias at the first sample, m. Default zero.
    bias_walk_position : float or array-like (3,)
        Random-walk density of the position bias, m/√s. Default zero.
    latency_s : float
        Delay from measurement to output, s, rounded to whole sample periods.
        Static.
    dropouts : sequence of (start, end)
        Windows of simulated time, s, whose fixes are lost. Static.
    key : jax.Array or None
        PRNG key of the run. Default ``jax.random.PRNGKey(0)``. Sets the
        dynamic parameter ``noise_key``.
    name : str
        Block name; it also separates this block's noise from its neighbours'.

    Raises
    ------
    CalibrationError
        If ``dt`` is not positive, ``latency_s`` is negative or infinite, or a
        dropout window does not satisfy ``0 ≤ start < end``.

    Frame
    -----
    world.

    Units
    -----
    m, m/s, s, m/√s.

    Examples
    --------
    >>> gnss = GNSS(dt=0.1, latency_s=0.2, dropouts=[(5.0, 8.0)])
    >>> gnss.latency_samples
    2
    """

    sysid_protocol = _SYSID_PROTOCOL

    def __init__(
        self,
        *,
        dt: float = 0.1,
        noise_std_position=0.0,
        noise_std_velocity=0.0,
        bias_position=0.0,
        bias_walk_position=0.0,
        latency_s: float = 0.0,
        dropouts=(),
        key=None,
        name: str = "gnss",
    ):
        super().__init__(name=name)
        self._dt = check_sample_period("GNSS", dt)
        if not 0 <= latency_s < math.inf:
            raise CalibrationError(
                f"GNSS latency_s must be finite and 0 or more, got {latency_s}."
            )
        self._latency = int(round(float(latency_s) / self._dt))
        windows = [(float(start), float(end)) for start, end in dropouts]
        for start, end in windows:
            if not 0.0 <= start < end:
                raise CalibrationError(
                    f"GNSS dropout window {(start, end)} must satisfy "
                    "0 <= start < end, in seconds."
                )
        self._dropouts = tuple(windows)
        # Sample indices [first, stop) of each window. The guard keeps a bound
        # that is a whole number of periods from rounding up to the next one,
        # and the cap, the largest sample index, stands for "never ends".
        self._windows = np.array(
            [
                [math.ceil(min(t / self._dt - 1e-9, 2**31 - 1)) for t in window]
                for window in windows
            ],
            dtype=np.int64,
        ).reshape(-1, 2)
        data, self._key_impl = key_data(block_key(key, name))
        self.declare_dynamic_parameter("noise_key", data)

        self.declare_dynamic_parameter("noise_std_position", _three(noise_std_position))
        self.declare_dynamic_parameter("noise_std_velocity", _three(noise_std_velocity))
        self.declare_dynamic_parameter("bias_position", _three(bias_position))
        self.declare_dynamic_parameter("bias_walk_position", _three(bias_walk_position))
        self.declare_input_port(name="position")
        self.declare_input_port(name="velocity")
        # State layout: [samples taken (1), bias (3), fixes newest first
        # ((L+1) × 6), delivered fix (6), valid (1)].
        self.declare_discrete_state(
            default_value=jnp.zeros(4 + 6 * (self._latency + 1) + 7)
        )
        self.declare_periodic_update(self._update, period=self._dt, offset=0.0)
        for port, calc, default in (
            ("position_reading", self._position_out, jnp.zeros(3)),
            ("velocity_reading", self._velocity_out, jnp.zeros(3)),
            ("valid", self._valid_out, jnp.asarray(0.0)),
        ):
            self.declare_output_port(
                calc,
                name=port,
                requires_inputs=False,
                prerequisites_of_calc=[DependencyTicket.xd],
                default_value=default,
            )

    @property
    def dt(self) -> float:
        """Sample period, s."""
        return self._dt

    @property
    def latency_samples(self) -> int:
        """Delay in whole sample periods, as delivered."""
        return self._latency

    @property
    def dropouts(self) -> tuple[tuple[float, float], ...]:
        """The dropout windows, s."""
        return self._dropouts

    @property
    def noise_std_position(self):
        return self.dynamic_parameters["noise_std_position"].get()

    @property
    def noise_std_velocity(self):
        return self.dynamic_parameters["noise_std_velocity"].get()

    @property
    def bias_position(self):
        return self.dynamic_parameters["bias_position"].get()

    @property
    def bias_walk_position(self):
        return self.dynamic_parameters["bias_walk_position"].get()

    @classmethod
    def uncalibrated(cls, *, dt: float = 0.1, name: str = "gnss") -> "GNSS":
        """Return an exact, undelayed receiver: no noise, bias or dropouts."""
        return cls(dt=dt, name=name)

    def _update(self, time, state, *inputs, **params):
        stored = state.discrete_state
        n_fixes = self._latency + 1
        taken = stored[0]
        bias = stored[1:4]
        fixes = stored[4 : 4 + 6 * n_fixes].reshape(n_fixes, 6)
        delivered = stored[4 + 6 * n_fixes : -1]

        step = jnp.round(time / self._dt).astype(jnp.int32)
        walk_key, position_key, velocity_key = jax.random.split(
            jax.random.fold_in(
                key_from_data(params["noise_key"], self._key_impl), step
            ),
            3,
        )
        bias = jnp.where(
            taken == 0,
            params["bias_position"],
            bias
            + params["bias_walk_position"]
            * math.sqrt(self._dt)
            * jax.random.normal(walk_key, (3,)),
        )
        position = (
            inputs[0]
            + bias
            + params["noise_std_position"] * jax.random.normal(position_key, (3,))
        )
        velocity = inputs[1] + params["noise_std_velocity"] * jax.random.normal(
            velocity_key, (3,)
        )
        fixes = (
            jnp.roll(fixes, 1, axis=0).at[0].set(jnp.concatenate([position, velocity]))
        )

        measured_at = step - self._latency
        arrived = taken >= self._latency  # a run may start at any time
        windows = jnp.asarray(self._windows)
        lost = jnp.any((measured_at >= windows[:, 0]) & (measured_at < windows[:, 1]))
        fresh = arrived & ~lost
        delivered = jnp.where(fresh, fixes[-1], delivered)
        return jnp.concatenate(
            [
                taken[None] + 1,
                bias,
                fixes.ravel(),
                delivered,
                fresh[None].astype(stored.dtype),
            ]
        )

    def _position_out(self, time, state, *inputs, **params):
        return state.discrete_state[-7:-4]

    def _velocity_out(self, time, state, *inputs, **params):
        return state.discrete_state[-4:-1]

    def _valid_out(self, time, state, *inputs, **params):
        return state.discrete_state[-1]

    def parameter_spec(self) -> ParameterSpec:
        return ParameterSpec(
            (
                "noise_std_position",
                "noise_std_velocity",
                "bias_position",
                "bias_walk_position",
            )
        )

    def validate(self, telemetry: GNSSTelemetry) -> ValidationReport:
        """Check the declared noise against a trace of a still receiver.

        The position noise is estimated from first differences, so a slow bias
        does not inflate it; the velocity noise from the velocity itself,
        whose mean must also be zero. A held fix repeats a sample, so remove
        dropouts from the trace first. Bias, walk and latency are not checked.

        Args
        ----
        telemetry : GNSSTelemetry
            Position and velocity of a receiver that did not move.

        Returns
        -------
        ValidationReport
            ``ok`` if both scatters are within a factor of 1.5 of the declared
            ones and the mean velocity is zero to five standard errors.

        Frame
        -----
        world.

        Units
        -----
        m, m/s.
        """
        position = np.asarray(telemetry.position, dtype=np.float64)
        velocity = np.asarray(telemetry.velocity, dtype=np.float64)
        n = position.shape[0]
        walk = np.asarray(self.bias_walk_position, dtype=np.float64)
        declared_position = np.sqrt(
            np.asarray(self.noise_std_position, dtype=np.float64) ** 2
            + 0.5 * walk**2 / telemetry.sample_rate_hz
        )
        declared_velocity = np.asarray(self.noise_std_velocity, dtype=np.float64)
        report = ValidationReport()
        check_scatter(
            report,
            "position noise",
            "m",
            difference_scatter(position),
            declared_position,
            n,
            _FLOOR,
        )
        check_scatter(
            report,
            "velocity noise",
            "m/s",
            velocity.std(axis=0),
            declared_velocity,
            n,
            _FLOOR,
        )
        mean = velocity.mean(axis=0)
        bound = np.maximum(5.0 * velocity.std(axis=0) / np.sqrt(max(n, 1)), _FLOOR)
        if np.any(np.abs(mean) > bound):
            report.warnings.append(
                f"mean velocity {mean.tolist()} m/s is not zero: the receiver "
                "moved, or its velocity is biased, which this model has no "
                "term for."
            )
        return report


__all__ = ["GNSS"]
