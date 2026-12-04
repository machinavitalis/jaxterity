# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Barometric altimeter: sampled height with white noise and a drifting bias.

The block measures altitude directly, in metres. It holds no atmosphere model,
so it neither reports pressure nor reacts to temperature or to the air a rotor
or a moving body disturbs. At sample ``k``, taken at ``t = k·dt``::

    b[k]    = b[k−1] + walk · √dt · n_w          (bias at the first sample)
    reading = altitude + b[k] + σ · n_h

with each ``n`` a fresh standard normal. The reading holds between samples.

**Seeding.** The noise of sample ``k`` comes from ``key``, the block's name and
``k``, so the same key gives the same output and the draws do not depend on how
the solver stepped. Pass the run's key, e.g. ``jax.random.PRNGKey(seed)``. The
stream is the dynamic parameter ``noise_key``.

Frame
-----
world (altitude along its up axis).

Units
-----
m, s; random walk in m/√s.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jaxonomy.framework.dependency_graph import DependencyTicket

from ..data.schema import BarometerTelemetry, ValidationReport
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
    name="barometer-static",
    excitation="static",
    required_columns=("altitude",),
    duration_s=600.0,
    sample_rate_hz=50.0,
    setup_notes=(
        "Leave the sensor still and out of draughts and log the altitude it "
        "reports at its output rate. The scatter of first differences gives "
        "the white noise. The bias needs a surveyed height, and its walk a "
        "log of hours across which the weather does not change; this capture "
        "identifies neither."
    ),
)

#: Absolute floor of the scatter check, m.
_FLOOR = 1e-9


class Barometer(Sensor):
    """Sampled altitude with white noise and a random-walk bias.

    Input port ``altitude`` (m, scalar); output port ``altitude_reading``.

    Args
    ----
    dt : float
        Sample period, s. Static.
    noise_std : float
        White noise per sample, m. Default zero.
    bias : float
        Bias at the first sample, m. Default zero.
    bias_walk : float
        Random-walk density of the bias, m/√s. Default zero.
    key : jax.Array or None
        PRNG key of the run. Default ``jax.random.PRNGKey(0)``. Sets the
        dynamic parameter ``noise_key``.
    name : str
        Block name; it also separates this block's noise from its neighbours'.

    Raises
    ------
    CalibrationError
        If ``dt`` is not positive.

    Frame
    -----
    world (up axis).

    Units
    -----
    m, s, m/√s.

    Examples
    --------
    >>> baro = Barometer(dt=0.02, noise_std=0.2)
    >>> baro.dt
    0.02
    """

    sysid_protocol = _SYSID_PROTOCOL

    def __init__(
        self,
        *,
        dt: float = 0.02,
        noise_std=0.0,
        bias=0.0,
        bias_walk=0.0,
        key=None,
        name: str = "barometer",
    ):
        super().__init__(name=name)
        self._dt = check_sample_period("Barometer", dt)
        data, self._key_impl = key_data(block_key(key, name))
        self.declare_dynamic_parameter("noise_key", data)
        for parameter, value in (
            ("noise_std", noise_std),
            ("bias", bias),
            ("bias_walk", bias_walk),
        ):
            self.declare_dynamic_parameter(parameter, jnp.asarray(value, dtype=float))
        self.declare_input_port(name="altitude")
        # State layout: [bias, reading, whether it has been sampled].
        self.declare_discrete_state(default_value=jnp.zeros(3))
        self.declare_periodic_update(self._update, period=self._dt, offset=0.0)
        self.declare_output_port(
            self._reading_out,
            name="altitude_reading",
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
            default_value=jnp.asarray(0.0),
        )

    @property
    def dt(self) -> float:
        """Sample period, s."""
        return self._dt

    @property
    def noise_std(self):
        return self.dynamic_parameters["noise_std"].get()

    @property
    def bias(self):
        return self.dynamic_parameters["bias"].get()

    @property
    def bias_walk(self):
        return self.dynamic_parameters["bias_walk"].get()

    @classmethod
    def uncalibrated(cls, *, dt: float = 0.02, name: str = "barometer") -> "Barometer":
        """Return an exact altimeter: no noise and no bias."""
        return cls(dt=dt, name=name)

    def _update(self, time, state, *inputs, **params):
        step = jnp.round(time / self._dt).astype(jnp.int32)
        stream = key_from_data(params["noise_key"], self._key_impl)
        walk_key, noise_key = jax.random.split(jax.random.fold_in(stream, step))
        bias = jnp.where(
            state.discrete_state[2] == 0,
            params["bias"],
            state.discrete_state[0]
            + params["bias_walk"] * math.sqrt(self._dt) * jax.random.normal(walk_key),
        )
        altitude = jnp.reshape(inputs[0], ())
        reading = altitude + bias + params["noise_std"] * jax.random.normal(noise_key)
        return jnp.stack([bias, reading, jnp.ones(())])

    def _reading_out(self, time, state, *inputs, **params):
        return state.discrete_state[1]

    def parameter_spec(self) -> ParameterSpec:
        return ParameterSpec(("noise_std", "bias", "bias_walk"))

    def validate(self, telemetry: BarometerTelemetry) -> ValidationReport:
        """Check the declared noise against a trace of a still altimeter.

        The noise is estimated from first differences, so a slow bias does not
        inflate it. Bias and walk are not checked.

        Args
        ----
        telemetry : BarometerTelemetry
            Altitude reported by a sensor that did not move.

        Returns
        -------
        ValidationReport
            ``ok`` if the scatter is within a factor of 1.5 of the declared one.

        Frame
        -----
        world (up axis).

        Units
        -----
        m.
        """
        altitude = np.asarray(telemetry.altitude, dtype=np.float64)
        walk = float(self.bias_walk)
        declared = np.sqrt(
            float(self.noise_std) ** 2 + 0.5 * walk**2 / telemetry.sample_rate_hz
        )
        report = ValidationReport()
        check_scatter(
            report,
            "altitude noise",
            "m",
            difference_scatter(altitude),
            np.asarray(declared),
            altitude.shape[0],
            _FLOOR,
        )
        return report


__all__ = ["Barometer"]
