# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Identify a multirotor's vehicle model from its own flight.

An equation-error fit: each measured quantity is set against what the model's
own equations give from the other measurements, so nothing is simulated and no
gradient crosses a flight.

* specific force at the centre of mass: thrust constant and rotor drag;
* the change of each shaft speed over a short window, against the winding
  current and the propeller's torque: torque constant and the rotating inertia
  of motor and propeller (the motor lag);
* the change of body rate over the same windows, against the moments of the
  rotors: the three principal inertias;
* the pack's terminal voltage against its open-circuit curve: its resistance.

The blocks are solved together, so an error in a rotor constant carries into the
inertias it scales. What the signals cannot tell apart is not fitted, and the
result's identifiability report names it.

Assumed known: the mass (weighed), the rotor hubs' places about the centre of
mass, the motor constant, the pack's open-circuit curve and polarisation time
constant; calm air; principal axes along the body axes. Tested on simulated
flights only.

Frame
-----
body (front, left, up) and world (x north, y west, z up).

Units
-----
SI.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..actuators.rotor import rotor_drag_wrench, rotor_wrench
from ..data.schema import MultirotorTelemetry
from ..errors import CalibrationError
from ..flight.propulsion import PackSpec, PropulsionSpec, open_circuit_voltage
from ..flight.quadrotor import Airframe
from ..robot import Robot
from ..robot._rotation import quat_to_matrix
from .protocol import SysidProtocol
from .recipes import IdentifiabilityReport, identifiability_from_jacobian
from .result import SysidResult
from .uncertainty import laplace_covariance

#: The parameters the recipe can fit, with their units.
MULTIROTOR_PARAMETERS: dict[str, str] = {
    "thrust_constant": "N/(rad/s)^2",
    "torque_constant": "N·m/(rad/s)^2",
    "motor_inertia": "kg·m^2",
    "drag_coefficient": "N/(rad/s)/(m/s)",
    "inertia_xx": "kg·m^2",
    "inertia_yy": "kg·m^2",
    "inertia_zz": "kg·m^2",
    "pack_resistance": "ohm",
}
_NAMES = tuple(MULTIROTOR_PARAMETERS)
_N = len(_NAMES)

#: A manoeuvre informs a parameter when its rows alone pin it to better than
#: this share of its nominal value (one standard deviation).
INFORMED_BELOW = 0.05
#: A parameter the whole record leaves looser than this is not fitted.
_FIT_BELOW = 0.2

#: Length of the stretches of record whose errors the covariance lets be
#: correlated, s.
_CLUSTER = 2.0

# The nuisances and the widths of their priors: accelerometer bias (3, m/s^2),
# current sensor offset (A), voltage offset from the charge estimate (V),
# polarisation at the first sample (V), polarisation resistance (share of
# nominal), and a constant angular acceleration about each body axis (3,
# rad/s^2): a centre of mass off the rotors' centre, a bent arm, a steady wind.
# An acceleration rather than a moment, so that it says nothing of the inertia.
_PRIOR_MEAN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
_PRIOR_STD = np.array([0.1, 0.1, 0.1, 0.5, 0.2, 0.4, 0.5, 10.0, 10.0, 10.0])
_NU = len(_PRIOR_MEAN)
# Starting noise of each residual: force (3), body-rate change (3), shaft-speed
# change, pack voltage. Re-estimated from the residuals.
_SIGMA0 = np.array([0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 1.5, 0.02])
_SIGMA_FLOOR = _SIGMA0 * 1e-3

# In flight: no rotor below _IDLE of the nominal hover speed, and the thrust the
# nominal constant gives within _CARRIED of the specific force along body z, both
# averaged over _SMOOTH seconds. Otherwise something else carries the weight or a
# reading is wrong, and _GUARD seconds on each side go with it.
_GRAVITY = 9.80665
_IDLE = 0.25
_CARRIED = (0.65, 1.5)
_SMOOTH = 0.2
_GUARD = 0.5
# A step between time stamps above this many median steps is a gap.
_GAP = 2.5
# Records below this rate, Hz, are fitted with a warning.
_SLOWEST_RATE = 100.0

# Residual RMS above which the model does not explain the record.
_LIMITS = {
    "force_rms": (0.5, "m/s^2"),
    "rate_rms": (0.05, "rad/s"),
    "speed_rms": (10.0, "rad/s"),
    "voltage_rms": (0.1, "V"),
}

# The entries of the data that have a row per sample, and a row per window.
_SAMPLE_KEYS = ("time", "accel", "force_thrust", "force_drag")
_WINDOW_KEYS = (
    "start",
    "stop",
    "voltage",
    "open_circuit",
    "current",
    "lagged",
    "settling",
    "rate_change",
    "cross",
    "span",
    "moment_thrust",
    "moment_torque",
    "moment_drag",
    "speed_change",
    "current_integral",
    "load_integral",
)


class MultirotorRecipe:
    """The multirotor identification recipe: ``(telemetry, robot, hints)``.

    Args
    ----
    airframe : Airframe
        The nominal vehicle: rotor places, spins and constants, drag, inertias.
    propulsion : PropulsionSpec
        The nominal motor and propeller; its motor constant is taken as true.
    battery : PackSpec
        The nominal pack; its open-circuit curve and polarisation time constant
        are taken as true.
    window : float
        Length of the windows the rate and shaft-speed equations are
        integrated over, s.
    reference_density : float
        Air density the rotor constants refer to, kg/m^3.
    model_error : float
        One standard deviation, as a share of each fitted value, for what the
        equations leave out (when within a sample period a reading was taken,
        sensor scale), added to each variance.

    Frame
    -----
    body.

    Units
    -----
    SI.

    Examples
    --------
    >>> from jaxterity.flight import x500_airframe
    >>> from jaxterity.sysid import MultirotorRecipe
    >>> from jaxterity.zoo import x500
    >>> recipe = MultirotorRecipe(x500_airframe(), x500.propulsion(),
    ...                           x500.battery())
    >>> recipe.recipe_name
    'multirotor'
    """

    recipe_name = "multirotor"
    recipe_version = "1"
    protocol = SysidProtocol(
        name="multirotor-identification-flight",
        excitation="hover, vertical steps, rate doublets, forward flight, climb "
        "(jaxterity.flight.identification_plan)",
        required_columns=(
            "accel",
            "gyro",
            "attitude",
            "velocity",
            "pack_voltage",
            "pack_current",
            "soc",
            "rotor_speed",
            "motor_current",
        ),
        duration_s=45.0,
        sample_rate_hz=250.0,
        setup_notes="calm air, weighed mass, one flight mode, clear of the ground",
    )

    def __init__(
        self,
        airframe: Airframe,
        propulsion: PropulsionSpec,
        battery: PackSpec,
        *,
        window: float = 0.1,
        reference_density: float = 1.225,
        model_error: float = 0.005,
    ):
        if not 0.0 <= model_error < 1.0:
            raise CalibrationError(
                "MultirotorRecipe: model_error is a share in [0, 1), got "
                f"{model_error}."
            )
        if not window > 0.0:
            raise CalibrationError(
                f"MultirotorRecipe: window must be > 0, got {window}."
            )
        self.airframe = airframe
        self.propulsion = propulsion
        self.battery = battery
        self.window = float(window)
        self.reference_density = float(reference_density)
        self.model_error = float(model_error)

    # -- the public calls -------------------------------------------------

    def __call__(
        self,
        telemetry: MultirotorTelemetry,
        robot: Robot,
        hints: dict | None = None,
    ) -> SysidResult:
        """Fit the vehicle model to one flight.

        Args
        ----
        telemetry : MultirotorTelemetry
            The flight. Where a rotor idles or the thrust does not carry the
            weight (on the ground), and across gaps in the time stamps, it is
            left out with a warning; crop it to the flight all the same, as a
            vehicle light on its feet passes for a flying one.
        robot : Robot
            Gives the mass (the sum of its links'), unless ``hints["mass"]``
            gives the weighed one.
        hints : dict or None
            ``mass``, kg.

        Returns
        -------
        SysidResult
            ``fitted`` holds those of :data:`MULTIROTOR_PARAMETERS` the signals
            determine; ``covariance`` their marginal variances; ``warnings``
            names what was left out and the signal that would determine it, and
            says when a residual is too large for the model to explain the
            record. ``residuals`` holds each equation's RMS residual and
            ``mass_kg``, the mass the fit was made with.

        Raises
        ------
        CalibrationError
            If the telemetry is of another type, not finite, of another number
            of rotors, or has too little flight in it.

        Frame
        -----
        body.

        Units
        -----
        SI, per :data:`MULTIROTOR_PARAMETERS`.
        """
        mass = self._mass(robot, hints)
        data, warnings = self._data(telemetry, mass)
        nominal = self._nominal()
        p, sigma, free, variance, dropped = self._solve(data, self._observable(data))
        warnings += dropped
        fitted, marginal = {}, {}
        for column, index in enumerate(np.flatnonzero(free)):
            if index < _N:
                name = _NAMES[index]
                fitted[name] = jnp.asarray(p[index] * nominal[index])
                marginal[name] = float(
                    (variance[column] + (self.model_error * p[index]) ** 2)
                    * nominal[index] ** 2
                )

        blocks = self._blocks(data, p)
        stats = {
            f"{name}_rms": float(np.sqrt(np.mean(np.square(r))))
            for name, r in blocks.items()
            if r.size
        }
        for name, value in stats.items():
            limit, unit = _LIMITS[name]
            if value > limit:
                warnings.append(
                    f"{self.recipe_name}: {name} is {value:.3g} {unit}, above {limit} "
                    f"{unit}: the model does not explain this record, whatever the "
                    "intervals say. Check the motor order, the signals' units and "
                    "time alignment, the wind, and that the record is all in flight."
                )
        return SysidResult(
            fitted=fitted,
            covariance=marginal,
            residuals=stats | {"mass_kg": mass},
            telemetry_hash=telemetry.hash().hex(),
            recipe_name=self.recipe_name,
            recipe_version=self.recipe_version,
            warnings=tuple(warnings),
            bounds={name: (0.0, float("inf")) for name in fitted},
            identifiability=self._report(data, sigma, p),
        )

    def by_segment(
        self,
        telemetry: MultirotorTelemetry,
        robot: Robot,
        segments,
        hints: dict | None = None,
    ) -> dict[str, dict[str, float]]:
        """What each stretch of a flight says about each parameter, on its own.

        Args
        ----
        telemetry, robot, hints
            As for a fit.
        segments : sequence of ``(name, t0, t1)``
            e.g. ``identification_plan().segments``, in the telemetry's time.

        Returns
        -------
        dict
            ``{segment: {parameter: relative standard deviation}}``: the
            standard deviation the segment's rows alone would leave, as a share
            of the nominal value (``inf``: not moved at all). Below
            :data:`INFORMED_BELOW` the segment informs the parameter.

        Frame
        -----
        n/a.

        Units
        -----
        dimensionless.
        """
        mass = self._mass(robot, hints)
        data, _ = self._data(telemetry, mass)
        p, sigma, _, _, _ = self._solve(data, self._observable(data))
        out = {}
        for name, t0, t1 in segments:
            part = _restrict(data, float(t0), float(t1))
            jac = self._jacobian(part, sigma, p)
            std = _marginal_std(_project(jac, _NU))
            out[name] = {n: float(s) for n, s in zip(_NAMES, std)}
        return out

    # -- inputs -----------------------------------------------------------

    def _mass(self, robot, hints) -> float:
        if hints and "mass" in hints:
            mass = float(hints["mass"])
        else:
            mass = float(
                sum(
                    float(v)
                    for k, v in robot.parameters().items()
                    if k.endswith(".mass")
                )
            )
        if not (np.isfinite(mass) and mass > 0.0):
            raise CalibrationError(
                f"{self.recipe_name}: mass must be > 0, got {mass}. Fix: pass "
                "hints={'mass': <weighed mass, kg>}."
            )
        return mass

    def _nominal(self) -> np.ndarray:
        rotors = self.airframe.rotors
        return np.array(
            [
                float(np.mean(np.asarray(rotors.k_f))),
                float(np.mean(np.asarray(rotors.k_m))),
                float(self.propulsion.inertia),
                float(self.airframe.drag_coefficient),
                *(float(j) for j in self.airframe.inertia),
                float(self.battery.resistance),
            ]
        )

    def _data(self, telemetry, mass):
        if not isinstance(telemetry, MultirotorTelemetry):
            raise CalibrationError(
                f"{self.recipe_name} requires MultirotorTelemetry; got "
                f"{type(telemetry).__name__}."
            )
        for name, array in telemetry.channel_arrays().items():
            if not np.all(np.isfinite(array)):
                raise CalibrationError(
                    f"{self.recipe_name}: telemetry channel {name!r} has "
                    "non-finite values. Fix: crop or fill them at the loader."
                )
        t = np.asarray(telemetry.time, dtype=float)
        step = max(int(round(self.window * telemetry.sample_rate_hz)), 1)
        if t.size < 20 * (step + 1):
            raise CalibrationError(
                f"{self.recipe_name}: {t.size} samples is too short; need at least "
                f"{20 * (step + 1)} (20 windows)."
            )
        # Windows share no sample, so their noise is independent.
        first = np.arange(0, t.size - step, step + 1)
        last = first + step

        def integral(x):
            dt = np.diff(t).reshape((-1,) + (1,) * (x.ndim - 1))
            total = np.concatenate(
                [
                    np.zeros((1,) + x.shape[1:]),
                    np.cumsum(0.5 * (x[1:] + x[:-1]) * dt, 0),
                ]
            )
            return total[last] - total[first]

        warnings = []
        if telemetry.sample_rate_hz < 0.95 * _SLOWEST_RATE:
            warnings.append(
                f"{self.recipe_name}: sampled at {telemetry.sample_rate_hz:.0f} Hz; "
                f"below {_SLOWEST_RATE:.0f} Hz the stated intervals can miss the truth."
            )
        if telemetry.air_density is None:
            warnings.append(
                f"{self.recipe_name}: no air density in the telemetry; the reference "
                f"{self.reference_density} kg/m^3 is assumed, and the rotor constants "
                "carry its error."
            )
            relative = np.ones(t.size)
        else:
            relative = np.asarray(telemetry.air_density) / self.reference_density

        gyro = np.asarray(telemetry.gyro, dtype=float)
        p, q, r = gyro.T
        data: dict[str, Any] = {
            "mass": mass,
            "time": t,
            "start": t[first],
            "stop": t[last],
            "accel": np.asarray(telemetry.accel, dtype=float),
            "rate_change": gyro[last] - gyro[first],
            "cross": integral(np.stack([q * r, r * p, p * q], axis=1)),
            "span": t[last] - t[first],
        }

        tau = float(self.battery.polarisation_resistance) * float(
            self.battery.polarisation_capacitance
        )
        current = np.asarray(telemetry.pack_current, dtype=float)
        lagged = np.zeros(t.size)
        decay = np.exp(-np.diff(t) / tau)
        for k, a in enumerate(decay):
            lagged[k + 1] = a * lagged[k] + (1.0 - a) * current[k]

        # Means over the windows: the noise of the current, which the pack
        # equation has on its right-hand side, averages out before it can bias
        # the resistance.
        def mean(x):
            return np.mean([x[first + j] for j in range(step + 1)], axis=0)

        data["voltage"] = mean(np.asarray(telemetry.pack_voltage, dtype=float))
        data["open_circuit"] = mean(
            np.asarray(open_circuit_voltage(self.battery, jnp.asarray(telemetry.soc)))
        )
        data["current"] = mean(current)
        data["lagged"] = mean(lagged)
        data["settling"] = mean(np.exp(-(t - t[0]) / tau))

        n_rotors = self.airframe.rotors.n_rotors
        speed = telemetry.rotor_speed
        data["has_speed"] = speed is not None
        data["has_current"] = speed is not None and telemetry.motor_current is not None
        if speed is None:
            speed = np.zeros((t.size, n_rotors))
        speed = np.asarray(speed, dtype=float)
        winding = telemetry.motor_current
        winding = np.zeros_like(speed) if winding is None else np.asarray(winding)
        for name, array in (("rotor_speed", speed), ("motor_current", winding)):
            if array.shape != (t.size, n_rotors):
                raise CalibrationError(
                    f"{self.recipe_name}: {name} has shape {array.shape}; the "
                    f"airframe has {n_rotors} rotors."
                )

        rotors = self.airframe.rotors
        one, none = jnp.ones_like(rotors.k_f), jnp.zeros_like(rotors.k_f)
        unit_thrust = eqx.tree_at(lambda x: (x.k_f, x.k_m), rotors, (one, none))
        unit_torque = eqx.tree_at(lambda x: (x.k_f, x.k_m), rotors, (none, one))
        rotation = jax.vmap(quat_to_matrix)(jnp.asarray(telemetry.attitude))
        body_velocity = jnp.einsum(
            "nij,ni->nj", rotation, jnp.asarray(telemetry.velocity)
        )
        thrust = np.asarray(
            jax.vmap(lambda w: rotor_wrench(unit_thrust, w))(jnp.asarray(speed))
        )
        torque = np.asarray(
            jax.vmap(lambda w: rotor_wrench(unit_torque, w))(jnp.asarray(speed))
        )
        drag = np.asarray(
            jax.vmap(
                lambda w, v, rate: rotor_drag_wrench(rotors, w, 1.0, v, body_rate=rate)
            )(jnp.asarray(speed), body_velocity, jnp.asarray(gyro))
        )
        thrust = thrust * relative[:, None]
        torque = torque * relative[:, None]
        data["force_thrust"] = thrust[:, :3]
        data["force_drag"] = drag[:, :3]
        data["moment_thrust"] = integral(thrust[:, 3:])
        data["moment_torque"] = integral(torque[:, 3:])
        moment_drag = integral(drag[:, 3:])
        if not data["has_current"]:
            # The drag's yaw damping alone would be all that separates the
            # torque constant from the yaw inertia: too thin a thread.
            moment_drag[:, 2] = 0.0
            data["cross"][:, 2] = 0.0
        data["moment_drag"] = moment_drag

        data["speed_change"] = speed[last] - speed[first]
        data["current_integral"] = integral(np.asarray(winding, dtype=float))
        data["load_integral"] = integral(relative[:, None] * speed**2)

        if not data["has_speed"]:
            warnings.append(
                f"{self.recipe_name}: no rotor speeds, so the thrust, moments and "
                "drag that every mechanical parameter multiplies are unmeasured; "
                "only the pack resistance is fitted. Fix: record shaft speed from "
                "the speed controllers (ESC rpm telemetry)."
            )
        elif not data["has_current"]:
            warnings.append(
                f"{self.recipe_name}: no motor currents, so torque_constant and "
                "inertia_zz are known only as their ratio and motor_inertia not at "
                "all; none of the three is fitted. Fix: record winding currents "
                "from the speed controllers, or measure the propeller's torque on "
                "a thrust stand."
            )

        # Leave out what the equations do not hold for.
        keep_sample = np.ones(t.size, dtype=bool)
        keep_window = np.ones(first.size, dtype=bool)
        steps = np.diff(t)
        gap = steps > _GAP * np.median(steps)
        if gap.any():
            keep_window = np.array([not gap[a:b].any() for a, b in zip(first, last)])
            warnings.append(
                f"{self.recipe_name}: {int(gap.sum())} gap(s) in the time stamps, "
                f"{steps[gap].sum():.1f} s in all; the windows across them are left "
                "out."
            )
        if data["has_speed"]:
            constant = float(np.mean(np.asarray(rotors.k_f)))
            keep_sample = _flying(
                t,
                data["accel"][:, 2],
                constant * data["force_thrust"][:, 2] / mass,
                speed,
                np.sqrt(mass * _GRAVITY / (constant * n_rotors)),
            )
            if not keep_sample.all():
                keep_window &= np.array(
                    [keep_sample[a : b + 1].all() for a, b in zip(first, last)]
                )
                warnings.append(
                    f"{self.recipe_name}: {np.sum(~keep_sample) * np.median(steps):.1f}"
                    " s of the record is left out: a rotor idle or the thrust not "
                    "carrying the weight (on the ground, held, or a bad reading), "
                    f"with {_GUARD} s on each side. Fix: crop to the flight."
                )
        if keep_window.sum() < 20:
            raise CalibrationError(
                f"{self.recipe_name}: only {int(keep_window.sum())} windows of the "
                "record are in flight with unbroken time stamps; 20 are needed. Fix: "
                "crop to the flight; check that rotor_speed is in rad/s and that the "
                "airframe's thrust constant is this vehicle's within a third."
            )
        for key in _SAMPLE_KEYS:
            data[key] = data[key][keep_sample]
        for key in _WINDOW_KEYS:
            data[key] = data[key][keep_window]
        return data, warnings

    # -- the model --------------------------------------------------------

    def _blocks(self, data, p, xp=np) -> dict[str, Any]:
        """The residuals at ``p``: multipliers of nominal, then nuisances."""
        nominal = self._nominal()
        thrust, torque, rotating, drag = (p[i] * nominal[i] for i in range(4))
        inertia = p[4:7] * nominal[4:7]
        resistance = p[7] * nominal[7]
        bias = p[_N : _N + 3]
        offset, shift, initial, polarisation = p[_N + 3 : _N + 7]
        turn_bias = p[_N + 7 : _N + _NU]
        mass = data["mass"]
        out = {}
        empty = xp.zeros((0,))
        if data["has_speed"]:
            out["force"] = (
                data["accel"]
                - (thrust * data["force_thrust"] + drag * data["force_drag"]) / mass
                - bias
            )
            moment = (
                thrust * data["moment_thrust"]
                + torque * data["moment_torque"]
                + drag * data["moment_drag"]
            )
            xx, yy, zz = inertia
            # Without currents the yaw inertia is held where it couples roll to
            # pitch: that path alone would be all that separates it.
            coupled = zz if data["has_current"] else nominal[6]
            difference = xp.stack([coupled - yy, xx - coupled, yy - xx])
            out["rate"] = (
                data["rate_change"]
                + (difference * data["cross"] - moment) / inertia
                - turn_bias * data["span"][:, None]
            )
        else:
            out["force"] = out["rate"] = empty
        if data["has_current"]:
            k = float(self.propulsion.motor_constant)
            driven = k * (data["current_integral"] - offset * data["span"][:, None])
            load = torque * data["load_integral"]
            out["speed"] = data["speed_change"] - (driven - load) / rotating
        else:
            out["speed"] = empty
        rp = polarisation * float(self.battery.polarisation_resistance)
        out["voltage"] = data["voltage"] - (
            data["open_circuit"]
            - rp * data["lagged"]
            - resistance * data["current"]
            + shift
            - initial * data["settling"]
        )
        return out

    def _weighted(self, data, sigma, p, xp=np):
        blocks = self._blocks(data, p, xp)
        rows = []
        for key, first, width in (("force", 0, 3), ("rate", 3, 3)):
            if blocks[key].size:
                rows.append((blocks[key] / sigma[first : first + width]).reshape(-1))
        if blocks["speed"].size:
            rows.append(blocks["speed"].reshape(-1) / sigma[6])
        rows.append(blocks["voltage"] / sigma[7])
        rows.append((p[_N : _N + _NU] - _PRIOR_MEAN) / _PRIOR_STD)
        return xp.concatenate(rows)

    def _clusters(self, data) -> np.ndarray:
        """For each row of :meth:`_weighted`, the stretch of record it is from."""

        def stretch(times, width):
            index = ((times - data["time"][0]) // _CLUSTER).astype(int)
            return np.repeat(index, width)

        rows = []
        if data["has_speed"]:
            rows += [stretch(data["time"], 3), stretch(data["start"], 3)]
        if data["has_current"]:
            rows.append(stretch(data["start"], data["speed_change"].shape[1]))
        rows.append(stretch(data["start"], 1))
        used = max(int(r.max()) for r in rows) + 1
        rows.append(used + np.arange(_NU))  # each prior on its own
        return np.concatenate(rows)

    def _jacobian(self, data, sigma, p) -> np.ndarray:
        def residual(x):
            return self._weighted(data, sigma, x, jnp)

        with jax.ensure_compile_time_eval():
            return np.asarray(jax.jacfwd(residual)(jnp.asarray(p)))

    def _residual_fn(self, data, sigma, p, free):
        def residual(theta):
            full = np.array(p)
            full[free] = theta
            return self._weighted(data, sigma, full)

        return residual

    def _observable(self, data) -> np.ndarray:
        """Which entries of the vector the signals at hand can determine."""
        free = np.ones(_N + _NU, dtype=bool)
        if not data["has_speed"]:
            free[:7] = False
            free[_N : _N + 4] = False
            free[_N + 7 :] = False
        elif not data["has_current"]:
            free[[1, 2, 6]] = False
            free[_N + 3] = False
        if self._nominal()[3] == 0.0:
            raise CalibrationError(
                f"{self.recipe_name}: the nominal drag_coefficient is 0, so it "
                "cannot be fitted as a multiple of it. Fix: a nominal estimate."
            )
        return free

    def _solve(self, data, free):
        """Fit, leaving out what the record does not determine, and fit again."""
        free = np.array(free)
        dropped: list[str] = []
        while True:
            p = np.concatenate([np.ones(_N), _PRIOR_MEAN])
            sigma = np.array(_SIGMA0)
            for iteration in range(9):
                r = self._weighted(data, sigma, p)
                jac = self._jacobian(data, sigma, p)[:, free]
                # A small damping: a parameter nothing moves stays where it is.
                normal = jac.T @ jac + 1e-9 * np.eye(jac.shape[1])
                p[free] -= np.linalg.solve(normal, jac.T @ r)
                if iteration in (2, 5):
                    sigma = self._noise(data, p, sigma)
            looser = f"this record leaves it looser than {_FIT_BELOW:.0%} of nominal"
            std = _marginal_std(_project(self._jacobian(data, sigma, p), _NU))
            loose = {
                i: looser for i in range(_N) if free[i] and not std[i] <= _FIT_BELOW
            }
            if not loose:
                # The variance that will be stated, which also counts what the
                # equations fail to explain.
                variance = self._variance(data, sigma, p, free)
                for column, i in enumerate(np.flatnonzero(free)):
                    if i >= _N:
                        continue
                    if not np.sqrt(variance[column]) <= _FIT_BELOW:
                        loose[i] = looser
                    elif not p[i] > 0.0:
                        loose[i] = "the fit gives it no positive value"
            if not loose:
                return p, sigma, free, variance, dropped
            for i, why in loose.items():
                free[i] = False
                dropped.append(
                    f"{self.recipe_name}: {_NAMES[i]} is not fitted: {why}. Fix: fly "
                    "the whole identification plan, and check the signals."
                )

    def _variance(self, data, sigma, p, free) -> np.ndarray:
        """The larger of the textbook variance and the one that lets errors be
        correlated within a stretch of record (the estimator's are)."""
        residual = self._residual_fn(data, sigma, p, free)
        theta = p[free]
        jac = self._jacobian(data, sigma, p)[:, free]
        return np.maximum(
            np.diag(laplace_covariance(residual, theta, jac=jac)),
            np.diag(_clustered_covariance(residual(theta), jac, self._clusters(data))),
        )

    def _noise(self, data, p, sigma) -> np.ndarray:
        blocks = self._blocks(data, p)
        sigma = np.array(sigma)
        for key, first, width in (("force", 0, 3), ("rate", 3, 3)):
            if blocks[key].size:
                sigma[first : first + width] = np.sqrt(np.mean(blocks[key] ** 2, 0))
        if blocks["speed"].size:
            sigma[6] = np.sqrt(np.mean(blocks["speed"] ** 2))
        sigma[7] = np.sqrt(np.mean(blocks["voltage"] ** 2))
        return np.maximum(sigma, _SIGMA_FLOOR)

    def _report(self, data, sigma, p) -> IdentifiabilityReport:
        jac = _project(self._jacobian(data, sigma, p), _NU)
        return identifiability_from_jacobian(jac, _NAMES)


def _clustered_covariance(residual, jac, clusters) -> np.ndarray:
    """The sandwich covariance with errors free to correlate within a cluster."""
    bread = np.linalg.pinv(jac.T @ jac)
    scores = np.zeros((int(clusters.max()) + 1, jac.shape[1]))
    np.add.at(scores, clusters, jac * np.asarray(residual)[:, None])
    used = int(np.unique(clusters).size)
    meat = scores.T @ scores * used / max(used - 1, 1)
    return bread @ meat @ bread


def _project(jac: np.ndarray, n_nuisance: int) -> np.ndarray:
    """The parameters' columns with what the nuisances can explain taken out."""
    own = jac[:, :_N]
    other = jac[:, _N : _N + n_nuisance]
    basis, singular, _ = np.linalg.svd(other, full_matrices=False)
    basis = basis[:, singular > singular.max(initial=0.0) * 1e-12]
    return own - basis @ (basis.T @ own)


def _marginal_std(jac: np.ndarray) -> np.ndarray:
    """Each parameter's standard deviation from a whitened Jacobian."""
    moved = np.linalg.norm(jac, axis=0) > 1e-9
    std = np.full(jac.shape[1], np.inf)
    if moved.any():
        sub = jac[:, moved]
        scale = np.linalg.norm(sub, axis=0)
        normal = (sub / scale).T @ (sub / scale)
        inverse = np.linalg.inv(normal + 1e-12 * np.eye(normal.shape[0]))
        std[moved] = np.sqrt(np.diag(inverse)) / scale
    return std


def _restrict(data, t0: float, t1: float) -> dict[str, Any]:
    """The rows of ``data`` between ``t0`` and ``t1``."""
    sample = (data["time"] >= t0) & (data["time"] < t1)
    window = (data["start"] >= t0) & (data["stop"] < t1)
    out = dict(data)
    for key in _SAMPLE_KEYS:
        out[key] = data[key][sample]
    for key in _WINDOW_KEYS:
        out[key] = data[key][window]
    return out


def _flying(time, felt, thrust, speed, hover) -> np.ndarray:
    """Which samples are in flight, from the specific force and the nominal
    thrust acceleration along body z, m/s^2."""
    rate = 1.0 / np.median(np.diff(time))

    def box(x, width):
        total = np.convolve(x, np.ones(width))
        return total[(width - 1) // 2 :][: x.size]

    width = max(int(round(_SMOOTH * rate)), 1)
    count = box(np.ones(time.size), width)
    felt, thrust = box(felt, width) / count, box(thrust, width) / count
    bad = (
        (speed.min(axis=1) < _IDLE * hover)
        | (thrust < _CARRIED[0] * felt)
        | (thrust > _CARRIED[1] * felt)
    )
    return box(bad.astype(float), 2 * int(round(_GUARD * rate)) + 1) < 0.5


def fitted_multirotor(
    result: SysidResult,
    airframe: Airframe,
    propulsion: PropulsionSpec,
    battery: PackSpec,
) -> tuple[Airframe, PropulsionSpec, PackSpec]:
    """The vehicle a fit describes: nominal, with the fitted values put in.

    The airframe's rotor constants and the propeller's coefficients move
    together; the ideal rotors' spin-up and spin-down times follow the motor's
    rotating inertia. A parameter the fit left out stays nominal. The vehicle
    takes the mass the fit was made with, as the thrust constant goes with it.

    Args
    ----
    result : SysidResult
        From :class:`MultirotorRecipe`.
    airframe, propulsion, battery
        The nominal vehicle the recipe was built with.

    Returns
    -------
    (Airframe, PropulsionSpec, PackSpec)

    Frame
    -----
    body.

    Units
    -----
    SI.
    """
    value = {k: float(v) for k, v in result.fitted.items()}
    unknown = set(value) - set(_NAMES)
    if unknown:
        raise CalibrationError(
            f"fitted_multirotor: unknown parameters {sorted(unknown)}; expected a "
            "multirotor fit."
        )
    rotors = airframe.rotors
    nominal_thrust = float(np.mean(np.asarray(rotors.k_f)))
    nominal_torque = float(np.mean(np.asarray(rotors.k_m)))
    thrust = value.get("thrust_constant", nominal_thrust) / nominal_thrust
    torque = value.get("torque_constant", nominal_torque) / nominal_torque
    rotating = value.get("motor_inertia", float(propulsion.inertia)) / float(
        propulsion.inertia
    )
    xx, yy, zz = (
        value.get(name, float(nominal))
        for name, nominal in zip(
            ("inertia_xx", "inertia_yy", "inertia_zz"), airframe.inertia
        )
    )
    inertia = (xx, yy, zz)
    keys = [k for k in airframe.robot.parameters() if k.endswith(".inertia")]
    if len(keys) != 1:
        raise CalibrationError(
            "fitted_multirotor: the airframe's robot must be one rigid body, got "
            f"inertias {keys}."
        )
    robot = airframe.robot.with_parameters({keys[0]: jnp.diag(jnp.asarray(inertia))})
    new_airframe = airframe._replace(
        robot=robot,
        rotors=eqx.tree_at(
            lambda x: (x.k_f, x.k_m),
            rotors,
            (rotors.k_f * thrust, rotors.k_m * torque),
        ),
        inertia=inertia,
        drag_coefficient=value.get("drag_coefficient", airframe.drag_coefficient),
        tau_up=airframe.tau_up * rotating,
        tau_down=airframe.tau_down * rotating,
    )
    mass = (result.residuals or {}).get("mass_kg")
    if mass is not None:
        key = keys[0].removesuffix(".inertia") + ".mass"
        new_airframe = new_airframe._replace(
            robot=robot.with_parameters({key: jnp.asarray(mass)}), mass=float(mass)
        )
    new_propulsion = eqx.tree_at(
        lambda x: (x.inertia, x.thrust_coefficient, x.torque_coefficient),
        propulsion,
        (
            propulsion.inertia * rotating,
            propulsion.thrust_coefficient * thrust,
            propulsion.torque_coefficient * torque,
        ),
    )
    new_battery = eqx.tree_at(
        lambda x: x.resistance,
        battery,
        jnp.asarray(value.get("pack_resistance", float(battery.resistance))),
    )
    return new_airframe, new_propulsion, new_battery


__all__ = [
    "MULTIROTOR_PARAMETERS",
    "INFORMED_BELOW",
    "MultirotorRecipe",
    "fitted_multirotor",
]
