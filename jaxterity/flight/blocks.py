# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The cascade as diagram blocks, one per loop, each at its own rate.

``position → velocity → attitude → body rate → allocation``. Every loop's output
is a sample-and-hold port at the loop's period: it is computed from the inputs
of that instant and the block's state before this instant's update, so the loops
compose with no added step of delay. A block reading a slower one sees its
latest value; where several loops fire at once, the outer one is computed first.

The conventions are those of :mod:`jaxterity.flight.laws`: world z up, rotors
pushing along body ``+z``, quaternion ``(w, x, y, z)`` from body to world.

Default rates are the ones PX4's multicopter control architecture gives
(https://docs.px4.io/main/en/flight_stack/controller_diagrams.html): position
and velocity at 50 Hz, attitude at 250 Hz, body rate at 1 kHz. (PX4's
``IMU_GYRO_RATEMAX``, the loop rate of its rate controller, defaults to
400 Hz.) Default gains are tuned for the X500 entry with full state feedback and
are not PX4's, whose rate gains act on a normalised torque.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxonomy.framework.leaf_system import LeafSystem
from jaxonomy.framework.units import parse_unit

from ..actuators.rotor import Rotors, rotor_generalized_force
from ..errors import JaxterityError
from .laws import (
    allocate_yaw_last,
    attitude_and_thrust,
    attitude_rate_setpoint,
    rate_law,
    velocity_law,
    velocity_setpoint,
)

#: Standard gravity [m/s²] of the default MJX model.
_G = 9.81
_RAD = math.pi / 180.0


def _period(rate_hz: float, name: str) -> float:
    if not rate_hz > 0:
        raise JaxterityError(f"{name}: rate_hz must be > 0, got {rate_hz}.")
    return 1.0 / float(rate_hz)


def _declare_reset(block: LeafSystem) -> None:
    block.declare_input_port(name="reset")
    block.input_ports[-1].units = parse_unit("1")


def _held(state, reset):
    """``state``, or zeros while the optional reset input is true."""
    if not reset:
        return state
    return jnp.where(jnp.asarray(reset[0], dtype=bool), 0.0, state)


class _Block(LeafSystem):
    """A ``LeafSystem`` whose float arguments are its dynamic parameters."""

    def _parameters(self, **values) -> None:
        for name, value in values.items():
            self.declare_dynamic_parameter(name, jnp.asarray(value, dtype=float))


class PositionController(_Block):
    """Position loop: proportional on position, a bounded velocity setpoint out.

    Inputs ``position_setpoint`` (3, world, m) and ``q`` (7, as a floating
    base's); output ``velocity_setpoint`` (3, world, m/s), held between samples.

    Args
    ----
    rate_hz : float
        Loop rate.
    kp : array-like ``(3,)``
        Gains on x, y, z, 1/s (dynamic parameter).
    v_xy_max, v_up_max, v_down_max : float
        Speed bounds, m/s (PX4's ``MPC_XY_VEL_MAX``, ``MPC_Z_VEL_MAX_UP``,
        ``MPC_Z_VEL_MAX_DN`` defaults).
    """

    def __init__(
        self,
        *,
        rate_hz: float = 50.0,
        kp=(1.2, 1.2, 1.0),
        v_xy_max: float = 12.0,
        v_up_max: float = 3.0,
        v_down_max: float = 1.5,
        name: str = "position_controller",
    ):
        super().__init__(name=name)
        self.dt = _period(rate_hz, name)
        self._parameters(
            kp=kp, v_xy_max=v_xy_max, v_up_max=v_up_max, v_down_max=v_down_max
        )
        self.declare_input_port(name="position_setpoint")
        self.declare_input_port(name="q")
        self.declare_output_port(
            self._output,
            period=self.dt,
            offset=0.0,
            name="velocity_setpoint",
            default_value=jnp.zeros(3),
        )

    def _output(self, time, state, setpoint, q, **params):
        return velocity_setpoint(setpoint, q[:3], **params)


class VelocityController(_Block):
    """Velocity loop: PID on velocity, an attitude and a thrust out.

    Inputs ``velocity_setpoint`` (3, world, m/s), ``qd`` (6, as a floating
    base's) and ``yaw_setpoint`` (rad); outputs ``attitude_setpoint``
    (quaternion) and ``thrust`` (N, along body ``+z``), held between samples.
    The D term differences the measured velocity.

    Args
    ----
    mass : float
        Mass the thrust is computed for, kg (dynamic parameter).
    rate_hz : float
        Loop rate.
    kp, ki, kd : array-like ``(3,)``
        Gains, 1/s, 1/s², dimensionless (dynamic parameters).
    integral_max : float
        Bound on each integrator, m/s².
    tilt_max : float
        Largest tilt of the thrust axis, rad (PX4's ``MPC_TILTMAX_AIR``, 45°).
    a_xy_max, a_up_max, a_down_max : float
        Acceleration bounds, m/s²; ``a_down_max`` below ``gravity`` (PX4's
        ``MPC_ACC_HOR_MAX``, ``MPC_ACC_UP_MAX``, ``MPC_ACC_DOWN_MAX``).
    gravity : float
        m/s².
    reset_input : bool
        Add an input ``reset`` (boolean); while it is true the integrator is
        held at zero, as on a vehicle that is not armed.
    """

    def __init__(
        self,
        mass: float,
        *,
        rate_hz: float = 50.0,
        kp=(3.0, 3.0, 3.0),
        ki=(1.0, 1.0, 1.0),
        kd=(0.0, 0.0, 0.0),
        integral_max: float = 5.0,
        tilt_max: float = 45.0 * _RAD,
        a_xy_max: float = 5.0,
        a_up_max: float = 4.0,
        a_down_max: float = 3.0,
        gravity: float = _G,
        reset_input: bool = False,
        name: str = "velocity_controller",
    ):
        super().__init__(name=name)
        self.dt = _period(rate_hz, name)
        if not (0.0 < tilt_max < math.pi / 2 and a_down_max < gravity):
            raise JaxterityError(
                f"{name}: tilt_max must be in (0, π/2) and a_down_max below "
                f"gravity, got {tilt_max} and {a_down_max}."
            )
        self._parameters(
            mass=mass,
            kp=kp,
            ki=ki,
            kd=kd,
            integral_max=integral_max,
            tilt_max=tilt_max,
            a_xy_max=a_xy_max,
            a_up_max=a_up_max,
            a_down_max=a_down_max,
            gravity=gravity,
        )
        for port in ("velocity_setpoint", "qd", "yaw_setpoint"):
            self.declare_input_port(name=port)
        if reset_input:
            _declare_reset(self)
        # [integrator (3), last velocity (3), whether it has been sampled (1)]
        self.declare_discrete_state(default_value=jnp.zeros(7))
        self.declare_periodic_update(self._update, period=self.dt, offset=0.0)
        self.declare_output_port(
            self._attitude,
            period=self.dt,
            offset=0.0,
            name="attitude_setpoint",
            default_value=jnp.array([1.0, 0.0, 0.0, 0.0]),
        )
        self.declare_output_port(
            self._thrust,
            period=self.dt,
            offset=0.0,
            name="thrust",
            default_value=jnp.asarray(float(mass) * float(gravity)),
        )

    def _law(self, state, setpoint, qd, params):
        x = state.discrete_state
        velocity = qd[:3]
        derivative = (velocity - x[3:6]) / self.dt * x[6]
        return velocity_law(
            setpoint,
            velocity,
            x[:3],
            derivative,
            dt=self.dt,
            **{
                k: params[k]
                for k in (
                    "kp",
                    "ki",
                    "kd",
                    "integral_max",
                    "a_xy_max",
                    "a_up_max",
                    "a_down_max",
                )
            },
        )

    def _setpoints(self, state, setpoint, qd, yaw, params):
        law = self._law(state, setpoint, qd, params)
        return attitude_and_thrust(
            law.acceleration,
            yaw,
            mass=params["mass"],
            gravity=params["gravity"],
            tilt_max=params["tilt_max"],
        )

    def _attitude(self, time, state, setpoint, qd, yaw, *reset, **params):
        return self._setpoints(state, setpoint, qd, yaw, params)[0]

    def _thrust(self, time, state, setpoint, qd, yaw, *reset, **params):
        return self._setpoints(state, setpoint, qd, yaw, params)[1]

    def _update(self, time, state, setpoint, qd, yaw, *reset, **params):
        law = self._law(state, setpoint, qd, params)
        return _held(jnp.concatenate([law.integral, qd[:3], jnp.ones(1)]), reset)


class AttitudeController(_Block):
    """Attitude loop: quaternion error with tilt priority, a body rate out.

    Inputs ``attitude_setpoint`` (quaternion) and ``q`` (7); output
    ``rate_setpoint`` (3, body, rad/s), held between samples. The law is
    :func:`~jaxterity.flight.laws.attitude_rate_setpoint`.

    Args
    ----
    rate_hz : float
        Loop rate.
    kp : array-like ``(3,)``
        Gains about body x, y, z, 1/s (dynamic parameter).
    yaw_weight : float
        In ``(0, 1]`` (PX4's ``MC_YAW_WEIGHT``, 0.4).
    rate_max : array-like ``(3,)``
        Bounds on the rate setpoint, rad/s.
    """

    def __init__(
        self,
        *,
        rate_hz: float = 250.0,
        kp=(6.5, 6.5, 2.0),
        yaw_weight: float = 0.4,
        rate_max=(220.0 * _RAD, 220.0 * _RAD, 90.0 * _RAD),
        name: str = "attitude_controller",
    ):
        super().__init__(name=name)
        self.dt = _period(rate_hz, name)
        if not 0.0 < yaw_weight <= 1.0:
            raise JaxterityError(
                f"{name}: yaw_weight must be in (0, 1], got {yaw_weight}."
            )
        self._parameters(kp=kp, yaw_weight=yaw_weight, rate_max=rate_max)
        self.declare_input_port(name="attitude_setpoint")
        self.declare_input_port(name="q")
        self.declare_output_port(
            self._output,
            period=self.dt,
            offset=0.0,
            name="rate_setpoint",
            default_value=jnp.zeros(3),
        )

    def _output(self, time, state, setpoint, q, **params):
        return attitude_rate_setpoint(setpoint, q[3:7], **params)


class RateController(_Block):
    """Body-rate loop: PID in angular acceleration, a body moment out.

    Inputs ``rate_setpoint`` (3, rad/s) and ``qd`` (6); output ``moment``
    (3, body, N·m), held between samples. The D term differences the measured
    rate. See :func:`~jaxterity.flight.laws.rate_law`.

    Args
    ----
    inertia : array-like ``(3,)``
        Principal moments the moment is computed for, kg·m² (dynamic).
    rate_hz : float
        Loop rate.
    kp, ki, kd : array-like ``(3,)``
        Gains, 1/s, 1/s², dimensionless (dynamic parameters).
    integral_max : float
        Bound on each integrator, rad/s².
    alpha_max : array-like ``(3,)``
        Bounds on the angular acceleration asked for, rad/s². Yaw's is far the
        smallest: it is made by reaction torque alone.
    reset_input : bool
        Add an input ``reset`` (boolean); while it is true the integrator is
        held at zero, as on a vehicle that is not armed.
    """

    def __init__(
        self,
        inertia,
        *,
        rate_hz: float = 1000.0,
        kp=(20.0, 20.0, 8.0),
        ki=(5.0, 5.0, 2.0),
        kd=(0.0, 0.0, 0.0),
        integral_max: float = 3.0,
        alpha_max=(40.0, 40.0, 3.0),
        reset_input: bool = False,
        name: str = "rate_controller",
    ):
        super().__init__(name=name)
        self.dt = _period(rate_hz, name)
        self._parameters(
            inertia=inertia,
            kp=kp,
            ki=ki,
            kd=kd,
            integral_max=integral_max,
            alpha_max=alpha_max,
        )
        self.declare_input_port(name="rate_setpoint")
        self.declare_input_port(name="qd")
        if reset_input:
            _declare_reset(self)
        # [integrator (3), last rate (3), whether it has been sampled (1)]
        self.declare_discrete_state(default_value=jnp.zeros(7))
        self.declare_periodic_update(self._update, period=self.dt, offset=0.0)
        self.declare_output_port(
            self._moment,
            period=self.dt,
            offset=0.0,
            name="moment",
            default_value=jnp.zeros(3),
        )

    def _law(self, state, setpoint, qd, params):
        x = state.discrete_state
        rate = qd[3:6]
        derivative = (rate - x[3:6]) / self.dt * x[6]
        return rate_law(setpoint, rate, x[:3], derivative, dt=self.dt, **params)

    def _moment(self, time, state, setpoint, qd, *reset, **params):
        return self._law(state, setpoint, qd, params).moment

    def _update(self, time, state, setpoint, qd, *reset, **params):
        law = self._law(state, setpoint, qd, params)
        return _held(jnp.concatenate([law.integral, qd[3:6], jnp.ones(1)]), reset)


class ControlAllocator(LeafSystem):
    """Thrust and moment to rotor-speed commands, yaw given up first.

    Inputs ``thrust`` (N) and ``moment`` (3, N·m); outputs ``speed_command``
    (rad/s per rotor, inside the rotors' bounds), ``saturation`` (int per rotor:
    ``+1`` above the top speed, ``-1`` below zero) and ``yaw_share`` (the part of
    the yaw demand kept, 1 when all of it). No state and no rate of its own: it
    follows its inputs. See :func:`~jaxterity.flight.laws.allocate_yaw_last`.
    """

    def __init__(self, rotors: Rotors, *, name: str = "control_allocator"):
        super().__init__(name=name)
        self.rotors = rotors
        n = rotors.n_rotors
        self.declare_input_port(name="thrust")
        self.declare_input_port(name="moment")
        self.declare_output_port(
            lambda time, state, thrust, moment: (
                allocate_yaw_last(rotors, thrust, moment)[0].speeds
            ),
            name="speed_command",
            default_value=jnp.zeros(n),
        )
        self.declare_output_port(
            lambda time, state, thrust, moment: allocate_yaw_last(
                rotors, thrust, moment
            )[0].saturation.astype(jnp.int32),
            name="saturation",
            default_value=jnp.zeros(n, dtype=jnp.int32),
        )
        self.declare_output_port(
            lambda time, state, thrust, moment: allocate_yaw_last(
                rotors, thrust, moment
            )[1],
            name="yaw_share",
            default_value=jnp.asarray(1.0),
        )


class RotorForce(LeafSystem):
    """The airframe's rotors: shaft speeds to a floating base's generalized force.

    Inputs ``speeds`` (rad/s per rotor), ``q`` (7), ``qd`` (6), ``wind``
    (3, world, m/s) and, with ``density_input``, ``density`` (kg/m³);
    output ``force`` (6), to add to a floating-base
    :class:`~jaxterity.robot.RobotBlock`'s ``tau``. See
    :func:`~jaxterity.actuators.rotor_generalized_force`.

    Args
    ----
    rotors : Rotors
        Geometry and coefficients.
    drag_coefficient : float
        Rotor-drag coefficient (dynamic parameter).
    density_input : bool
        Take the air density from an input: ``k_f`` and ``k_m`` are then scaled
        by ``density / reference_density``. The drag term is not scaled.
    reference_density : float
        The density the rotors' coefficients were taken at, kg/m³.
    """

    def __init__(
        self,
        rotors: Rotors,
        *,
        drag_coefficient: float = 0.0,
        density_input: bool = False,
        reference_density: float = 1.225,
        name: str = "rotor_force",
    ):
        super().__init__(name=name)
        self.rotors = rotors
        self.reference_density = float(reference_density)
        self.declare_dynamic_parameter(
            "drag_coefficient", jnp.asarray(drag_coefficient, dtype=float)
        )
        ports = ("speeds", "q", "qd", "wind")
        for port in ports + (("density",) if density_input else ()):
            self.declare_input_port(name=port)
        self.declare_output_port(
            self._force, name="force", default_value=jnp.asarray(np.zeros(6))
        )

    def _force(self, time, state, speeds, q, qd, wind, *density, **params):
        rotors = self.rotors
        if density:
            scale = density[0] / self.reference_density
            rotors = eqx.tree_at(
                lambda r: (r.k_f, r.k_m),
                rotors,
                (rotors.k_f * scale, rotors.k_m * scale),
            )
        return rotor_generalized_force(
            rotors,
            speeds,
            q,
            qd,
            wind=wind,
            drag_coefficient=params["drag_coefficient"],
        )


__all__ = [
    "PositionController",
    "VelocityController",
    "AttitudeController",
    "RateController",
    "ControlAllocator",
    "RotorForce",
]
