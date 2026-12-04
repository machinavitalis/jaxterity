# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Rotors: shaft speeds to body wrench, control allocation, and the speed lag.

This module owns what every multirotor shares, independent of the airframe and
of the body-axis convention: :class:`Rotors` (where each rotor sits, which way
it pushes and spins, and its coefficients), the pure maps from rotor speeds to
wrench and back, and the first-order lag of rotor speed, as pure functions and
as the :class:`RotorDrive` block. The maps are ``jit``/``vmap``-able and
differentiable in the coefficients, positions and speeds.

Model — rotor *i* has hub position ``r_i`` (m, body axes, from the point the
wrench is about, normally the centre of mass), thrust direction ``a_i`` (unit,
body axes) and spin ``s_i`` (+1 when its angular velocity points along ``a_i``
by the right-hand rule, −1 when against). At shaft speed ``ω_i`` (rad/s, a
magnitude, never negative)::

    T_i = k_f · ω_i²                      (thrust, N, along a_i)
    Q_i = k_m · ω_i²                      (reaction torque, N·m)
    F   = Σ T_i a_i
    M   = Σ r_i × (T_i a_i) − Σ s_i Q_i a_i

Rotor drag (:func:`rotor_drag_wrench`) is the linear term of a spinning disc
moving across the air: with ``v_i`` the hub's velocity relative to the air and
``v⊥_i`` its part across ``a_i``, ``D_i = −c · ω_i · v⊥_i`` at the hub.

Nothing here assumes which way the body axes point. With z up (forward, left,
up), ``a_i = +z`` and ``s_i = +1`` is counter-clockwise seen from above; with z
down (forward, right, down), ``a_i = −z`` and the same rotor keeps ``s_i = +1``.

Not modelled: inflow (thrust falling with climb speed), ground effect, blade
flapping, the rolling moment of a disc in side flow, the dependence of the top
speed on battery voltage, and the gyroscopic and spin-up torques of the rotating
mass.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..data.schema import RotorSpeedTelemetry, ValidationReport
from ..errors import JaxterityError
from ..parameter import ParameterSpec
from ..robot._rotation import quat_to_matrix
from ..sysid.protocol import SysidProtocol
from ._base import Actuator


def _concrete(x) -> np.ndarray | None:
    """``x`` as a NumPy array, or ``None`` while JAX is tracing it."""
    return None if isinstance(x, jax.core.Tracer) else np.asarray(x)


class Rotors(eqx.Module):
    """The rotors of a multirotor: geometry, spin and coefficients.

    Args
    ----
    position : array-like, shape ``(n, 3)``
        Hub position of each rotor in body axes, from the point the wrench is
        taken about (the centre of mass), m.
    spin : sequence of ``+1`` / ``-1``, length ``n``
        ``+1`` when the rotor's angular velocity points along its thrust
        direction (right-hand rule), ``-1`` when against it. Static structure.
    k_f : float or array-like ``(n,)``
        Thrust coefficient, N·s²/rad². Must be > 0.
    k_m : float or array-like ``(n,)``
        Reaction-torque coefficient, N·m·s²/rad². Must be >= 0.
    max_speed : float or array-like ``(n,)``
        Highest shaft speed, rad/s. Must be > 0.
    axis : array-like ``(3,)`` or ``(n, 3)``
        Unit thrust direction in body axes. Default ``(0, 0, 1)``.

    Raises
    ------
    JaxterityError
        If a shape is wrong, a spin is not ``±1``, or (for values known at
        construction, not traced) a coefficient or speed is out of range or an
        axis is not a unit vector.

    Frame
    -----
    Any right-handed body frame; ``position`` and ``axis`` are in it.

    Units
    -----
    m, N·s²/rad², N·m·s²/rad², rad/s.

    Examples
    --------
    >>> rotors = quad_x(arm_length=0.25, k_f=8.5e-6, k_m=1.4e-7, max_speed=1000.0)
    >>> rotors.spin
    (1, 1, -1, -1)
    >>> rotor_wrench(rotors, jnp.full(4, 500.0)).shape
    (6,)
    """

    position: jax.Array
    k_f: jax.Array
    k_m: jax.Array
    max_speed: jax.Array
    axis: jax.Array
    spin: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, position, spin, *, k_f, k_m, max_speed, axis=(0.0, 0.0, 1.0)):
        position = jnp.asarray(position, dtype=float)
        if position.ndim != 2 or position.shape[1] != 3 or position.shape[0] < 1:
            raise JaxterityError(
                f"Rotors: position must have shape (n_rotors, 3), got "
                f"{position.shape}. Fix: give one hub position per rotor, in m."
            )
        n = position.shape[0]
        spin = tuple(spin)
        if len(spin) != n or any(s not in (1, -1) for s in spin):
            raise JaxterityError(
                f"Rotors: spin must hold one +1 or -1 per rotor ({n} of them), "
                f"got {spin}."
            )
        axis = jnp.asarray(axis, dtype=float)
        if axis.shape not in ((3,), (n, 3)):
            raise JaxterityError(
                f"Rotors: axis must have shape (3,) or ({n}, 3), got {axis.shape}."
            )
        axis = jnp.broadcast_to(axis, (n, 3))
        values = _concrete(axis)
        if values is not None and np.any(
            np.abs(np.linalg.norm(values, axis=1) - 1.0) > 1e-6
        ):
            raise JaxterityError(
                f"Rotors: each thrust axis must be a unit vector, got {values}."
            )
        for name, value, low_ok in (
            ("k_f", k_f, False),
            ("k_m", k_m, True),
            ("max_speed", max_speed, False),
        ):
            arr = jnp.asarray(value, dtype=float)
            if arr.shape not in ((), (n,)):
                raise JaxterityError(
                    f"Rotors: {name} must be a scalar or have shape ({n},), got "
                    f"{arr.shape}."
                )
            values = _concrete(arr)
            if values is not None and not np.all(values >= 0 if low_ok else values > 0):
                raise JaxterityError(
                    f"Rotors: {name} must be {'>= 0' if low_ok else '> 0'}, got "
                    f"{values}."
                )
            object.__setattr__(self, name, arr)
        self.position = position
        self.axis = axis
        self.spin = tuple(int(s) for s in spin)

    @property
    def n_rotors(self) -> int:
        """Number of rotors."""
        return len(self.spin)

    def parameter_spec(self) -> ParameterSpec:
        """The leaves a recipe may fit: hub positions and the two coefficients."""
        return ParameterSpec(("position", "k_f", "k_m"))


def quad_x(*, arm_length, k_f, k_m, max_speed, height=0.0) -> Rotors:
    """A symmetric X quadrotor in forward-left-up axes, numbered as PX4 numbers it.

    Rotor index 0..3 is PX4 motor 1..4: front-right, rear-left, front-left,
    rear-right. Motors 1 and 2 spin counter-clockwise seen from above (``spin``
    +1), motors 3 and 4 clockwise (−1), as in the PX4 airframe reference's
    "Quadrotor x" (https://docs.px4.io/main/en/airframes/airframe_reference.html),
    whose control-allocation parameter ``CA_ROTOR<i>_KM`` is positive for a
    counter-clockwise rotor.

    Args
    ----
    arm_length : float
        Distance from the centre to each rotor hub in the x-y plane, m (half
        the motor-to-motor diagonal, so half the wheelbase).
    k_f, k_m : float
        Thrust (N·s²/rad²) and reaction-torque (N·m·s²/rad²) coefficients.
    max_speed : float
        Highest shaft speed, rad/s.
    height : float
        Height of the hubs above the centre of mass, m. Default 0. It does not
        enter the thrust wrench (thrust is along z), only forces in the plane.

    Returns
    -------
    Rotors
        Four rotors with hubs at ``(±a, ±a, height)``, ``a = arm_length/√2``,
        thrusting along ``+z``. Differentiable in every argument.

    Frame
    -----
    Body x forward, y left, z up.

    Examples
    --------
    >>> rotors = quad_x(arm_length=0.25, k_f=8.5e-6, k_m=1.4e-7, max_speed=1000.0)
    >>> bool(rotors.position[0, 0] > 0 and rotors.position[0, 1] < 0)  # motor 1
    True
    """
    a = jnp.asarray(arm_length, dtype=float) / jnp.sqrt(2.0)
    h = jnp.asarray(height, dtype=float)
    position = jnp.stack(
        [
            jnp.stack([a, -a, h]),  # 1: front right
            jnp.stack([-a, a, h]),  # 2: rear left
            jnp.stack([a, a, h]),  # 3: front left
            jnp.stack([-a, -a, h]),  # 4: rear right
        ]
    )
    return Rotors(position, (1, 1, -1, -1), k_f=k_f, k_m=k_m, max_speed=max_speed)


def rotor_thrust_torque(
    rotors: Rotors, speeds: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Each rotor's thrust ``k_f ω²`` (N) and reaction torque ``k_m ω²`` (N·m).

    ``speeds`` are shaft speeds in rad/s, length ``n_rotors``, never negative:
    the square law does not know a sign. No saturation is applied here; the
    law is evaluated at the speeds the shafts turn at.
    """
    squared = jnp.asarray(speeds) ** 2
    return rotors.k_f * squared, rotors.k_m * squared


def rotor_wrench(rotors: Rotors, speeds: jax.Array) -> jax.Array:
    """The body wrench of the rotors at the given shaft speeds.

    Args
    ----
    rotors : Rotors
        Geometry and coefficients.
    speeds : Array, shape ``(n_rotors,)``
        Shaft speeds, rad/s, non-negative.

    Returns
    -------
    Array, shape ``(6,)``
        ``[Fx, Fy, Fz, Mx, My, Mz]``: force (N) and moment (N·m) about the
        point the hub positions are measured from, both in body axes.

    Frame
    -----
    Input geometry and output wrench in the same body frame.

    Units
    -----
    rad/s in, N and N·m out.

    Examples
    --------
    >>> rotors = quad_x(arm_length=0.25, k_f=8.5e-6, k_m=1.4e-7, max_speed=1000.0)
    >>> wrench = rotor_wrench(rotors, jnp.full(4, 500.0))
    >>> round(float(wrench[2]), 6), round(float(jnp.abs(wrench[3:]).max()), 9)
    (8.5, 0.0)
    """
    thrust, torque = rotor_thrust_torque(rotors, speeds)
    force = thrust[:, None] * rotors.axis
    reaction = (jnp.asarray(rotors.spin) * torque)[:, None] * rotors.axis
    moment = jnp.sum(jnp.cross(rotors.position, force) - reaction, axis=0)
    return jnp.concatenate([jnp.sum(force, axis=0), moment])


def rotor_drag_wrench(
    rotors: Rotors, speeds, coefficient, air_velocity, *, body_rate=None
) -> jax.Array:
    """The body wrench of the rotors' drag, linear in the air velocity.

    Each hub pushes back with ``−c · ω_i · v⊥_i``, where ``v⊥_i`` is the part of
    the hub's velocity relative to the air that lies across the rotor's thrust
    axis. This is the rotor-drag term of Gazebo's multicopter motor model.

    Args
    ----
    rotors : Rotors
        Geometry (the coefficients ``k_f`` and ``k_m`` are not used).
    speeds : Array, shape ``(n_rotors,)``
        Shaft speeds, rad/s.
    coefficient : float or Array ``(n_rotors,)``
        ``c``, N per (rad/s) per (m/s).
    air_velocity : Array, shape ``(3,)``
        Velocity of the point the hub positions are measured from, relative to
        the air, in body axes, m/s: ``Rᵀ (v_world − wind_world)``.
    body_rate : Array, shape ``(3,)``, optional
        Body angular velocity in body axes, rad/s (default zero); it adds
        ``ω × r_i`` to each hub's velocity.

    Returns
    -------
    Array, shape ``(6,)``
        ``[Fx, Fy, Fz, Mx, My, Mz]`` in body axes, N and N·m.

    Examples
    --------
    >>> rotors = quad_x(arm_length=0.25, k_f=8.5e-6, k_m=1.4e-7, max_speed=1000.0)
    >>> wind_on_the_nose = jnp.array([5.0, 0.0, 0.0])
    >>> drag = rotor_drag_wrench(rotors, jnp.full(4, 500.0), 8e-5, wind_on_the_nose)
    >>> round(float(drag[0]), 3)
    -0.8
    """
    speeds = jnp.asarray(speeds)
    rate = jnp.zeros(3) if body_rate is None else jnp.asarray(body_rate)
    hub = jnp.asarray(air_velocity) + jnp.cross(rate, rotors.position)
    across = hub - jnp.sum(hub * rotors.axis, axis=1, keepdims=True) * rotors.axis
    force = -(jnp.asarray(coefficient) * jnp.abs(speeds))[:, None] * across
    moment = jnp.sum(jnp.cross(rotors.position, force), axis=0)
    return jnp.concatenate([jnp.sum(force, axis=0), moment])


def rotor_generalized_force(
    rotors: Rotors, speeds, q, qd, *, wind=None, drag_coefficient=0.0
) -> jax.Array:
    """The rotors' thrust, torque and drag as a floating base's generalized force.

    For a robot whose first joint is :class:`~jaxterity.robot.JointType.FLOATING`
    (ADR-018), with the hub positions measured from the body's origin, which must
    then be its centre of mass.

    Args
    ----
    rotors : Rotors
        Geometry and coefficients, in the body's axes.
    speeds : Array, shape ``(n_rotors,)``
        Shaft speeds, rad/s.
    q : Array, shape ``(7,)``
        Position (m) and body-to-world quaternion ``(w, x, y, z)``.
    qd : Array, shape ``(6,)``
        World-frame velocity (m/s) and body-frame angular velocity (rad/s).
    wind : Array, shape ``(3,)``, optional
        Velocity of the air in world axes, m/s (default still air).
    drag_coefficient : float or Array ``(n_rotors,)``
        Rotor-drag coefficient (see :func:`rotor_drag_wrench`). Default 0.

    Returns
    -------
    Array, shape ``(6,)``
        World-frame force (N) then body-frame moment (N·m), as MuJoCo's free
        joint takes them in ``qfrc_applied``.
    """
    q, qd = jnp.asarray(q), jnp.asarray(qd)
    wind = jnp.zeros(3) if wind is None else jnp.asarray(wind)
    rotation = quat_to_matrix(q[3:7])
    wrench = rotor_wrench(rotors, speeds) + rotor_drag_wrench(
        rotors,
        speeds,
        drag_coefficient,
        rotation.T @ (qd[:3] - wind),
        body_rate=qd[3:6],
    )
    return jnp.concatenate([rotation @ wrench[:3], wrench[3:]])


def allocation_matrix(rotors: Rotors) -> jax.Array:
    """The ``(6, n_rotors)`` matrix from squared speeds to the body wrench.

    ``allocation_matrix(rotors) @ speeds**2 == rotor_wrench(rotors, speeds)``.
    Rows are ``[Fx, Fy, Fz, Mx, My, Mz]``; units N·s²/rad² and N·m·s²/rad².
    """
    n = rotors.n_rotors
    k_f = jnp.broadcast_to(rotors.k_f, (n,))
    k_m = jnp.broadcast_to(rotors.k_m, (n,))
    force = k_f[:, None] * rotors.axis
    moment = (
        jnp.cross(rotors.position, force)
        - (jnp.asarray(rotors.spin) * k_m)[:, None] * rotors.axis
    )
    return jnp.concatenate([force.T, moment.T], axis=0)


def thrust_moment_matrix(rotors: Rotors) -> jax.Array:
    """The ``(4, n_rotors)`` matrix from squared speeds to ``[T, Mx, My, Mz]``.

    ``T`` is the collective thrust along the rotors' common thrust axis, which
    is what a multirotor with parallel rotors can command together with the
    three body moments.

    Raises
    ------
    JaxterityError
        If the rotors' thrust axes are known and not parallel: such an airframe
        has side forces this four-component form would drop.
    """
    axes = _concrete(rotors.axis)
    if axes is not None and np.any(np.abs(axes - axes[0]) > 1e-9):
        raise JaxterityError(
            "thrust_moment_matrix: the rotors' thrust axes are not parallel "
            f"({axes}). A single collective thrust is defined only for parallel "
            "rotors; use allocation_matrix for the full six-component map."
        )
    full = allocation_matrix(rotors)
    return jnp.concatenate([(rotors.axis[0] @ full[:3])[None, :], full[3:]], axis=0)


class Allocation(NamedTuple):
    """What :func:`allocate` found: speeds, and what saturating them cost.

    Fields
    ------
    speeds : Array ``(n_rotors,)``
        Shaft speeds in ``[0, max_speed]``, rad/s.
    saturation : Array ``(n_rotors,)`` of int
        ``+1`` where the demand asked more than ``max_speed``, ``-1`` where it
        asked for negative thrust, ``0`` where the speed is the demand's.
    demand : Array ``(n_rotors,)``
        Squared speed asked for before saturating, rad²/s². May be negative.
    wrench : Array ``(4,)``
        ``[T, Mx, My, Mz]`` that ``speeds`` give (N, N·m): the request itself
        when nothing saturated.
    """

    speeds: jax.Array
    saturation: jax.Array
    demand: jax.Array
    wrench: jax.Array

    @property
    def saturated(self) -> jax.Array:
        """Whether any rotor hit a bound (a boolean array)."""
        return jnp.any(self.saturation != 0, axis=-1)


def allocate(rotors: Rotors, thrust, moment) -> Allocation:
    """Rotor speeds for a collective thrust and body moment, saturated and said so.

    Inverts :func:`thrust_moment_matrix` for squared speeds (the unique answer
    for four rotors; the minimum-norm one for more, which does not search the
    other solutions for one inside the bounds), then clips each to
    ``[0, max_speed²]``. A clipped rotor is flagged in ``saturation``, and the
    returned ``wrench`` is what the clipped speeds give. No axis is given
    priority over another when clipping; a controller that must keep roll and
    pitch ahead of yaw limits its yaw demand before calling this.

    Args
    ----
    rotors : Rotors
        Geometry and coefficients; the thrust axes must be parallel.
    thrust : float or Array
        Collective thrust along the thrust axis, N.
    moment : Array ``(3,)``
        Body moment ``[Mx, My, Mz]`` about the centre of mass, N·m.

    Returns
    -------
    Allocation
        Speeds, saturation flags, unclipped demand and achieved wrench.

    Raises
    ------
    JaxterityError
        If the thrust axes are not parallel (see :func:`thrust_moment_matrix`).

    Frame
    -----
    ``moment`` in the rotors' body frame; ``thrust`` along their thrust axis.

    Units
    -----
    N, N·m in; rad/s out.

    Examples
    --------
    >>> rotors = quad_x(arm_length=0.25, k_f=8.5e-6, k_m=1.4e-7, max_speed=1000.0)
    >>> out = allocate(rotors, 20.0, jnp.zeros(3))
    >>> bool(out.saturated), round(float(out.speeds[0]), 3)
    (False, 766.965)
    >>> bool(allocate(rotors, 100.0, jnp.zeros(3)).saturated)
    True
    """
    matrix = thrust_moment_matrix(rotors)
    wrench = jnp.concatenate(
        [jnp.reshape(jnp.asarray(thrust), (1,)), jnp.asarray(moment)]
    )
    if rotors.n_rotors == 4:
        demand = jnp.linalg.solve(matrix, wrench)
    else:
        demand = jnp.linalg.pinv(matrix) @ wrench
    upper = jnp.broadcast_to(rotors.max_speed, demand.shape) ** 2
    saturation = jnp.where(demand > upper, 1, jnp.where(demand < 0.0, -1, 0))
    clipped = jnp.clip(demand, 0.0, upper)
    # sqrt has no derivative at zero; a rotor pinned there contributes none.
    positive = clipped > 0.0
    speeds = jnp.where(positive, jnp.sqrt(jnp.where(positive, clipped, 1.0)), 0.0)
    return Allocation(speeds, saturation, demand, matrix @ clipped)


# --- rotor-speed lag -------------------------------------------------------


def rotor_speed_derivative(speeds, command, *, tau_up, tau_down) -> jax.Array:
    """``dω/dt = (command − ω)/τ``, with ``τ`` for spinning up or down.

    Speeds in rad/s, time constants in s. ``tau_up`` applies where the command
    is above the speed, ``tau_down`` where it is not.
    """
    speeds, command = jnp.asarray(speeds), jnp.asarray(command)
    tau = jnp.where(command > speeds, tau_up, tau_down)
    return (command - speeds) / tau


def rotor_speed_step(speeds, command, dt, *, tau_up, tau_down) -> jax.Array:
    """The speeds ``dt`` seconds later under a command held constant.

    The exact solution of :func:`rotor_speed_derivative` over the step:
    ``command + (ω − command)·exp(−dt/τ)``.
    """
    speeds, command = jnp.asarray(speeds), jnp.asarray(command)
    tau = jnp.where(command > speeds, tau_up, tau_down)
    return command + (speeds - command) * jnp.exp(-dt / tau)


_SYSID_PROTOCOL = SysidProtocol(
    name="rotor-speed-steps",
    excitation="step",
    required_columns=("command", "speed"),
    duration_s=10.0,
    sample_rate_hz=400.0,
    setup_notes=(
        "Vehicle restrained, propellers fitted (the load sets the time "
        "constants). Step one motor's speed command up and down between about "
        "30 % and 70 % of the top speed, holding each level for at least ten "
        "expected time constants, and record the command with the speed the "
        "ESC reports (bidirectional DShot or an optical tachometer). A step to "
        "full command identifies the top speed."
    ),
)


class RotorDrive(Actuator):
    """Motors and speed controllers as a first-order lag on each rotor's speed.

    Input port ``command``: the speed asked of each rotor (rad/s, length
    ``n_rotors``), clipped to ``[0, max_speed]``. Continuous state: the shaft
    speeds. Output ports ``speed`` (rad/s) and ``saturation`` (int per rotor:
    ``+1`` where the command is above ``max_speed``, ``-1`` where it is below
    zero), so a clipped command is visible downstream.

    Args
    ----
    n_rotors : int
        Number of rotors.
    tau_up, tau_down : float
        Time constants spinning up and down, s. Must be > 0.
    max_speed : float
        Highest shaft speed, rad/s. Must be > 0.
    w0 : array-like ``(n_rotors,)`` or None
        Initial shaft speeds, rad/s (default: at rest).
    name : str
        Block name.

    Raises
    ------
    JaxterityError
        If a time constant or ``max_speed`` is not positive.

    Units
    -----
    rad/s and s.

    Examples
    --------
    >>> drive = RotorDrive(tau_up=0.0125, tau_down=0.025, max_speed=1000.0)
    >>> [p.name for p in drive.output_ports]
    ['speed', 'saturation']
    """

    sysid_protocol = _SYSID_PROTOCOL

    def __init__(
        self,
        n_rotors: int = 4,
        *,
        tau_up=0.02,
        tau_down=0.02,
        max_speed=1000.0,
        w0=None,
        name: str = "rotor_drive",
    ):
        super().__init__(name=name)
        for label, value in (
            ("tau_up", tau_up),
            ("tau_down", tau_down),
            ("max_speed", max_speed),
        ):
            values = _concrete(value)
            if values is not None and not np.all(values > 0):
                raise JaxterityError(f"RotorDrive: {label} must be > 0, got {values}.")
            self.declare_dynamic_parameter(label, jnp.asarray(value, dtype=float))
        w0 = jnp.zeros(n_rotors) if w0 is None else jnp.asarray(w0, dtype=float)
        self.declare_input_port(name="command")
        self.declare_continuous_state(default_value=w0, ode=self._ode)
        self.declare_output_port(
            self._speed, name="speed", requires_inputs=False, default_value=w0
        )
        self.declare_output_port(
            self._saturation,
            name="saturation",
            default_value=jnp.zeros(n_rotors, dtype=jnp.int32),
        )

    @property
    def tau_up(self):
        return self.dynamic_parameters["tau_up"].get()

    @property
    def tau_down(self):
        return self.dynamic_parameters["tau_down"].get()

    @property
    def max_speed(self):
        return self.dynamic_parameters["max_speed"].get()

    @classmethod
    def uncalibrated(
        cls, *, n_rotors: int = 4, name: str = "rotor_drive"
    ) -> "RotorDrive":
        """Return an instance with the constructor's neutral defaults."""
        return cls(n_rotors, name=name)

    def _ode(self, time, state, *inputs, **params):
        command = jnp.clip(inputs[0], 0.0, params["max_speed"])
        return rotor_speed_derivative(
            state.continuous_state,
            command,
            tau_up=params["tau_up"],
            tau_down=params["tau_down"],
        )

    def _speed(self, time, state, *inputs, **params):
        return state.continuous_state

    def _saturation(self, time, state, *inputs, **params):
        command = inputs[0]
        return jnp.where(
            command > params["max_speed"], 1, jnp.where(command < 0.0, -1, 0)
        ).astype(jnp.int32)

    def parameter_spec(self) -> ParameterSpec:
        return ParameterSpec(("tau_up", "tau_down", "max_speed"))

    def validate(self, telemetry: RotorSpeedTelemetry) -> ValidationReport:
        """Replay one rotor's command and report the speed residual.

        Starts from the first measured speed, holds each command until the next
        sample, and warns when the RMS residual exceeds 1 % of the commanded
        range (or 1 rad/s, whichever is larger).
        """
        command = np.clip(
            np.asarray(telemetry.command, dtype=np.float64), 0.0, float(self.max_speed)
        )
        speed = np.asarray(telemetry.speed, dtype=np.float64)
        time = np.asarray(telemetry.time, dtype=np.float64)
        tau_up, tau_down = float(self.tau_up), float(self.tau_down)
        model = np.empty_like(speed)
        model[0] = speed[0]
        for k in range(1, time.size):
            u = command[k - 1]
            tau = tau_up if u > model[k - 1] else tau_down
            model[k] = u + (model[k - 1] - u) * np.exp(-(time[k] - time[k - 1]) / tau)
        rms = float(np.sqrt(np.mean((model - speed) ** 2)))
        bound = max(0.01 * float(np.ptp(command)), 1.0)
        report = ValidationReport()
        if not rms <= bound:
            report.warnings.append(
                f"rotor speed residual RMS={rms:.3g} rad/s exceeds bound "
                f"{bound:.3g} rad/s: tau_up, tau_down or max_speed do not match."
            )
        return report


__all__ = [
    "Rotors",
    "quad_x",
    "rotor_thrust_torque",
    "rotor_wrench",
    "rotor_drag_wrench",
    "rotor_generalized_force",
    "allocation_matrix",
    "thrust_moment_matrix",
    "Allocation",
    "allocate",
    "rotor_speed_derivative",
    "rotor_speed_step",
    "RotorDrive",
]
