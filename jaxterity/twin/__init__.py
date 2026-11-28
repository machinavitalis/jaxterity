# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Per-unit attested digital twin.

A :class:`Twin` composes a calibrated :class:`~jaxterity.robot.Robot` with the
off-body physics a *specific physical unit* exhibits (per-servo heat; a shared
battery for a mobile base) and the unit's identity (serial + provenance). It is
the object the predictive self-check rolls forward, and the unit
identity the attestation chain (ADR-008) binds a deployment to.

:func:`so101_twin` builds a bench SO-101 twin from the calibrated zoo robot with
the representative (un-fitted) thermal parameters its URDF's actuators carry
(:attr:`~jaxterity.robot.Transmission.thermal`); :func:`lekiwi_twin` adds the
shared battery (the brownout path); :func:`unitree_g1_twin` builds the 29-servo G1
unit twin with per-joint-class thermal defaults, a nominal per-servo
actuation scale, and a **declared drift-parameter schema**
(:func:`g1_drift_parameters`) — the canonical fit-target set the online
re-fit / residual-monitor / unit-variance work consumes. The off-body sysid
that replaces the representative defaults with per-unit fits lives in
:func:`jaxterity.calibrate.fit_servo_thermal`.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import jax.numpy as jnp

from .. import zoo
from ..calibrate._dofs import dof_joint_names
from ..errors import JaxterityError
from ..robot import ActuatorThermal, JointType, Robot
from .twin import Twin, TwinRollout

#: The SO-101 servos' thermal parameters live on the robot: each ``<actuator>``
#: in ``jaxterity/zoo/so100/so101.urdf`` carries a ``<thermal>`` element (its
#: comment says why the values are representative, not fitted), read into
#: ``robot.transmissions``. The module names they had, ``_SO101_C_TH``,
#: ``_SO101_R_TH`` and ``_SO101_K_PWR``, are deprecated: they warn on use and
#: are removed in 1.5.0 (see :func:`__getattr__`). Nothing in Jaxterity reads them.
_DEPRECATED_SO101_THERMAL = {
    "_SO101_C_TH": ("capacitance", 15.0),
    "_SO101_R_TH": ("resistance", 4.0),
    "_SO101_K_PWR": ("power_gain", 6.0),
}
_REMOVED_IN = "1.5.0"


def __getattr__(name: str) -> float:
    """The deprecated SO-101 thermal names: their old values, with a warning.

    Raises
    ------
    AttributeError
        For any other name, as a module does.
    """
    if name in _DEPRECATED_SO101_THERMAL:
        field, value = _DEPRECATED_SO101_THERMAL[name]
        warnings.warn(
            f"jaxterity.twin.{name} is deprecated and is removed in {_REMOVED_IN}: "
            "the SO-101's thermal parameters live on its actuators; read "
            f"robot.transmission_for(joint).thermal.{field}",
            DeprecationWarning,
            stacklevel=2,
        )
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: LeKiwi shared-battery defaults (3S LiPo bus). ``V_oc``/``R_int`` are FITTED
#: from the real aggregate-load capture
#: ``test/calibrate/data/lekiwi/aggregate_load_trace.json`` by
#: ``scripts/fit_twin_defaults.py`` (2026-07-22): linear-LS Thévenin fit
#: (``fit_battery_sag``), r² = 0.66 on a real 0.70 V sag, servos (1, 2, 3),
#: 960 samples. ``R_int`` is in the duty-current frame (I = i_stall·duty,
#: i_stall = 2.7 A — see ``jaxterity/calibrate/battery.py``). The per-servo
#: torque→current gain ``k_i`` is NOT identified by that trace (the fit
#: measures current from PWM duty, not torque) and stays representative:
#: k_i≈1.5 A/(N·m) (≈ 1/kt for kt≈0.67 N·m/A).
_LEKIWI_V_OC = 12.166
_LEKIWI_R_INT = 0.0653
_LEKIWI_K_I = 1.5


def _servo_thermal_arrays(
    robot: Robot,
    *,
    C_th: float | None,
    R_th: float | None,
    k_pwr: float | None,
    caller: str,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``(C_th, R_th, k_pwr)`` per actuated DOF of ``robot``, in DOF order.

    Each parameter given as a float is applied to every servo; each left
    ``None`` is read from the :class:`~jaxterity.robot.ActuatorThermal` of the
    transmission driving the DOF's joint (J/K, K/W, W/(N·m)²). Raises a
    :class:`JaxterityError` starting with ``caller`` and naming every joint
    without one, when one is needed.
    """
    joints = dof_joint_names(robot)
    n = len(joints)
    thermals: list[ActuatorThermal] = []
    if C_th is None or R_th is None or k_pwr is None:
        missing = []
        for joint in joints:
            transmission = robot.transmission_for(joint)
            if transmission is None or transmission.thermal is None:
                missing.append(joint)
            else:
                thermals.append(transmission.thermal)
        if missing:
            raise JaxterityError(
                f"{caller}: robot {robot.name!r} gives no actuator thermal "
                f"parameters for joints {missing}: no transmission drives them, "
                "or its actuator has none. Fix: add <thermal capacitance=... "
                "resistance=... power_gain=.../> to each one's <actuator> in the "
                "URDF (a Transmission with an ActuatorThermal in "
                "robot.transmissions), or pass the values explicitly."
            )

    def column(value: float | None, field: str) -> jnp.ndarray:
        if value is not None:
            return jnp.full(n, value)
        return jnp.asarray([getattr(thermal, field) for thermal in thermals])

    return (
        column(C_th, "capacitance"),
        column(R_th, "resistance"),
        column(k_pwr, "power_gain"),
    )


def so101_twin(
    serial: str,
    *,
    C_th: float | None = None,
    R_th: float | None = None,
    k_pwr: float | None = None,
    T_amb: float = 298.15,
) -> Twin:
    """Build a bench SO-101 twin from the calibrated zoo robot.

    Loads ``zoo.calibrated("so100")`` (the SO-100/SO-101 6-DoF arm) and attaches
    a per-DOF :class:`~jaxterity.physics.thermal.ServoThermal` whose parameters
    are the ones the robot's actuators carry: each DOF's joint's
    :meth:`~jaxterity.robot.Robot.transmission_for` gives its
    :class:`~jaxterity.robot.ActuatorThermal` (from the URDF's ``<thermal>``
    elements). No battery (bench unit). The SO-101's values are representative
    placeholders, not a per-unit fit.

    Args
    ----
    serial : str
        The unit's serial number.
    C_th, R_th, k_pwr : float | None
        Per-servo thermal capacitance (J/K), resistance (K/W), and torque²→power
        gain (W/(N·m)²). A value given is applied uniformly across the 6 servos;
        ``None`` (default) reads each servo's from the robot.
    T_amb : float
        Ambient temperature, K.

    Returns
    -------
    Twin
        A bench SO-101 twin with 6 thermal nodes and no battery.

    Raises
    ------
    JaxterityError
        If a parameter is read from the robot and a DOF's joint has none; the
        message names every such joint.

    Examples
    --------
    >>> twin = so101_twin("SO101-0001")  # doctest: +SKIP
    >>> twin.n_servos
    6
    """
    robot = zoo.calibrated("so100")
    C, R, k = _servo_thermal_arrays(
        robot, C_th=C_th, R_th=R_th, k_pwr=k_pwr, caller="so101_twin"
    )
    servo_names = tuple(f"servo_{i}" for i in range(C.shape[0]))
    return Twin(
        robot,
        serial=serial,
        C_th=C,
        R_th=R,
        k_pwr=k,
        T_amb=T_amb,
        servo_names=servo_names,
    )


def lekiwi_twin(
    serial: str,
    *,
    C_th: float | None = None,
    R_th: float | None = None,
    k_pwr: float | None = None,
    V_oc: float = _LEKIWI_V_OC,
    R_int: float = _LEKIWI_R_INT,
    k_i: float = _LEKIWI_K_I,
    T_amb: float = 298.15,
) -> Twin:
    """Build a LeKiwi-style twin: the SO-100 arm on a shared battery.

    Like :func:`so101_twin` but with a :class:`~jaxterity.physics.battery.BatterySag`
    so the predicted *bus voltage* (and the brownout veto) is exercised — the
    mobile-base electrical path the bench unit lacks.

    Honest scope: this attaches the shared-battery model to the SO-100 arm robot;
    the zoo has no LeKiwi *mobile base* URDF yet, so there is no wheel/base body
    in the dynamics — only the arm + the shared-bus electrical model. The default
    ``V_oc``/``R_int`` are fitted from a real aggregate-load capture of one unit
    (see ``scripts/fit_twin_defaults.py``); ``k_i`` and the thermal parameters
    the robot's actuators carry are representative, not fits.

    Args
    ----
    serial : str
        The unit's serial number.
    C_th, R_th, k_pwr : float | None
        Per-servo thermal parameters (see :func:`so101_twin`); ``None``
        (default) reads each servo's from the robot.
    V_oc, R_int : float
        Battery open-circuit voltage (V) and internal resistance (Ω).
    k_i : float
        Per-servo torque→current gain, A per N·m (applied uniformly).
    T_amb : float
        Ambient temperature, K.

    Returns
    -------
    Twin
        A battery-bearing twin (``has_battery`` is True).

    Raises
    ------
    JaxterityError
        If a thermal parameter is read from the robot and a DOF has none.

    Examples
    --------
    >>> twin = lekiwi_twin("LK-0001")  # doctest: +SKIP
    >>> twin.has_battery
    True
    """
    robot = zoo.calibrated("so100")
    C, R, k = _servo_thermal_arrays(
        robot, C_th=C_th, R_th=R_th, k_pwr=k_pwr, caller="lekiwi_twin"
    )
    n = C.shape[0]
    servo_names = tuple(f"servo_{i}" for i in range(n))
    return Twin(
        robot,
        serial=serial,
        C_th=C,
        R_th=R,
        k_pwr=k,
        V_oc=V_oc,
        R_int=R_int,
        k_i=tuple([k_i] * n),
        T_amb=T_amb,
        servo_names=servo_names,
    )


#: Representative G1 per-servo thermal defaults by actuator class, keyed by
#: the upstream effort rating (N·m, from the model's ``actuatorfrcrange``).
#: Plausible lumped values for the three Unitree joint-motor sizes and the two
#: wrist sizes — bigger motor: more thermal mass, lower resistance to ambient,
#: lower copper loss per torque². NOT a fitted calibration — no G1 hardware
#: captures exist yet; these stay representative until real G1 temperature
#: traces land (the per-unit fit is the off-body sysid path /
#: the runtime-demo online re-fit).
_G1_THERMAL_BY_EFFORT = {
    139: (180.0, 1.2, 0.02),  # hip roll, knee
    88: (150.0, 1.5, 0.04),  # hip pitch/yaw, waist yaw
    50: (90.0, 2.0, 0.10),  # ankles, waist roll/pitch
    25: (40.0, 3.0, 0.35),  # shoulders, elbow, wrist roll
    5: (15.0, 4.5, 2.0),  # wrist pitch/yaw
}

#: Joint-name fragment → effort class (N·m). Checked in order; first match
#: wins (so ``waist_yaw`` matches before the generic ``waist``, ``wrist_roll``
#: before the generic ``wrist``, ``hip_roll`` before the generic ``hip``).
_G1_EFFORT_BY_FRAGMENT = (
    ("hip_roll", 139),
    ("knee", 139),
    ("hip_", 88),
    ("waist_yaw", 88),
    ("ankle", 50),
    ("waist_", 50),
    ("shoulder", 25),
    ("elbow", 25),
    ("wrist_roll", 25),
    ("wrist_", 5),
)


def _g1_effort_class(joint_name: str) -> int:
    """The G1 joint's actuator effort class (N·m) from its name."""
    for fragment, effort in _G1_EFFORT_BY_FRAGMENT:
        if fragment in joint_name:
            return effort
    raise ValueError(
        f"Joint {joint_name!r} matches no G1 actuator class fragment "
        f"({[f for f, _ in _G1_EFFORT_BY_FRAGMENT]}). The G1 twin factory "
        "only understands the 29 upstream joint names."
    )


class DriftParameter(NamedTuple):
    """One declared drift parameter — a canonical fit target.

    The schema the online re-fit (windowed sysid), the residual monitor, and
    the unit-variance sampling all consume: each entry names one leaf of
    :meth:`Twin.identifiable_params`, with physically-motivated fit bounds.

    Fields
    ------
    path : str
        Canonical key into :meth:`Twin.identifiable_params` — e.g.
        ``"robot.left_knee_joint.friction"`` (a robot leaf) or
        ``"offbody.K_t_scale"`` (a per-servo off-body vector leaf).
    lower, upper : float
        Fit bounds (elementwise, for vector leaves).
    units : str
        SI units of the leaf (``"-"`` for dimensionless).
    description : str
        What the parameter is and why it drifts.
    """

    path: str
    lower: float
    upper: float
    units: str
    description: str


def g1_drift_parameters() -> tuple[DriftParameter, ...]:
    """The G1's declared drift-parameter schema.

    The fit-target set for the runtime work: per-leg-joint Coulomb friction
    (gear/bearing wear — the classic slow drift and the fault-precursor
    channel), the per-servo actuation scale (motor torque-constant drift /
    manufacturing variance), and the per-servo thermal resistance (cooling
    degradation). Every path resolves into
    :meth:`Twin.identifiable_params` of :func:`unitree_g1_twin`'s output.

    Returns
    -------
    tuple[DriftParameter, ...]
        Twelve leg-joint friction scalars + two per-servo vector leaves.
    """
    leg_joints = tuple(
        f"{side}_{part}_joint"
        for side in ("left", "right")
        for part in (
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        )
    )
    frictions = tuple(
        DriftParameter(
            path=f"robot.{joint}.friction",
            lower=0.0,
            upper=2.0,
            units="N·m",
            description="Coulomb friction loss — gear/bearing wear drift.",
        )
        for joint in leg_joints
    )
    return frictions + (
        DriftParameter(
            path="offbody.K_t_scale",
            lower=0.5,
            upper=1.5,
            units="-",
            description=(
                "Per-servo actuation (torque-constant) scale — motor-constant "
                "drift and per-unit manufacturing variance."
            ),
        ),
        DriftParameter(
            path="offbody.R_th",
            lower=0.5,
            upper=8.0,
            units="K/W",
            description="Per-servo thermal resistance — cooling degradation.",
        ),
    )


def unitree_g1_twin(
    serial: str,
    *,
    T_amb: float = 298.15,
) -> Twin:
    """Build a Unitree G1 unit twin from the (fixed-base) zoo robot.

    Loads ``zoo.load("unitree_g1")`` — the fixed-base 29-DoF form, whose DOFs
    map 1:1 onto the 29 joint servos — and attaches per-servo thermal
    defaults by actuator class plus a nominal (all-ones) actuation scale, so
    every leaf of the declared drift schema (:func:`g1_drift_parameters`)
    exists and is fittable from day 0. Servo names are the joint names in DOF
    order, so dashboards and recipes address servos by joint.

    Honest scope: the G1 zoo entry is uncalibrated (no ``calibrated.json``
    yet) and the thermal/actuation defaults are representative, not fits —
    this twin is the *container* the per-unit fits land in.

    Args
    ----
    serial : str
        The physical unit's serial number.
    T_amb : float
        Ambient temperature, K.

    Returns
    -------
    Twin
        A bench (battery-less) G1 twin with 29 named servos, thermal
        defaults by joint class, and ``K_t_scale = 1`` everywhere.

    Examples
    --------
    >>> twin = unitree_g1_twin("G1-0047")  # doctest: +SKIP
    >>> twin.n_servos
    29
    """
    robot = zoo.load("unitree_g1")
    joint_names = tuple(
        joint.name
        for joint in robot.joints
        if joint.joint_type not in (JointType.FIXED, JointType.FLOATING)
    )
    thermal = [_G1_THERMAL_BY_EFFORT[_g1_effort_class(name)] for name in joint_names]
    n = len(joint_names)
    return Twin(
        robot,
        serial=serial,
        C_th=jnp.asarray([row[0] for row in thermal]),
        R_th=jnp.asarray([row[1] for row in thermal]),
        k_pwr=jnp.asarray([row[2] for row in thermal]),
        K_t_scale=jnp.ones(n),
        T_amb=T_amb,
        servo_names=joint_names,
    )


# Imported at the bottom: fleet.py consumes the factories defined above, and
# aging.py -> calibrate.thermal -> calibrate.windowed imports DriftParameter
# (defined above), so the aging import must follow that definition to avoid a
# circular import.
from .aging import (  # noqa: E402
    TwinHistory,
    TwinUpdate,
    track_thermal_drift,
    update_twin_thermal,
)
from .fleet import healthy_population, latin_hypercube, sample_g1_units  # noqa: E402
from .staleness import TwinStaleness, twin_staleness  # noqa: E402

__all__ = [
    "Twin",
    "TwinRollout",
    "DriftParameter",
    "so101_twin",
    "lekiwi_twin",
    "unitree_g1_twin",
    "g1_drift_parameters",
    "latin_hypercube",
    "sample_g1_units",
    "healthy_population",
    "TwinUpdate",
    "TwinHistory",
    "update_twin_thermal",
    "track_thermal_drift",
    "TwinStaleness",
    "twin_staleness",
]
