# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

r"""A joint's friction fitted to its log's replay: the simulation error weighed.

WHY THIS EXISTS.  :func:`~jaxterity.calibrate.identify_closed_loop` is an
*equation-error* fit: the rigid-body torque plus friction must equal the servo's
delivered torque at each sample, so it scores a fit by its torque residual. A
unit's twin is judged another way: the log's servo effort drives the joint open
loop through the twin (:func:`replay_commanded_capture`) and the position and
velocity it gives are held to a band (:func:`replay_parity`). The two disagree.
On the SO-101's field log (``validation_shoulder_pan.json`` replayed through the
twin of the unit's commissioning checkup, with that checkup's ``K_t`` and offset)
the torque fit lowers the held-out torque error 14.6 % against the current fit,
yet its replay leaves the position band 0.88 s in (0.103 rad against a 0.066 rad
band), where the current fit's stays inside (0.041 rad).

THE FIT.  :func:`identify_simulation_error` is the *output-error* fit: it chooses
the joint's damping and Coulomb friction that make the replay match the log on
the fit window, each signal (position, and velocity when the log carries the
servo's speed) weighed by its own range. The servo's effort goes through a
measurement calibration the caller states (``K_t`` and its offset, normally the
unit's checkup's, as its twin replays with), held fixed, so the fitted friction
is the one the twin's replay will use. A projected Levenberg-Marquardt keeps both
parameters at or above zero; a parameter the replay would take below zero is
kept at zero and named in a warning. Each replay is one MuJoCo rollout, so the
Jacobian is by finite differences (two rollouts a step).

WHAT IT REPORTS.  Both scores, so a fit that lowers one and raises the other says
so where it is made: the replay's RMS error per signal on the whole capture
against its band, and the held-out torque error scored as
:func:`~jaxterity.calibrate.compare_fits` scores any fit
(:func:`~jaxterity.calibrate.cross_trajectory_validation` on the held-out tail).
On the field log above it never leaves either band (position 0.026 rad, velocity
0.20 rad/s) at a held-out torque error of 0.180 N·m, against the torque fit's
0.150 N·m, the current fit's 0.176 N·m and the frictionless model's 0.192 N·m:
neither fit lowers both errors, and each result says which way it went.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping

import numpy as np

from ..diagnostics.parity import ParityReport, parity_report
from ..errors import CalibrationError
from ..robot import Robot
from ..sysid import SysidResult
from .closed_loop import (
    _DEFAULT_EPS,
    _DEFAULT_FC,
    _DEFAULT_TRAIN_FRAC,
    CommandedCapture,
    _check_gravity,
    _gravity_torque,
    cross_trajectory_validation,
    held_out_window,
)

RECIPE_NAME = "active.simulation_error"
RECIPE_VERSION = "1.0"
#: The acceptance band of a replayed signal: this fraction of its logged range
#: (the usual ±10 % of full scale of a model validation).
BAND_FRAC = 0.10
#: How long, s, a replayed signal's error must stay outside its band to count as
#: leaving it (a one-sample spike in a quantized channel does not).
DWELL_S = 0.25
#: The window, s, whose position slope sets the replay's initial velocity.
_START_SLOPE_S = 0.05
#: The armature, as a multiple of the largest joint-space inertia at the pose,
#: that holds the other joints: they then take no acceleration from the moving
#: joint, so it moves with its locked inertia, as inverse dynamics assumes.
_HOLD_ARMATURE = 1e8
_CHANNELS = ("damping", "friction")


def _held_model(robot: Any, capture: CommandedCapture) -> Any:
    """A MuJoCo model with every joint but the capture's held at its pose.

    ``robot`` is a :class:`Robot` (compiled from its MJCF) or a compiled
    ``mujoco.MjModel`` (copied: the caller's model is not changed). Raises
    ``KeyError`` when the capture's joint is not a joint of it.
    """
    import copy

    import mujoco

    model = (
        copy.deepcopy(robot)
        if isinstance(robot, mujoco.MjModel)
        else mujoco.MjModel.from_xml_string(robot.to_mjcf())
    )
    dof = int(model.joint(capture.joint).dofadr[0])
    data = mujoco.MjData(model)
    for name, value in zip(capture.dof_names, capture.pose_rad):
        data.qpos[int(model.joint(name).qposadr[0])] = float(value)
    mujoco.mj_forward(model, data)
    inertia = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, inertia)
    held = np.arange(model.nv) != dof
    model.dof_armature[held] += _HOLD_ARMATURE * float(np.max(np.diag(inertia)))
    return model


def _replay(
    model: Any,
    capture: CommandedCapture,
    K_t: float,
    load_offset: float,
    gravity: np.ndarray | None = None,
):
    """Drive ``model``'s excited joint with the capture's effort, the rest held.

    ``gravity``: the model's gravity torque at each logged pose, added to the
    effort (``gravity="model"``), or ``None`` when the proxy carries it.
    """
    import mujoco

    t = np.asarray(capture.t, dtype=float)
    q_log = np.asarray(capture.q, dtype=float)
    data = mujoco.MjData(model)
    joint = model.joint(capture.joint)
    qadr, dadr = int(joint.qposadr[0]), int(joint.dofadr[0])
    for name, value in zip(capture.dof_names, capture.pose_rad):
        data.qpos[int(model.joint(name).qposadr[0])] = float(value)
    head = t <= t[0] + _START_SLOPE_S
    slope = (
        float(np.polyfit(t[head], q_log[head], 1)[0]) if int(head.sum()) >= 2 else 0.0
    )
    data.qpos[qadr], data.qvel[dadr] = float(q_log[0]), slope
    hold = data.qpos.copy()
    torque = K_t * np.asarray(capture.load_proxy, dtype=float) + load_offset
    if gravity is not None:
        torque = torque + gravity
    q, qd = np.empty(len(t)), np.empty(len(t))
    q[0], qd[0] = data.qpos[qadr], data.qvel[dadr]
    timestep = float(model.opt.timestep)
    try:
        for k in range(1, len(t)):
            span = float(t[k] - t[k - 1])
            steps = max(1, int(np.ceil(span / timestep - 1e-9)))
            model.opt.timestep = span / steps
            for _ in range(steps):
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[dadr] = torque[k - 1]
                mujoco.mj_step(model, data)
                position, velocity = float(data.qpos[qadr]), float(data.qvel[dadr])
                data.qpos[:], data.qvel[:] = hold, 0.0
                data.qpos[qadr], data.qvel[dadr] = position, velocity
            q[k], qd[k] = data.qpos[qadr], data.qvel[dadr]
    finally:
        model.opt.timestep = timestep
    return q, qd


def replay_commanded_capture(
    robot: Any,
    capture: CommandedCapture,
    *,
    K_t: float,
    load_offset: float,
    gravity: str = "proxy",
) -> tuple[np.ndarray, np.ndarray]:
    """The excited joint's motion when the capture's logged effort drives the robot.

    Open loop: the servo's torque ``K_t * load_proxy + load_offset`` (the
    measurement calibration of the duty proxy, normally the unit's checkup's),
    held over each sample interval, is applied to the excited joint of
    ``robot.to_mjcf()``; the other joints are held at the capture's pose, as
    their servos held them. Held means locked: they take an armature far above
    the arm's inertia, so they do not accelerate within a step and the joint
    moves with its locked inertia, the inertia
    :func:`~jaxterity.calibrate.identify_closed_loop`'s inverse dynamics uses
    (resetting them after each step instead lets them move within it, and the
    joint then runs with the lower inertia of the free chain: 2.5 % lower for
    the SO-101's shoulder_pan at its field log's pose, which raises that log's
    position error under the unit's current fit from 0.041 to 0.066 rad).
    The joint starts at the capture's first position, at the slope of its first
    50 ms, and each sample interval is stepped in whole steps of at most the
    model's timestep, so the simulated clock is the capture's. The joint's
    damping and Coulomb friction are the robot's own (MuJoCo's ``damping`` and
    ``frictionloss``): replay a fit with ``fit.apply_to(robot)``.

    With ``gravity="model"`` the servo's torque also carries the robot's own
    gravity torque at each logged pose (MuJoCo's bias force at rest, held over
    each interval like the effort), as
    :func:`~jaxterity.calibrate.identify_closed_loop` with ``gravity="model"``
    fits ``K_t`` and the offset to: the joint then holds the logged pose
    against gravity, and the proxy drives what is left. Replay a fit in the
    mode its ``K_t`` and offset were fitted in.

    Args
    ----
    robot : Robot | mujoco.MjModel
        The unit's model (e.g. ``report.apply_to(zoo.load("so100"))``), or its
        compiled MuJoCo model (``mujoco.MjModel.from_xml_string(robot.to_mjcf())``,
        with any change to its damping or friction already made). A compiled
        model is copied: the caller's is not changed.
    capture : CommandedCapture
        The log (:func:`~jaxterity.calibrate.load_commanded_capture`).
    K_t : float
        N·m per unit of the duty proxy.
    load_offset : float
        N·m added to the scaled proxy.
    gravity : str
        ``"proxy"`` (default): the scaled proxy is the servo's whole torque.
        ``"model"``: the robot's gravity torque at each logged pose is added.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Position (rad) and velocity (rad/s) at each sample time, shape ``(n,)``,
        to compare with ``capture.q`` and ``capture.qd_measured``.

    Raises
    ------
    CalibrationError
        If the excited joint is not a joint of ``robot``, or ``gravity`` is not
        ``"proxy"`` or ``"model"``.

    Units
    -----
    rad, rad/s, N·m, s.
    """
    by_model = _check_gravity(gravity, "replay_commanded_capture")
    try:
        model = _held_model(robot, capture)
    except KeyError as exc:
        raise CalibrationError(
            f"replay_commanded_capture: {capture.joint!r} is not a joint of the "
            "robot; replay the capture through the robot it was measured on."
        ) from exc
    return _replay(
        model,
        capture,
        float(K_t),
        float(load_offset),
        _gravity_torque(model, capture) if by_model else None,
    )


def _logged(capture: CommandedCapture) -> dict[str, np.ndarray]:
    out = {"q": np.asarray(capture.q, dtype=float)}
    if capture.qd_measured is not None:
        out["qd"] = np.asarray(capture.qd_measured, dtype=float)
    return out


def replay_parity(
    robot: Any,
    capture: CommandedCapture,
    *,
    K_t: float,
    load_offset: float,
    band_frac: float = BAND_FRAC,
    dwell_s: float = DWELL_S,
    gravity: str = "proxy",
) -> ParityReport:
    """The capture replayed through the robot, each signal judged against its band.

    :func:`replay_commanded_capture`, then
    :func:`~jaxterity.diagnostics.parity_report` of the replayed position (and
    velocity, when the capture carries the servo's speed) against the logged
    one: the RMS and peak error per signal, its band (``band_frac`` of the
    logged signal's range), and the first time, from the capture's start, the
    error leaves the band and stays out for ``dwell_s``. ``within_band()``
    says which signals pass.

    Args
    ----
    robot : Robot | mujoco.MjModel
        The unit's model, with the fit to judge bound (``fit.apply_to(robot)``),
        or its compiled MuJoCo model (as :func:`replay_commanded_capture`).
    capture : CommandedCapture
        The log.
    K_t, load_offset : float
        The measurement calibration of the duty proxy (N·m per unit, N·m).
    band_frac : float
        Each signal's band as a fraction of its logged range (default 0.10).
    dwell_s : float
        How long the error must stay outside its band to count (default 0.25 s).
    gravity : str
        ``"proxy"`` (default) or ``"model"``: whether the replay adds the
        robot's gravity torque at each logged pose
        (:func:`replay_commanded_capture`).

    Returns
    -------
    ParityReport
        Per signal ``q`` (rad) and ``qd`` (rad/s): ``rms``, ``peak``,
        ``bands`` and ``first_exceedance`` (s from the capture's start).

    Raises
    ------
    CalibrationError
        If ``band_frac`` is not in ``(0, 1)``, ``dwell_s`` is negative, or
        ``gravity`` is unknown.
    """
    if not 0.0 < band_frac < 1.0 or dwell_s < 0.0:
        raise CalibrationError(
            f"replay_parity: band_frac must be in (0, 1) and dwell_s >= 0; got "
            f"{band_frac} and {dwell_s}."
        )
    q, qd = replay_commanded_capture(
        robot, capture, K_t=K_t, load_offset=load_offset, gravity=gravity
    )
    logged = _logged(capture)
    replayed = {"q": q, "qd": qd}
    bands = {name: band_frac * float(np.ptp(v)) for name, v in logged.items()}
    return parity_report(
        {name: replayed[name] for name in logged},
        logged,
        time=np.asarray(capture.t, dtype=float) - float(capture.t[0]),
        bands=bands,
        dwell=dwell_s,
    )


def _joint_friction(robot: Robot, joint: str) -> tuple[float, float]:
    """The robot's own damping and Coulomb friction on ``joint`` (its MJCF's)."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(robot.to_mjcf())
    dof = int(model.joint(joint).dofadr[0])
    return float(model.dof_damping[dof]), float(model.dof_frictionloss[dof])


def identify_simulation_error(
    robot: Robot,
    capture: CommandedCapture,
    *,
    K_t: float,
    load_offset: float,
    train_frac: float = _DEFAULT_TRAIN_FRAC,
    start: Mapping[str, float] | None = None,
    band_frac: float = BAND_FRAC,
    max_iterations: int = 50,
    fc: float = _DEFAULT_FC,
    eps: float = _DEFAULT_EPS,
    gravity: str = "proxy",
) -> SysidResult:
    """Fit a joint's damping and Coulomb friction to its log's replay (output error).

    The simulation-error counterpart of
    :func:`~jaxterity.calibrate.identify_closed_loop` (module docstring): replay
    the first ``train_frac`` of the capture through ``robot``
    (:func:`replay_commanded_capture`, the effort through the stated ``K_t`` and
    ``load_offset``, held fixed) and choose the excited joint's damping and
    friction that minimise the replay's squared error, position and (when the
    capture carries the servo's speed) velocity, each divided by its logged range
    on the fit window. A projected Levenberg-Marquardt with finite-difference
    Jacobians keeps both at or above zero, from ``start`` (default: the robot's
    own values on the joint). The rest of the capture is held out for the torque
    score.

    Use it when the fit will be judged by replaying a log through the twin, and
    give it the measurement calibration that replay uses. It fits only the plant
    friction: the duty proxy's scale and offset are the caller's.

    Args
    ----
    robot : Robot
        The unit's model (its other joints' values, its rigid body). The fit
        replaces the excited joint's damping and friction.
    capture : CommandedCapture
        The log (:func:`~jaxterity.calibrate.load_commanded_capture`).
    K_t, load_offset : float
        The measurement calibration of the duty proxy the replay drives with
        (N·m per unit, N·m), normally the unit's checkup's
        (``JointCheckup.K_t``, ``JointCheckup.load_offset``).
    train_frac : float
        Fraction of the capture fitted; the rest is the held-out tail.
    start : Mapping[str, float] | None
        ``{"<joint>.damping": ..., "<joint>.friction": ...}`` to start from;
        default the robot's own.
    band_frac : float
        The band the reported replay is judged against, as a fraction of each
        logged signal's range (default 0.10, as :func:`replay_parity`).
    max_iterations : int
        Levenberg-Marquardt iterations at most.
    fc, eps : float
        Derivative cutoff (Hz) and Coulomb smoothing (rad/s) of the held-out
        torque score, as :func:`~jaxterity.calibrate.compare_fits` takes them.
    gravity : str
        ``"proxy"`` (default) or ``"model"``: whether the replay adds the
        robot's gravity torque at each logged pose, and the held-out torque
        score takes it from the model
        (:func:`replay_commanded_capture`). Give the mode ``K_t`` and
        ``load_offset`` were fitted in (``JointCheckup.gravity``).

    Returns
    -------
    SysidResult
        ``fitted``: ``{joint}.damping`` and ``{joint}.friction``. ``covariance``:
        the diagonal of ``s² (JᵀJ)⁻¹`` at the optimum, for both (local, and
        optimistic: an open-loop replay's errors are correlated in time); a
        parameter on its bound gets the interval centred on it, which
        ``interval(bounded=True)`` clips at zero and ``clipped()`` names.
        ``bounds``: ``(0, inf)`` for both. ``identifiability``: the
        :class:`~jaxterity.sysid.IdentifiabilityReport` of the replay's
        sensitivity at the optimum. ``residuals``: ``replay_rms_q`` /
        ``replay_band_q`` (rad) and ``replay_rms_qd`` / ``replay_band_qd``
        (rad/s) on the whole capture, ``replay_within_band`` (1.0 when every
        signal's RMS is inside its band), ``train_rms_q`` (rad, the fit
        window), the held-out torque score ``held_out_rms_baseline`` /
        ``held_out_rms_fitted`` (N·m) / ``held_out_reduction`` (as
        :func:`~jaxterity.calibrate.compare_fits` scores any fit), ``K_t`` and
        ``load_offset`` as given, ``gravity_from_model`` (1.0 or 0.0), and
        ``iterations`` / ``replays``.
        ``warnings`` names a parameter the fit left on its bound, a design the
        replay cannot tell apart, and a fit stopped by ``max_iterations``.

    Raises
    ------
    CalibrationError
        If the capture is too short to split, the excited joint is not a joint
        of ``robot``, ``start`` names another parameter, or ``gravity`` is
        unknown.

    Units
    -----
    Damping N·m·s/rad, friction N·m, positions rad, velocities rad/s.
    """
    by_model = _check_gravity(gravity, "identify_simulation_error")
    joint = capture.joint
    keys = tuple(f"{joint}.{c}" for c in _CHANNELS)
    n = capture.n_samples
    if n < 20:
        raise CalibrationError(
            f"identify_simulation_error: capture has only {n} samples; need >= 20 "
            "to fit and hold out a test split."
        )
    ntr = max(10, int(train_frac * n))
    if n - ntr < 5:
        raise CalibrationError(
            "identify_simulation_error: not enough held-out samples; lower "
            "train_frac or capture a longer excitation."
        )
    try:
        own = _joint_friction(robot, joint)
    except KeyError as exc:
        raise CalibrationError(
            f"identify_simulation_error: {joint!r} is not a joint of the robot."
        ) from exc
    if start is not None and set(start) - set(keys):
        raise CalibrationError(
            f"identify_simulation_error: start names {sorted(set(start) - set(keys))}; "
            f"it takes {list(keys)}."
        )
    theta = np.maximum(
        np.asarray(
            [float((start or {}).get(k, v)) for k, v in zip(keys, own, strict=True)]
        ),
        0.0,
    )

    window = dataclasses.replace(
        capture,
        t=capture.t[:ntr],
        q=capture.q[:ntr],
        load_proxy=capture.load_proxy[:ntr],
        qd_measured=None if capture.qd_measured is None else capture.qd_measured[:ntr],
    )
    logged = _logged(window)
    scale = {name: float(np.ptp(v)) or 1.0 for name, v in logged.items()}
    model = _held_model(robot, capture)
    dof = int(model.joint(joint).dofadr[0])
    held_gravity = _gravity_torque(model, window) if by_model else None
    replays = 0

    def residual(params: np.ndarray) -> np.ndarray:
        nonlocal replays
        model.dof_damping[dof], model.dof_frictionloss[dof] = params
        q, qd = _replay(model, window, float(K_t), float(load_offset), held_gravity)
        replays += 1
        replayed = {"q": q, "qd": qd}
        return np.concatenate([(replayed[s] - logged[s]) / scale[s] for s in logged])

    def jacobian(params: np.ndarray, r0: np.ndarray) -> np.ndarray:
        jac = np.empty((r0.size, params.size))
        for i in range(params.size):
            h = 1e-4 * max(abs(params[i]), 1e-2)
            step = np.zeros_like(params)
            step[i] = h
            jac[:, i] = (residual(params + step) - r0) / h
        return jac

    r = residual(theta)
    cost = float(r @ r)
    lam = 1e-2
    converged = False
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        jac = jacobian(theta, r)
        grad = jac.T @ r
        # A parameter on its bound whose descent leaves the box is not moved.
        free = ~((theta <= 0.0) & (grad > 0.0))
        hess = jac.T @ jac
        accepted = False
        while lam < 1e10:
            step = np.zeros_like(theta)
            if free.any():
                h = hess[np.ix_(free, free)]
                step[free] = -np.linalg.solve(
                    h + lam * np.diag(np.diag(h) + 1e-12), grad[free]
                )
            trial = np.maximum(theta + step, 0.0)
            r_trial = residual(trial)
            c_trial = float(r_trial @ r_trial)
            if c_trial < cost:
                moved = trial - theta
                theta, r, lam, accepted = trial, r_trial, max(lam / 3.0, 1e-9), True
                drop, cost = cost - c_trial, c_trial
                break
            lam *= 4.0
        if not accepted or (
            np.linalg.norm(moved) <= 1e-8 * (1.0 + np.linalg.norm(theta))
            or drop <= 1e-10 * cost
        ):
            converged = True
            break

    jac = jacobian(theta, r)
    pinned = [k for k, v in zip(keys, theta, strict=True) if v <= 0.0]
    # The local curvature of the replay's error, for both parameters: one on its
    # bound gets the interval the data would give it there, centred on the bound
    # (``interval(bounded=True)`` keeps it at or above zero, ``clipped()`` names it).
    s2 = cost / max(1, r.size - theta.size)
    cov = s2 * np.linalg.pinv(jac.T @ jac)
    covariance = {k: float(cov[i, i]) for i, k in enumerate(keys)}
    from ..sysid.recipes import identifiability_from_jacobian

    identifiability = identifiability_from_jacobian(jac, keys)

    fitted = {k: np.asarray(float(v)) for k, v in zip(keys, theta, strict=True)}
    result = SysidResult(fitted=fitted)
    whole = replay_parity(
        robot.with_parameters({k: float(v) for k, v in zip(keys, theta, strict=True)}),
        capture,
        K_t=K_t,
        load_offset=load_offset,
        band_frac=band_frac,
        gravity=gravity,
    )
    torque = cross_trajectory_validation(
        robot,
        result,
        held_out_window(capture, 1.0 - train_frac),
        fc=fc,
        eps=eps,
        gravity=gravity,
    )
    residuals: dict[str, float] = {
        "train_rms_q": float(
            np.sqrt(np.mean(np.square(r[: window.n_samples] * scale["q"])))
        ),
        "replay_within_band": float(all(whole.within_band().values())),
        "held_out_rms_baseline": torque["rms_baseline"],
        "held_out_rms_fitted": torque["rms_fitted"],
        "held_out_reduction": torque["reduction"],
        "K_t": float(K_t),
        "load_offset": float(load_offset),
        "gravity_from_model": float(by_model),
        "iterations": float(iterations),
        "replays": float(replays),
    }
    for name in whole.quantities:
        residuals[f"replay_rms_{name}"] = float(whole.rms[name])
        residuals[f"replay_band_{name}"] = float(whole.bands[name])

    warnings = [
        f"identify_simulation_error: {k} is on its bound 0: the replay would take "
        "it below zero, so this log does not identify it (its interval is the "
        "curvature's there, clipped at zero)."
        for k in pinned
    ]
    if not identifiability.identifiable:
        warnings.append(
            f"identify_simulation_error: the replay does not tell {joint}'s "
            f"damping and friction apart (rank {identifiability.rank} of 2, "
            f"condition number {identifiability.condition_number:.3g})."
        )
    if not converged:
        warnings.append(
            f"identify_simulation_error: stopped at max_iterations={max_iterations} "
            "before converging."
        )
    return SysidResult(
        fitted=fitted,
        covariance=covariance,
        residuals=residuals,
        telemetry_hash=capture.source_hash,
        recipe_name=RECIPE_NAME,
        recipe_version=RECIPE_VERSION,
        warnings=tuple(warnings),
        bounds={k: (0.0, float("inf")) for k in keys},
        identifiability=identifiability,
    )


__all__ = [
    "BAND_FRAC",
    "DWELL_S",
    "identify_simulation_error",
    "replay_commanded_capture",
    "replay_parity",
]
