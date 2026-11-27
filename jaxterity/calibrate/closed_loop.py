# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

r"""Closed-loop active sysid for non-backdrivable geared servos.

WHY THIS EXISTS.  The :class:`~jaxterity.calibrate.Excitation` "coast probe"
identifies a joint from its *free* dynamics: kick it and watch it coast.
That regime does not exist on a geared Feetech STS3215. A real torque-off coast
decelerates to rest in ~170 ms (hardware finding) — nothing like the
frictionless MJX observer — and gravity-loaded joints cannot torque-off safely at
all. So the free-coast observer is the *wrong identifiability source* for these
non-backdrivable servos.

THE FIX — excite THROUGH the servo's own inner loop, identify by EQUATION ERROR.
The unit is driven by a band-limited position **multisine** in the servo's native
position mode (torque held on the whole time); the on-device capture records the
response (position, the inner loop's PWM-duty ``load``, bus voltage). This module
runs the **inverse-dynamics equation-error** fit on a workstation:

    M(q) q'' + C(q,q') q' + g(q)  +  b q'  +  tau_c sign(q')   =   K_t * load + c0
    \_________ tau_rb (MJX) _________/   \___ joint friction __/    \_ servo torque _/

i.e. the rigid-body joint torque (one MJX ``mj_inverse`` per sample, over the full
measured arm pose) plus identified viscous/Coulomb friction must equal the servo's
delivered torque. The delivered torque is read from the duty-cycle ``load`` proxy
(current sense is not exposed) scaled by ``K_t`` and a constant offset ``c0`` (the
holding-load deadband / gravity baseline). Because the equation is **linear** in
``[K_t, c0, b, tau_c]`` given ``tau_rb``, the fit is a single least-squares solve —
robust to the sensor noise that swamps a forward q''-residual fit (double-
differencing quantized encoder ticks). Derivatives are low-pass filtered below the
multisine band; ``tau_rb`` carries the inertial term, so reflected inertia is not a
separate (collinear) regressor. ``tau_rb`` leaves out the model's own joint damping
and friction loss (``mj_inverse`` would fold them in), so ``b`` and ``tau_c`` are the
joint's whole friction: a robot that is already calibrated is fitted to the same
values as the frictionless one, not to what is left on top of its calibration.

WHAT IS IDENTIFIABLE (declared honestly, per CONTEXT invariant 4).  Viscous damping
``b`` is the dominant identifiable channel (the duty load tracks velocity strongly).
Coulomb friction ``tau_c`` has a near-zero gradient and is reported but typically
small; it is *held* (left at the robot's own value, and named in a warning) when its
fit is not positive. On a gravity-loaded joint the duty proxy shows the holding
torque poorly; ``gravity="model"`` gives the fit the robot's own gravity torque at
each logged pose, and the SO-101 elbow's Coulomb friction then fits positive.
``K_t``/``c0`` are measurement-side calibrations of the duty proxy, not plant
parameters, and are returned in :attr:`SysidResult.residuals`, not bound onto the
robot. The fit quality is reported as the held-out torque-prediction error
reduction versus the incoming model (the URDF/datasheet model, or the robot's
calibration if it has one) — the number the validation check uses.

SUPPORTED ROUTE.  The Pi has the servo bus but not JAX/MJX, so the capture is a
split handoff: ``scripts/lekiwi_commanded_capture.py`` runs on the LeKiwi and writes
a telemetry JSON; :func:`load_commanded_capture` + :func:`identify_closed_loop` run
where the simulator already works. This generalizes the ReplayLink seam
(telemetry-file handoff, not a fit handoff) to commanded excitation + equation error.
``SerialBusLink.run_excitation`` stays a stub: an in-process drive would need the
full stack on-device, which the Pi does not carry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..errors import CalibrationError
from ..robot import Robot
from ..sysid.result import SysidResult
from ._dofs import dof_joint_names

if TYPE_CHECKING:
    from ..checkup.report import CheckupReport
    from ..sysid.recipes import IdentifiabilityReport
    from .prior import GaussianPrior

#: Servo-id -> joint name for the SO-101 / LeKiwi arm (wheels 7..9 excluded).
LEKIWI_ARM_JOINT_BY_ID = {
    1: "shoulder_pan",
    2: "shoulder_lift",
    3: "elbow_flex",
    4: "wrist_flex",
    5: "wrist_roll",
    6: "gripper",
}

#: Default Coulomb-friction smoothing velocity (rad/s) for ``tanh(q'/eps)``.
_DEFAULT_EPS = 0.05
#: Default derivative low-pass cutoff (Hz) — above the multisine band, below noise.
_DEFAULT_FC = 6.0
#: Fraction of the capture used to fit; the remainder is the held-out test split.
_DEFAULT_TRAIN_FRAC = 0.7
#: The provenance record :func:`identify_closed_loop` writes onto a robot it calibrates.
RECIPE_NAME = "active.closed_loop"
RECIPE_VERSION = "1.0"
#: Where a fit and a replay take the joint's gravity torque from. ``"proxy"``:
#: the duty proxy's scale and offset carry it, as they carry the rest of the
#: servo's torque. ``"model"``: the robot's own gravity torque at each logged
#: pose (MuJoCo's bias force at rest) is part of the servo's torque, and the
#: proxy carries what is left.
GRAVITY_MODES = ("proxy", "model")


def _check_gravity(gravity: Any, caller: str) -> bool:
    """Whether ``gravity`` asks for the model's gravity torque; refuses a bad mode."""
    if not isinstance(gravity, str) or gravity not in GRAVITY_MODES:
        raise CalibrationError(
            f"{caller}: gravity must be one of {GRAVITY_MODES}, got {gravity!r}. "
            '"proxy" leaves the holding torque to the duty proxy; "model" takes '
            "it from the robot's model at each logged pose."
        )
    return gravity == "model"


def _gravity_torque(model: Any, capture: CommandedCapture) -> np.ndarray:
    """The model's gravity torque on the excited joint at each logged pose, N·m.

    MuJoCo's bias force on the joint at rest (``qfrc_bias`` with zero velocity),
    the other joints at the capture's pose: the torque that holds the logged
    position, in the sign of the joint torque inverse dynamics returns.
    """
    import mujoco

    data = mujoco.MjData(model)
    for name, value in zip(capture.dof_names, capture.pose_rad):
        data.qpos[int(model.joint(name).qposadr[0])] = float(value)
    qadr = int(model.joint(capture.joint).qposadr[0])
    dof = int(model.joint(capture.joint).dofadr[0])
    out = np.empty(capture.n_samples)
    for i, q in enumerate(np.asarray(capture.q, dtype=float)):
        data.qpos[qadr] = q
        data.qvel[:] = 0.0
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        out[i] = data.qfrc_bias[dof]
    return out


@dataclasses.dataclass(frozen=True)
class CommandedCapture:
    """Parsed commanded-excitation telemetry from one LeKiwi/SO-101 arm joint.

    Built by :func:`load_commanded_capture` from the on-device capture JSON. Holds
    the excited joint's response in SI units plus the full arm pose held during the
    capture (the other joints are static, but every joint's gravity torque and the
    excited joint's effective inertia depend on it).

    Fields
    ------
    joint : str
        The excited joint's name (a DOF of the robot).
    servo_id : int
        Its Feetech bus id.
    t : np.ndarray
        Sample times, s, shape ``(n,)``.
    q : np.ndarray
        Excited-joint position, rad, shape ``(n,)`` (calibration-signed).
    load_proxy : np.ndarray
        Servo torque proxy = ``(load/1000) * bus_voltage`` (duty-fraction times
        volts), shape ``(n,)``; scaled to N·m by the fitted ``K_t``.
    pose_rad : np.ndarray
        Full arm pose in DOF order, rad, shape ``(n_dof,)`` — the held
        configuration of the non-excited joints (excited joint's value is
        overwritten per-sample by :func:`identify_closed_loop`).
    dof_names : tuple[str, ...]
        Robot DOF order for ``pose_rad``.
    source_hash : str
        BLAKE2b hash of the raw capture bytes (telemetry provenance).
    meta : dict
        The capture's excitation metadata (kind, amplitude, multisine freqs, …).
    qd_measured : np.ndarray | None
        The excited joint's velocity from the servo's own speed register, rad/s,
        shape ``(n,)`` (calibration-signed; quantised in the register's steps),
        or ``None`` when the capture has no ``speed_raw`` channel. Not used by
        the fit, which differentiates the low-passed position; kept so a log
        can be compared with a model on velocity as well.
    """

    joint: str
    servo_id: int
    t: np.ndarray
    q: np.ndarray
    load_proxy: np.ndarray
    pose_rad: np.ndarray
    dof_names: tuple[str, ...]
    source_hash: str
    meta: dict
    qd_measured: np.ndarray | None = None

    @property
    def n_samples(self) -> int:
        """Number of telemetry samples."""
        return int(self.t.shape[0])


def _ticks_to_rad(ticks: np.ndarray, cal: dict) -> np.ndarray:
    """Convert raw encoder ticks to radians via a per-joint calibration row."""
    return (
        cal["sign"]
        * (np.asarray(ticks, float) - cal["offset_ticks"])
        / cal["ticks_per_rad"]
    )


def load_commanded_capture(
    source: str | dict,
    robot: Robot,
    *,
    calibration: str | dict | None = None,
) -> CommandedCapture:
    """Load an on-device commanded-excitation capture into SI units.

    Reads the JSON written by ``scripts/lekiwi_commanded_capture.py`` (schema
    ``"lekiwi-commanded-capture-v1"``), converts encoder ticks to radians, builds
    the full arm pose held during the capture, and forms the duty-cycle torque
    proxy. The result feeds :func:`identify_closed_loop`.

    Args
    ----
    source : str or dict
        Path to the capture JSON, or the already-parsed dict.
    robot : Robot
        The robot whose DOF order defines ``pose_rad`` (e.g.
        ``zoo.calibrated("so100")`` for the LeKiwi arm).
    calibration : str or dict or None
        The full per-joint calibration (path or parsed) used to convert the
        *other* joints' held pose ticks. Defaults to the single-joint calibration
        embedded in the capture (sufficient when no pose is recorded).

    Returns
    -------
    CommandedCapture
        Parsed telemetry in SI units with the full pose.

    Raises
    ------
    CalibrationError
        If the schema is unrecognized, the capture aborted, or the excited joint
        is not a DOF of ``robot``.
    """
    raw_bytes: bytes
    if isinstance(source, dict):
        cap = source
        raw_bytes = json.dumps(cap, sort_keys=True).encode()
    else:
        with open(source, "rb") as f:
            raw_bytes = f.read()
        cap = json.loads(raw_bytes)

    if cap.get("schema") != "lekiwi-commanded-capture-v1":
        raise CalibrationError(
            f"load_commanded_capture: unrecognized schema {cap.get('schema')!r}; "
            "expected 'lekiwi-commanded-capture-v1' (see "
            "scripts/lekiwi_commanded_capture.py)."
        )
    if cap.get("aborted"):
        raise CalibrationError(
            f"load_commanded_capture: capture of {cap.get('joint')!r} aborted "
            "(a safety guard tripped); re-run with a smaller amplitude or a "
            "center further from the joint limit."
        )

    joint = cap["joint"]
    dof_names = dof_joint_names(robot)
    if joint not in dof_names:
        raise CalibrationError(
            f"load_commanded_capture: excited joint {joint!r} is not a DOF of the "
            f"robot (DOFs: {dof_names}). Pass the matching robot (the LeKiwi arm "
            "is zoo.calibrated('so100'))."
        )

    cal = cap["calibration"]
    t = np.asarray(cap["t"], float)
    q = _ticks_to_rad(np.asarray(cap["pos_ticks"]), cal)
    load = np.asarray(cap["load_raw"], float)
    volt = np.asarray(cap["volt_dV"], float) / 10.0
    load_proxy = (load / 1000.0) * volt

    # Full arm pose held during the capture (other joints static). Convert each
    # recorded servo position with its own calibration row when available.
    pose = np.zeros(len(dof_names))
    cal_by_id: dict[int, dict] = {}
    if calibration is not None:
        cdoc = (
            calibration
            if isinstance(calibration, dict)
            else json.load(open(calibration))
        )
        cal_by_id = {int(c["servo_id"]): c for c in cdoc["calibrations"]}
    idx = {n: i for i, n in enumerate(dof_names)}
    for sid_str, ticks in cap.get("pose_ticks", {}).items():
        sid = int(sid_str)
        name = LEKIWI_ARM_JOINT_BY_ID.get(sid)
        if name is None or name not in idx:
            continue
        row = cal_by_id.get(sid, cal if sid == cap["servo_id"] else None)
        if row is None:
            continue
        pose[idx[name]] = _ticks_to_rad(ticks, row)

    return CommandedCapture(
        joint=joint,
        servo_id=int(cap["servo_id"]),
        t=t,
        q=q,
        load_proxy=load_proxy,
        pose_rad=pose,
        dof_names=dof_names,
        source_hash=hashlib.blake2b(raw_bytes, digest_size=16).hexdigest(),
        meta=dict(cap.get("excitation", {})),
        qd_measured=(
            None
            if cap.get("speed_raw") is None
            else _ticks_to_rad(
                np.asarray(cap["speed_raw"], float), {**cal, "offset_ticks": 0.0}
            )
        ),
    )


def _lowpass(x: np.ndarray, t: np.ndarray, fc: float) -> np.ndarray:
    """Zero-phase FFT low-pass (deterministic), cutoff ``fc`` Hz."""
    n = len(x)
    dt = float(np.mean(np.diff(t)))
    freqs = np.fft.rfftfreq(n, dt)
    spec = np.fft.rfft(x - x.mean())
    spec[freqs > fc] = 0.0
    return np.fft.irfft(spec, n) + x.mean()


def _filtered_derivatives(
    capture: CommandedCapture, fc: float
) -> tuple[np.ndarray, np.ndarray]:
    """Low-pass the excited joint's position, then differentiate to q'/q''."""
    qf = _lowpass(capture.q, capture.t, fc)
    qd = np.gradient(qf, capture.t)
    qdd = np.gradient(qd, capture.t)
    return qd, qdd


def _rigid_body_torque(
    robot: Robot,
    capture: CommandedCapture,
    qd: np.ndarray,
    qdd: np.ndarray,
    *,
    gravity: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Per-sample rigid-body joint torque on the excited DOF via MJX inverse dynamics.

    One ``mujoco.mj_inverse`` per sample over the full measured pose (only the
    excited joint moves). Returns ``tau_rb`` (M q'' + C q' + g) on the excited DOF
    **without** the model's joint damping and friction loss, which ``mj_inverse``
    would otherwise fold in, so a fit against it identifies the joint's whole
    friction rather than what is left on top of the model's. With ``gravity``
    the model's gravity torque at each logged pose is taken out too
    (:func:`_gravity_torque`): what is left is the torque the duty proxy must
    show when the model carries the holding torque. Also returns the model's
    own damping (N·m·s/rad) and friction loss (N·m) on that DOF: the incoming
    model's friction, for baselines.
    """
    import mujoco

    mj = mujoco.MjModel.from_xml_string(robot.to_mjcf())
    j = int(mj.joint(capture.joint).dofadr[0])
    damping, friction = float(mj.dof_damping[j]), float(mj.dof_frictionloss[j])
    mj.dof_damping[:] = 0.0
    mj.dof_frictionloss[:] = 0.0
    data = mujoco.MjData(mj)
    dofadr = {n: int(mj.joint(n).dofadr[0]) for n in capture.dof_names}
    qpos0 = np.zeros(mj.nq)
    for n, val in zip(capture.dof_names, capture.pose_rad):
        qpos0[dofadr[n]] = val
    tau_rb = np.empty(len(qd))
    for i in range(len(qd)):
        data.qpos[:] = qpos0
        data.qpos[j] = capture.q[i]
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        data.qvel[j] = qd[i]
        data.qacc[j] = qdd[i]
        mujoco.mj_inverse(mj, data)
        tau_rb[i] = data.qfrc_inverse[j]
    if gravity:
        tau_rb = tau_rb - _gravity_torque(mj, capture)
    return tau_rb, damping, friction


#: The regression's parameters in its design's column order, as
#: ``SysidResult.identifiability`` names them (``"<joint>.<name>"``).
DESIGN_PARAMETERS = ("K_t", "load_offset", "damping", "friction")


def _design_identifiability(
    design: np.ndarray, joint: str, *, with_prior: bool = False
) -> "tuple[IdentifiabilityReport, tuple[str, ...]]":
    """The closed-loop regression's identifiability on its fit window, and its warning.

    ``design`` is the regression's design on the samples the fit saw (columns
    :data:`DESIGN_PARAMETERS`). Returns the report and, when it does not
    identify all four parameters, one warning naming what the data cannot see.
    """
    from ..sysid.recipes import identifiability_from_jacobian

    names = tuple(f"{joint}.{p}" for p in DESIGN_PARAMETERS)
    report = identifiability_from_jacobian(design, names)
    if report.identifiable:
        return report, ()
    if report.null_space:

        def combination(direction: tuple[tuple[str, float], ...]) -> str:
            head, *rest = direction
            return head[0] + "".join(
                f" {'-' if c < 0 else '+'} {abs(c):.3g}·{name}" for name, c in rest
            )

        why = "; ".join(
            f"the data never moves {d[0][0]}"
            if len(d) == 1
            else f"the data sees {' and '.join(n for n, _ in d)} only together, "
            f"never along {combination(d)}"
            for d in report.null_space
        )
    else:
        why = (
            f"condition number {report.condition_number:.3g} over "
            f"{report.cond_max:.3g}; weakest: {', '.join(report.weak_params)}"
        )
    return report, (
        f"identify_closed_loop: {joint}'s regression is not identifiable on the "
        f"fit window (rank {report.rank} of {len(names)}): {why}. "
        + (
            "The prior carries what the data cannot."
            if with_prior
            else "Fix: capture an excitation that moves the joint through zero "
            "speed and back, or hold the unseen parameters fixed."
        ),
    )


def identify_closed_loop(
    robot: Robot,
    capture: CommandedCapture,
    *,
    fc: float = _DEFAULT_FC,
    eps: float = _DEFAULT_EPS,
    train_frac: float = _DEFAULT_TRAIN_FRAC,
    prior: "GaussianPrior | None" = None,
    gravity: str = "proxy",
) -> SysidResult:
    """Identify a joint's viscous/Coulomb friction from a commanded-excitation capture.

    Runs the inverse-dynamics equation-error fit (module docstring): low-pass the
    excited joint's position to get ``q'``/``q''``, compute the rigid-body torque
    ``tau_rb`` per sample with MJX inverse dynamics over the full pose (without the
    robot's own joint damping and friction loss), and solve the **linear** least
    squares

        ``tau_rb = K_t * load_proxy + c0 - b * q' - tau_c * tanh(q'/eps)``

    for ``[K_t, c0, b, tau_c]`` on the first ``train_frac`` of the capture. Viscous
    damping ``b`` and Coulomb ``tau_c`` are the joint's whole friction, not an
    increment over the robot's, and are bound onto the robot (clamped to >= 0; a
    non-positive raw fit is *held*, left at the robot's own value, counted in
    :attr:`SysidResult.residuals` and named in a warning). ``K_t``/``c0`` are
    measurement calibrations and are reported, not bound. Fit quality is the
    held-out torque-prediction error reduction versus the incoming model — the
    validation metric.

    A gravity-loaded joint's holding torque is large and quasi-static, and a
    geared servo's duty proxy shows it poorly, so ``c0`` fitted at one pose
    misstates it at another. ``gravity="model"`` takes it from the robot
    instead: the regression's left side is ``tau_rb - g(q)``, ``g`` the model's
    gravity torque at each logged pose (MuJoCo's bias force at rest), so the
    proxy's ``K_t``/``c0`` and the friction fit what is left. ``K_t``/``c0``
    then mean that: a replay with them must add the same gravity torque
    (:func:`~jaxterity.calibrate.replay_commanded_capture` with
    ``gravity="model"``). On a joint gravity does not load, both modes agree.

    Args
    ----
    robot : Robot
        The robot to identify: frictionless (``zoo.load``) or already calibrated.
        Its rigid-body model sets the torque the fit subtracts; its current
        friction/damping does not enter the fit, only the baseline the held-out
        reduction is measured against.
    capture : CommandedCapture
        Parsed commanded-excitation telemetry (:func:`load_commanded_capture`).
    fc : float
        Derivative low-pass cutoff, Hz (above the multisine band).
    eps : float
        Coulomb smoothing velocity, rad/s.
    train_frac : float
        Fraction of samples used to fit; the rest is the held-out test split.
    prior : GaussianPrior | None
        A Gaussian prior on the joint's damping and friction
        (:class:`~jaxterity.calibrate.GaussianPrior`, or any object with
        ``keys`` and ``marginal()``), such as one pooled from earlier fits of
        the same model, holding ``"<joint>.damping"`` and
        ``"<joint>.friction"``: the fit becomes the Gaussian posterior (MAP) of
        those two given the capture, flat on the measurement calibration, with
        the noise variance estimated from the unregularised fit's residual. An
        informative prior pulls a weakly identified unit toward its mean and
        narrows its interval; a vague prior leaves the fit as it was. ``None``
        (default): the data alone.
    gravity : str
        ``"proxy"`` (default): the duty proxy's scale and offset carry the
        joint's gravity torque. ``"model"``: the robot's gravity torque at each
        logged pose is given, and the proxy carries what is left (above).

    Returns
    -------
    SysidResult
        ``fitted`` = identified ``{joint}.damping`` / ``{joint}.friction``, the
        joint's total values (only the channels that came out positive);
        ``covariance`` from the LS standard errors
        (readable via :meth:`SysidResult.interval`); ``bounds`` ``(0, inf)``
        for each, so ``interval(bounded=True)`` never reaches below zero;
        ``residuals`` carrying the held-out RMS baseline/fitted, the reduction
        fraction, ``K_t``, ``c0``, how many channels were held
        (``n_held_channels``) and ``gravity_from_model`` (1.0 when the model
        gave the gravity torque, 0.0 when the proxy carried it); a warning per
        held channel, with its raw fit and why it was held (its standard error
        where the data sees the channel; that the data cannot tell it apart
        where the regression is not identifiable);
        ``identifiability``, the
        :class:`~jaxterity.sysid.IdentifiabilityReport` of the regression's
        design on the training window, its parameters named
        ``{joint}.K_t``, ``{joint}.load_offset``, ``{joint}.damping`` and
        ``{joint}.friction`` (what the capture alone can tell apart, with or
        without ``prior``). When that design does not identify all four, a
        warning in ``warnings`` says so and names the directions the data cannot
        see; the fit still returns, so read the report before trusting it.

    Raises
    ------
    CalibrationError
        If the capture is too short to split, the regression gives non-finite
        coefficients, ``prior`` holds no damping and friction for the joint, or
        ``gravity`` is not ``"proxy"`` or ``"model"``.

    Examples
    --------
    >>> from jaxterity import zoo
    >>> from jaxterity.calibrate import identify_closed_loop, load_commanded_capture
    >>> robot = zoo.load("so100")
    >>> cap = load_commanded_capture(
    ...     "commanded_shoulder_pan.json", robot, calibration="calibration_final.json"
    ... )  # doctest: +SKIP
    >>> fit = identify_closed_loop(robot, cap)  # doctest: +SKIP
    >>> fit.identifiability.identifiable, fit.identifiability.rank  # doctest: +SKIP
    (True, 4)
    >>> elbow = load_commanded_capture(
    ...     "commanded_elbow_flex.json", robot, calibration="calibration_final.json"
    ... )  # doctest: +SKIP
    >>> identify_closed_loop(robot, elbow, gravity="model").residuals[
    ...     "gravity_from_model"
    ... ]  # doctest: +SKIP
    1.0
    """
    by_model = _check_gravity(gravity, "identify_closed_loop")
    n = capture.n_samples
    if n < 20:
        raise CalibrationError(
            f"identify_closed_loop: capture has only {n} samples; need >= 20 to "
            "fit and hold out a test split."
        )
    qd, qdd = _filtered_derivatives(capture, fc)
    tau_rb, b0, tau_c0 = _rigid_body_torque(robot, capture, qd, qdd, gravity=by_model)
    load_proxy = capture.load_proxy

    ntr = max(10, int(train_frac * n))
    tr = slice(0, ntr)
    te = slice(ntr, n)
    if n - ntr < 5:
        raise CalibrationError(
            "identify_closed_loop: not enough held-out samples; lower train_frac "
            "or capture a longer excitation."
        )

    # Design matrix: tau_rb = [load, 1, -qd, -tanh] @ [K_t, c0, b, tau_c].
    design = np.column_stack([load_proxy, np.ones(n), -qd, -np.tanh(qd / eps)])
    coef, *_ = np.linalg.lstsq(design[tr], tau_rb[tr], rcond=None)
    if not np.all(np.isfinite(coef)):
        raise CalibrationError(
            "identify_closed_loop: the regression did not converge (non-finite "
            "coefficients); the capture may have too little motion."
        )
    K_t, c0, b, tau_c = (float(coef[0]), float(coef[1]), float(coef[2]), float(coef[3]))
    identifiability, ident_warnings = _design_identifiability(
        design[tr], capture.joint, with_prior=prior is not None
    )

    # LS covariance: sigma^2 (X'X)^-1 on the training residual.
    resid_tr = tau_rb[tr] - design[tr] @ coef
    dof = max(1, ntr - design.shape[1])
    sigma2 = float(resid_tr @ resid_tr) / dof
    xtx_inv = np.linalg.pinv(design[tr].T @ design[tr])
    var = sigma2 * np.diag(xtx_inv)  # [K_t, c0, b, tau_c]
    if prior is not None:
        # Gaussian prior on (b, tau_c), flat on the measurement calibration:
        # the posterior precision adds the prior's on the friction block.
        keys = (f"{capture.joint}.damping", f"{capture.joint}.friction")
        missing = [k for k in keys if k not in prior.keys]
        if missing:
            raise CalibrationError(
                f"identify_closed_loop: the prior holds no {missing}; it holds "
                f"{list(prior.keys)}. Give a prior on {capture.joint!r}'s damping "
                "and friction to fit it with one."
            )
        mu, cov_prior = prior.marginal(keys)
        prior_precision = np.zeros((4, 4))
        prior_precision[2:, 2:] = np.linalg.pinv(cov_prior)
        precision = design[tr].T @ design[tr] / sigma2 + prior_precision
        rhs = design[tr].T @ tau_rb[tr] / sigma2
        rhs[2:] += prior_precision[2:, 2:] @ mu
        posterior = np.linalg.pinv(precision)
        coef = posterior @ rhs
        K_t, c0, b, tau_c = (float(c) for c in coef)
        resid_tr = tau_rb[tr] - design[tr] @ coef
        var = np.diag(posterior)

    # Held-out fit-quality vs the incoming model (baseline: load+offset only on top
    # of the robot's current friction — no per-unit viscous/Coulomb identified;
    # for a frictionless robot, the frictionless model).
    tau_in = tau_rb + b0 * qd + tau_c0 * np.tanh(qd / eps)
    base = np.column_stack([load_proxy, np.ones(n)])
    base_coef, *_ = np.linalg.lstsq(base[tr], tau_in[tr], rcond=None)
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    rms_base = rms((tau_in - base @ base_coef)[te])
    rms_fit = rms((tau_rb - design @ coef)[te])
    reduction = 1.0 - rms_fit / rms_base if rms_base > 0 else 0.0

    # Bind only physically-valid (positive) friction channels; hold the rest,
    # and say so: a held channel keeps the robot's own value, not the fit's.
    fitted: dict[str, Any] = {}
    covariance: dict[str, float] = {}
    held: list[str] = []
    held_warnings: list[str] = []
    # A channel the design cannot see (in its null space, or among its weakest when
    # it is not identifiable) has a value picked by the least squares and a standard
    # error that means nothing: it is said as unseen, not judged against zero.
    unseen = {n for d in identifiability.null_space for n, _ in d}
    if not identifiability.identifiable:
        unseen |= set(identifiability.weak_params)
    for name, value, v, key, own, unit in (
        ("damping", b, var[2], f"{capture.joint}.damping", b0, "N·m·s/rad"),
        ("friction", tau_c, var[3], f"{capture.joint}.friction", tau_c0, "N·m"),
    ):
        if value > 0.0:
            fitted[key] = np.asarray(value)
            covariance[key] = float(v)
        else:
            held.append(name)
            se = float(np.sqrt(max(float(v), 0.0)))
            held_warnings.append(
                f"identify_closed_loop: {key} fits {value:.3g} {unit}"
                + ("" if key in unseen else f" (standard error {se:.3g})")
                + f", not positive, so it is held at the robot's own {own:.3g} {unit}: "
                + (
                    "the capture cannot tell it apart (the regression is not "
                    "identifiable on the fit window)."
                    if key in unseen
                    else "the capture cannot tell it from zero."
                    if abs(value) < 2.0 * se
                    else "the capture asks for a value below its physical bound."
                )
                + (
                    ""
                    if by_model or key in unseen
                    else ' If gravity loads this joint, try gravity="model".'
                )
            )

    residuals = {
        "held_out_rms_baseline": rms_base,
        "held_out_rms_fitted": rms_fit,
        "held_out_reduction": reduction,
        "train_rms": rms(resid_tr),
        "K_t": K_t,
        "load_offset": c0,
        "viscous_damping": b,
        "coulomb_friction": tau_c,
        "n_held_channels": float(len(held)),
        "gravity_from_model": float(by_model),
    }
    return SysidResult(
        fitted=fitted,
        covariance=covariance or None,
        residuals=residuals,
        telemetry_hash=capture.source_hash,
        recipe_name=RECIPE_NAME,
        recipe_version=RECIPE_VERSION,
        warnings=(*ident_warnings, *held_warnings),
        # A damper and a Coulomb friction dissipate: neither is below zero.
        bounds={key: (0.0, float("inf")) for key in fitted},
        identifiability=identifiability,
    )


def plant_parameters(fit: "SysidResult | CheckupReport") -> dict[str, float]:
    """The plant parameters a fit carries, whatever holds them.

    A :class:`~jaxterity.sysid.SysidResult` keeps them in its ``fitted`` dict; a
    :class:`~jaxterity.checkup.CheckupReport` returns them from its ``fitted()``
    method. Both are ``"<joint>.damping"`` / ``"<joint>.friction"`` keys in the
    :meth:`Robot.with_parameters` convention, here as plain floats.

    Args
    ----
    fit : SysidResult | CheckupReport
        A fit from :func:`identify_closed_loop`, or a stored checkup report.

    Returns
    -------
    dict[str, float]
        The fitted channels.

    Raises
    ------
    CalibrationError
        If ``fit`` carries neither form.
    """
    fitted = getattr(fit, "fitted", None)
    if callable(fitted):
        fitted = fitted()
    if not isinstance(fitted, Mapping):
        raise CalibrationError(
            f"plant_parameters: {type(fit).__name__} carries no fitted parameters; "
            "pass a SysidResult from identify_closed_loop or a CheckupReport."
        )
    return {str(k): float(v) for k, v in fitted.items()}


def cross_trajectory_validation(
    robot: Robot,
    fit: "SysidResult | CheckupReport",
    validation: CommandedCapture,
    *,
    fc: float = _DEFAULT_FC,
    eps: float = _DEFAULT_EPS,
    gravity: str = "proxy",
) -> dict[str, float]:
    """Test whether an identified fit generalizes to a *different* real trajectory.

    The held-out reduction inside :func:`identify_closed_loop` is a tail split of
    the *same* excitation. This is the stronger check the validation asks for: take
    the **plant** parameters identified on one capture (viscous/Coulomb friction —
    the leaves bound onto the robot) and ask whether they predict the joint torque
    of a *separately captured* trajectory better than the frictionless model.

    The measurement-side calibration (``K_t``, ``c0`` — the duty-proxy→torque scale
    and offset) is **not** transferred: it is a per-capture sensor calibration (it
    shifts with the operating point on a nonlinear geared servo, especially under
    gravity), so it is refit on the validation capture for *both* the baseline and
    the friction-augmented model. Only the friction (the plant truth) is carried
    over. This isolates "did we identify the plant?" from "is the duty proxy linear?".

    Args
    ----
    robot : Robot
        The robot whose rigid-body model gives the torque. Its own friction is
        not counted: the baseline is the frictionless model. A channel the fit
        held is scored at the robot's own value, as ``fit.apply_to(robot)``
        leaves it.
    fit : SysidResult | CheckupReport
        A fit from :func:`identify_closed_loop`, or a stored checkup report (its
        ``fitted()``): its ``{joint}.damping`` / ``{joint}.friction`` are the
        transferred plant parameters. A report and the fit it stores score alike.
    validation : CommandedCapture
        A separately captured trajectory of the *same* joint.
    fc, eps : float
        Derivative low-pass cutoff (Hz) and Coulomb smoothing velocity (rad/s);
        match the fit's settings.
    gravity : str
        ``"proxy"`` (default) or ``"model"``: where the score takes the joint's
        gravity torque from, as :func:`identify_closed_loop` takes it. Score a
        fit in the mode it was made in.

    Returns
    -------
    dict[str, float]
        ``rms_baseline`` / ``rms_fitted`` (N·m, on the validation capture) and the
        ``reduction`` fraction (> 0 ⇒ the plant fit generalizes to new motion).

    Raises
    ------
    CalibrationError
        If ``fit`` carries no fitted parameters or ``gravity`` is unknown.
    """
    by_model = _check_gravity(gravity, "cross_trajectory_validation")
    joint = validation.joint
    qd, qdd = _filtered_derivatives(validation, fc)
    tau_rb, b0, tau_c0 = _rigid_body_torque(
        robot, validation, qd, qdd, gravity=by_model
    )
    # A channel the fit held keeps the robot's own value, as apply_to leaves it.
    plant = plant_parameters(fit)
    b = plant.get(f"{joint}.damping", b0)
    tau_c = plant.get(f"{joint}.friction", tau_c0)
    friction = b * qd + tau_c * np.tanh(qd / eps)  # transferred plant torque

    design = np.column_stack([validation.load_proxy, np.ones(len(qd))])
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    # Frictionless baseline: best K_t, c0 on the validation capture.
    base = design @ np.linalg.lstsq(design, tau_rb, rcond=None)[0]
    # Friction-augmented: refit K_t, c0 with the transferred friction folded in.
    fitp = design @ np.linalg.lstsq(design, tau_rb + friction, rcond=None)[0] - friction
    rms_base, rms_fit = rms(tau_rb - base), rms(tau_rb - fitp)
    return {
        "rms_baseline": rms_base,
        "rms_fitted": rms_fit,
        "reduction": 1.0 - rms_fit / rms_base if rms_base > 0 else 0.0,
    }


def simulate_commanded_capture(
    robot: Robot,
    joint: str,
    *,
    amp_rad: float,
    center_rad: float | None = None,
    pose_rad: Mapping[str, float] | None = None,
    duration_s: float = 16.0,
    rate_hz: float = 80.0,
    kind: str | None = None,
    K_t: float = 1.0,
    load_offset: float = 0.0,
    noise_nm: float = 0.0,
    seed: int = 0,
    fc: float = _DEFAULT_FC,
    eps: float = _DEFAULT_EPS,
    gravity: str = "proxy",
) -> CommandedCapture:
    """A commanded-excitation capture of a simulated unit, as the fit would read it.

    The unit is ``robot``: its rigid-body model and its own damping and Coulomb
    friction on ``joint`` are the plant truth. The joint follows the checkup's
    multisine about ``center_rad`` exactly (a servo with perfect tracking), the
    other joints hold ``pose_rad``, and the logged torque proxy is the torque the
    servo delivers — rigid-body torque (MuJoCo inverse dynamics, from the same
    low-passed derivatives :func:`identify_closed_loop` takes) plus the joint's
    friction plus a torque disturbance the rigid-body model does not carry
    (Gaussian, standard deviation ``noise_nm``) — through the measurement
    calibration ``load_proxy = (tau - load_offset) / K_t``. So the fit's equation
    error is the disturbance, in N·m, with the regressors exact: the fit is
    unbiased, and a fit of a noiseless capture recovers the robot's friction.
    (Noise in the proxy itself would sit in a regressor and bias the fit toward
    zero friction; that is a different study.)

    For studies: the spread of fits at a noise level, or a simulated fleet
    (several units with their parameters drawn around nominal, a capture each).
    Nothing here is a measurement.

    Args
    ----
    robot : Robot
        The simulated unit (e.g. ``zoo.load("so100").with_parameters(...)``).
    joint : str
        The excited joint (a DOF of ``robot``).
    amp_rad : float
        Multisine amplitude, rad.
    center_rad : float | None
        Excitation center, rad. Default: ``pose_rad[joint]``, else 0.
    pose_rad : Mapping[str, float] | None
        The held pose by joint name, rad; joints not named are at 0.
    duration_s, rate_hz : float
        Capture duration (s) and sample rate (Hz).
    kind : str | None
        Waveform version; default the checkup's current one.
    K_t, load_offset : float
        The duty-proxy calibration: N·m per proxy unit, and N·m offset.
    noise_nm : float
        Standard deviation of the torque disturbance (the fit's equation
        error), N·m.
    seed : int
        Noise seed (the capture is reproducible).
    fc, eps : float
        Derivative low-pass cutoff (Hz) and Coulomb smoothing velocity (rad/s);
        match the fit's.
    gravity : str
        ``"proxy"`` (default): the proxy shows all the torque the servo
        delivers. ``"model"``: a servo whose proxy does not show its holding
        torque: the proxy carries the delivered torque less the robot's gravity
        torque at each pose, as :func:`identify_closed_loop` with
        ``gravity="model"`` reads it.

    Returns
    -------
    CommandedCapture
        The capture; ``meta["simulated"]`` is True, and ``source_hash`` digests
        the unit's handle and every argument (``meta["gravity"]`` is there
        only when ``"model"``, so a default capture's hash is unchanged).

    Raises
    ------
    CalibrationError
        If ``joint`` is not a DOF of ``robot``, the capture is too short, or
        ``gravity`` is unknown.

    Units
    -----
    rad, s, Hz, N·m.
    """
    from ..checkup.probe import commanded_velocity
    from ..checkup.stability import MULTISINE_KIND

    by_model = _check_gravity(gravity, "simulate_commanded_capture")
    dof_names = dof_joint_names(robot)
    if joint not in dof_names:
        raise CalibrationError(
            f"simulate_commanded_capture: {joint!r} is not a DOF of the robot "
            f"(DOFs: {dof_names})."
        )
    held = dict(pose_rad or {})
    centre = float(held.get(joint, 0.0) if center_rad is None else center_rad)
    waveform = kind or MULTISINE_KIND
    q_rel, _ = commanded_velocity(
        amp_rad, duration_s=duration_s, rate_hz=rate_hz, kind=waveform
    )
    t = np.arange(q_rel.size) / float(rate_hz)
    pose = np.asarray([float(held.get(n, 0.0)) for n in dof_names])
    pose[dof_names.index(joint)] = centre
    inputs = {
        "unit": robot.attestation_handle,
        "joint": joint,
        "amp_rad": amp_rad,
        "center_rad": centre,
        "pose_rad": pose.tolist(),
        "duration_s": duration_s,
        "rate_hz": rate_hz,
        "kind": waveform,
        "K_t": K_t,
        "load_offset": load_offset,
        "noise_nm": noise_nm,
        "seed": seed,
    }
    if by_model:
        inputs["gravity"] = "model"
    capture = CommandedCapture(
        joint=joint,
        servo_id={v: k for k, v in LEKIWI_ARM_JOINT_BY_ID.items()}.get(joint, 0),
        t=t,
        q=centre + q_rel,
        load_proxy=np.zeros_like(t),
        pose_rad=pose,
        dof_names=dof_names,
        source_hash=hashlib.blake2b(
            json.dumps(inputs, sort_keys=True).encode(), digest_size=16
        ).hexdigest(),
        meta={**inputs, "simulated": True},
    )
    qd, qdd = _filtered_derivatives(capture, fc)
    tau_rb, b, tau_c = _rigid_body_torque(robot, capture, qd, qdd, gravity=by_model)
    noise = np.random.default_rng(seed).normal(0.0, noise_nm, t.size)
    delivered = tau_rb + b * qd + tau_c * np.tanh(qd / eps) + noise
    return dataclasses.replace(
        capture, load_proxy=(delivered - load_offset) / float(K_t)
    )


def held_out_window(capture: CommandedCapture, held_out: float) -> CommandedCapture:
    """The tail of a capture a fit did not see: its last ``held_out`` fraction.

    The same split :func:`identify_closed_loop` makes with
    ``train_frac = 1 - held_out``: samples from ``int((1 - held_out) * n)`` on.
    Every per-sample channel is sliced (``t``, ``q``, ``load_proxy`` and, when
    present, ``qd_measured``); the pose, provenance hash and metadata are kept.

    Args
    ----
    capture : CommandedCapture
        A parsed capture.
    held_out : float
        Fraction of the capture to keep, in ``(0, 1)``.

    Returns
    -------
    CommandedCapture
        The held-out tail, on the capture's own time base.

    Raises
    ------
    CalibrationError
        If ``held_out`` is not in ``(0, 1)`` or leaves fewer than 5 samples.
    """
    if not 0.0 < held_out < 1.0:
        raise CalibrationError(
            f"held_out_window: held_out must be a fraction in (0, 1), got {held_out}."
        )
    k = int((1.0 - held_out) * capture.n_samples)
    if capture.n_samples - k < 5:
        raise CalibrationError(
            f"held_out_window: held_out={held_out} keeps {capture.n_samples - k} of "
            f"{capture.n_samples} samples; need at least 5."
        )
    return dataclasses.replace(
        capture,
        t=capture.t[k:],
        q=capture.q[k:],
        load_proxy=capture.load_proxy[k:],
        qd_measured=None if capture.qd_measured is None else capture.qd_measured[k:],
    )


@dataclasses.dataclass(frozen=True)
class FitComparison:
    """Several fits scored on the same held-out window of the same captures.

    Built by :func:`compare_fits`. Every number is
    :func:`cross_trajectory_validation` on the window, so each fit's plant
    friction is carried over and the duty-proxy scale is refit on the window
    for every fit alike.

    Fields
    ------
    labels : tuple[str, ...]
        The fits' names, in the order given.
    joints : tuple[str, ...]
        The scored joints, one per capture, in the order given.
    window : dict[str, tuple[float, float]]
        Per joint, the first and last time (s, the capture's time base) of the
        held-out window.
    rms : dict[str, dict[str, float]]
        Per fit, per joint: the torque-prediction RMS error on the window, N·m.
    reduction : dict[str, dict[str, float]]
        Per fit, per joint: the reduction of that error against the
        frictionless model.
    rms_baseline : dict[str, float]
        Per joint: the frictionless model's RMS error on the window, N·m.
    best : dict[str, str]
        Per joint: the label of the fit with the lowest error.
    """

    labels: tuple[str, ...]
    joints: tuple[str, ...]
    window: dict[str, tuple[float, float]]
    rms: dict[str, dict[str, float]]
    reduction: dict[str, dict[str, float]]
    rms_baseline: dict[str, float]
    best: dict[str, str]

    def improvement(self, new: str, old: str) -> dict[str, float]:
        """Per joint, ``1 - rms[new] / rms[old]``: how much lower fit ``new``'s
        error is than fit ``old``'s on the same window (negative: higher)."""
        return {
            j: 1.0 - self.rms[new][j] / self.rms[old][j]
            if self.rms[old][j] > 0
            else 0.0
            for j in self.joints
        }

    def summary(self) -> str:
        """One line per joint: each fit's held-out RMS and the better one."""
        lines = []
        for j in self.joints:
            t0, t1 = self.window[j]
            scores = "  ".join(
                f"{label}={self.rms[label][j]:.4g}" for label in self.labels
            )
            lines.append(
                f"{j:16s} window {t0:.2f}-{t1:.2f} s  {scores} N·m  "
                f"best: {self.best[j]}"
            )
        return "\n".join(lines)


def compare_fits(
    robot: Robot,
    fits: "Mapping[str, SysidResult | CheckupReport] | Sequence[Any]",
    captures: "CommandedCapture | Sequence[CommandedCapture]",
    *,
    held_out: float = 1.0 - _DEFAULT_TRAIN_FRAC,
    fc: float = _DEFAULT_FC,
    eps: float = _DEFAULT_EPS,
    gravity: str = "proxy",
) -> FitComparison:
    """Score two or more fits on the same held-out window, and say which is better.

    The review of a recalibration: take the tail of each new capture (the part
    the new fit did not see, :func:`held_out_window`) and score every fit on it
    with :func:`cross_trajectory_validation` — the old fit (a stored
    :class:`~jaxterity.checkup.CheckupReport`), the new one (a ``SysidResult``),
    or any number of either.

    Args
    ----
    robot : Robot
        The robot whose rigid-body model gives the torque (the unit's model).
        A channel a fit does not carry is scored at the robot's own value.
    fits : Mapping[str, SysidResult | CheckupReport] or a sequence of them
        The fits, by name; a sequence is named ``"fit 1"``, ``"fit 2"``, ….
    captures : CommandedCapture or a sequence of them
        One capture per joint to score on (all of it is loaded; only its
        held-out tail is used).
    held_out : float
        Fraction of each capture's tail to score on. Default 0.3, the split
        :func:`identify_closed_loop` holds out.
    fc, eps : float
        Derivative low-pass cutoff (Hz) and Coulomb smoothing velocity (rad/s);
        match the fits' settings.
    gravity : str
        ``"proxy"`` (default) or ``"model"``: where every fit's score takes the
        joint's gravity torque from (:func:`cross_trajectory_validation`).

    Returns
    -------
    FitComparison
        Each fit's error per joint on the same window, and the best per joint.

    Raises
    ------
    CalibrationError
        If no fits or captures are given, ``held_out`` is not a usable
        fraction, or ``gravity`` is unknown.

    Units
    -----
    Errors in N·m; times in s.
    """
    named = (
        {str(k): v for k, v in fits.items()}
        if isinstance(fits, Mapping)
        else {f"fit {i + 1}": f for i, f in enumerate(fits)}
    )
    caps = [captures] if isinstance(captures, CommandedCapture) else list(captures)
    if not named or not caps:
        raise CalibrationError("compare_fits: give at least one fit and one capture.")
    _check_gravity(gravity, "compare_fits")
    labels = tuple(named)
    rms: dict[str, dict[str, float]] = {label: {} for label in labels}
    reduction: dict[str, dict[str, float]] = {label: {} for label in labels}
    window: dict[str, tuple[float, float]] = {}
    baseline: dict[str, float] = {}
    for cap in caps:
        tail = held_out_window(cap, held_out)
        window[cap.joint] = (float(tail.t[0]), float(tail.t[-1]))
        for label, fit in named.items():
            score = cross_trajectory_validation(
                robot, fit, tail, fc=fc, eps=eps, gravity=gravity
            )
            rms[label][cap.joint] = score["rms_fitted"]
            reduction[label][cap.joint] = score["reduction"]
            baseline[cap.joint] = score["rms_baseline"]
    joints = tuple(cap.joint for cap in caps)
    best = {j: min(labels, key=lambda label: rms[label][j]) for j in joints}
    return FitComparison(
        labels=labels,
        joints=joints,
        window=window,
        rms=rms,
        reduction=reduction,
        rms_baseline=baseline,
        best=best,
    )


__all__ = [
    "CommandedCapture",
    "DESIGN_PARAMETERS",
    "GRAVITY_MODES",
    "FitComparison",
    "compare_fits",
    "held_out_window",
    "simulate_commanded_capture",
    "load_commanded_capture",
    "identify_closed_loop",
    "cross_trajectory_validation",
    "plant_parameters",
    "LEKIWI_ARM_JOINT_BY_ID",
]
