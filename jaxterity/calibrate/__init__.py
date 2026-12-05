# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Active (hardware-in-the-loop) calibration.

Where ``jaxterity.sysid`` provides the *fit* (recipes, forward-mode Jacobians,
`SysidResult`) and ``examples/sysid_so101.py`` drives it offline, this package
closes the loop on a *physical* unit: it excites the robot over its servo bus,
captures the motion, and feeds the same fit — all from one
``jaxterity calibrate --active --port …`` invocation.

The transport is abstracted behind :class:`~jaxterity.calibrate.active.ActiveLink`
so the path is gate-testable: :class:`~jaxterity.calibrate.active.LoopbackLink`
is a seeded simulated arm; :class:`~jaxterity.calibrate.active.SerialBusLink` is
the real serial-bus transport (validated on hardware separately).
"""

from typing import TYPE_CHECKING

from .._lazy import attach

if TYPE_CHECKING:
    from .active import (
        ActiveLink,
        Excitation,
        LoopbackLink,
        ReplayLink,
        SerialBusLink,
        active_identify,
        design_coast_excitation,
        dof_joint_names,
        excitation_identifiability,
        validate_excitation,
    )
    from .battery import BusLoadCapture, fit_battery_sag, load_bus_load_trace
    from .closed_loop import (
        GRAVITY_MODES,
        CommandedCapture,
        FitComparison,
        compare_fits,
        cross_trajectory_validation,
        held_out_window,
        identify_closed_loop,
        load_commanded_capture,
        plant_parameters,
        simulate_commanded_capture,
    )
    from .excitation import (
        HoldExcitation,
        design_hold_excitation,
        simulate_hold_window,
    )
    from .multirotor import (
        EscNoise,
        PredictionError,
        multirotor_prediction_error,
        simulate_identification_flight,
    )
    from .pose_conditioned import (
        POSE_TOLERANCE_TICKS,
        CanonicalPose,
        CrossPoseComparisonError,
        PoseObservation,
        PoseSurface,
        axis_inertia_feature,
        fit_pose_surface,
        gravity_torque_feature,
        joint_angle_feature,
        require_same_pose,
    )
    from .prior import GaussianPrior
    from .px4 import PX4_TOPICS, px4_telemetry, read_ulog
    from .simulation_error import (
        identify_simulation_error,
        replay_commanded_capture,
        replay_parity,
    )
    from .thermal import (
        THERMAL_CAPTURE_SCHEMA,
        calibrate_twin_thermal,
        fit_servo_thermal,
        load_thermal_capture,
    )
    from .windowed import WindowedFitResult, refit_drift_parameters

# Each name loads its submodule on first use (jaxterity._lazy): importing the package
# imports none of them.
__getattr__, __dir__ = attach(
    __name__,
    {
        "._dofs": ("dof_joint_names",),
        ".active": (
            "ActiveLink",
            "Excitation",
            "LoopbackLink",
            "ReplayLink",
            "SerialBusLink",
            "active_identify",
            "design_coast_excitation",
            "excitation_identifiability",
            "validate_excitation",
        ),
        ".battery": (
            "BusLoadCapture",
            "fit_battery_sag",
            "load_bus_load_trace",
        ),
        ".closed_loop": (
            "GRAVITY_MODES",
            "CommandedCapture",
            "FitComparison",
            "compare_fits",
            "cross_trajectory_validation",
            "held_out_window",
            "identify_closed_loop",
            "load_commanded_capture",
            "plant_parameters",
            "simulate_commanded_capture",
        ),
        ".excitation": (
            "HoldExcitation",
            "design_hold_excitation",
            "simulate_hold_window",
        ),
        ".multirotor": (
            "EscNoise",
            "PredictionError",
            "multirotor_prediction_error",
            "simulate_identification_flight",
        ),
        ".px4": ("PX4_TOPICS", "px4_telemetry", "read_ulog"),
        ".pose_conditioned": (
            "POSE_TOLERANCE_TICKS",
            "CanonicalPose",
            "CrossPoseComparisonError",
            "PoseObservation",
            "PoseSurface",
            "axis_inertia_feature",
            "fit_pose_surface",
            "gravity_torque_feature",
            "joint_angle_feature",
            "require_same_pose",
        ),
        ".prior": ("GaussianPrior",),
        ".simulation_error": (
            "identify_simulation_error",
            "replay_commanded_capture",
            "replay_parity",
        ),
        ".thermal": (
            "THERMAL_CAPTURE_SCHEMA",
            "calibrate_twin_thermal",
            "fit_servo_thermal",
            "load_thermal_capture",
        ),
        ".windowed": (
            "WindowedFitResult",
            "refit_drift_parameters",
        ),
    },
)

__all__ = [
    "ActiveLink",
    "LoopbackLink",
    "ReplayLink",
    "SerialBusLink",
    "Excitation",
    "design_coast_excitation",
    "validate_excitation",
    "excitation_identifiability",
    "active_identify",
    "dof_joint_names",
    "CommandedCapture",
    "GRAVITY_MODES",
    "load_commanded_capture",
    "identify_closed_loop",
    "cross_trajectory_validation",
    "plant_parameters",
    "FitComparison",
    "compare_fits",
    "held_out_window",
    "simulate_commanded_capture",
    "GaussianPrior",
    "identify_simulation_error",
    "replay_commanded_capture",
    "replay_parity",
    "BusLoadCapture",
    "load_bus_load_trace",
    "fit_battery_sag",
    "fit_servo_thermal",
    "load_thermal_capture",
    "THERMAL_CAPTURE_SCHEMA",
    "calibrate_twin_thermal",
    "refit_drift_parameters",
    "WindowedFitResult",
    "POSE_TOLERANCE_TICKS",
    "CanonicalPose",
    "CrossPoseComparisonError",
    "PoseObservation",
    "PoseSurface",
    "axis_inertia_feature",
    "fit_pose_surface",
    "gravity_torque_feature",
    "joint_angle_feature",
    "require_same_pose",
    "HoldExcitation",
    "design_hold_excitation",
    "simulate_hold_window",
    "EscNoise",
    "PredictionError",
    "multirotor_prediction_error",
    "simulate_identification_flight",
    "PX4_TOPICS",
    "px4_telemetry",
    "read_ulog",
]
