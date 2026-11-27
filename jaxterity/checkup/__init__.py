# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Per-unit health checkup: one command from captures to a report card.

``jaxterity.checkup`` composes the existing calibration lane — commanded-
excitation captures, the closed-loop friction fit, the battery Thévenin fit —
into a per-unit **report card** (:class:`CheckupReport`): fitted parameters
with confidence intervals, held-out fit quality versus the frictionless URDF
baseline, coarse actuation-health gates, an attestation handle, and a
versioned triage score. Runs persist in a serial-keyed :class:`CheckupStore`
so parameter drift across checkups is a first-class series, and
:func:`render_report_html` turns a run (plus its history) into a
self-contained HTML report. The CLI surface is ``jaxterity checkup``.
"""

from typing import TYPE_CHECKING

from .._lazy import attach

if TYPE_CHECKING:
    from .backlash import (
        BACKLASH_CAPTURE_SCHEMA,
        LostMotion,
        ReversalFit,
        backlash_summary,
        fit_reversal,
        load_backlash_capture,
        reversal_lost_motion,
    )
    from .html import render_report_html
    from .plan import (
        PLAN_SCHEMA,
        PLAN_SCHEMA_V1,
        REFERENCE_TORQUE_NOISE_NM,
        CapturePlan,
        PlanEntry,
        build_capture_plan,
        plan_information,
        predicted_half_width,
        validate_capture_motion,
    )
    from .probe import (
        SegmentScore,
        StabilityOfFit,
        commanded_velocity,
        fit_stability,
        segment_identifiability,
    )
    from .protocol import (
        POSE_TOLERANCE_TICKS,
        PROTOCOL_SCHEMA,
        BatteryProtocol,
        CaptureProtocol,
        JointProtocol,
        capture_protocol,
    )
    from .report import (
        CARRIED_FORWARD_RECIPE,
        SCHEMA,
        BatteryCheckup,
        CheckupReport,
        Gate,
        JointCheckup,
        carried_forward,
        run_checkup,
    )
    from .stability import (
        LEKIWI_BASE,
        BaseProfile,
        StabilityConstraint,
        StabilityReport,
        zmp_margins,
    )
    from .store import CheckupStore, DriftAlert
    from .uncertainty import (
        BIAS_DOMINANT_FRACTION,
        CONFIDENCE_RELATIVE_LIMIT,
        TotalUncertainty,
        length_ladder,
        total_uncertainty,
        uncertainty_gates,
        uncertainty_summary,
    )
    from .wheels import (
        WHEEL_CAPTURE_SCHEMA,
        WheelHealth,
        load_wheel_capture,
        wheel_gates,
        wheel_health,
        wheel_summary,
    )

# Each name loads its submodule on first use (jaxterity._lazy): importing the package
# imports none of them.
__getattr__, __dir__ = attach(
    __name__,
    {
        ".backlash": (
            "BACKLASH_CAPTURE_SCHEMA",
            "LostMotion",
            "ReversalFit",
            "backlash_summary",
            "fit_reversal",
            "load_backlash_capture",
            "reversal_lost_motion",
        ),
        ".html": ("render_report_html",),
        ".plan": (
            "PLAN_SCHEMA",
            "PLAN_SCHEMA_V1",
            "REFERENCE_TORQUE_NOISE_NM",
            "CapturePlan",
            "PlanEntry",
            "build_capture_plan",
            "plan_information",
            "predicted_half_width",
            "validate_capture_motion",
        ),
        ".probe": (
            "SegmentScore",
            "StabilityOfFit",
            "commanded_velocity",
            "fit_stability",
            "segment_identifiability",
        ),
        ".protocol": (
            "POSE_TOLERANCE_TICKS",
            "PROTOCOL_SCHEMA",
            "BatteryProtocol",
            "CaptureProtocol",
            "JointProtocol",
            "capture_protocol",
        ),
        ".report": (
            "CARRIED_FORWARD_RECIPE",
            "SCHEMA",
            "BatteryCheckup",
            "CheckupReport",
            "Gate",
            "JointCheckup",
            "carried_forward",
            "run_checkup",
        ),
        ".stability": (
            "LEKIWI_BASE",
            "BaseProfile",
            "StabilityConstraint",
            "StabilityReport",
            "zmp_margins",
        ),
        ".store": (
            "CheckupStore",
            "DriftAlert",
        ),
        ".uncertainty": (
            "BIAS_DOMINANT_FRACTION",
            "CONFIDENCE_RELATIVE_LIMIT",
            "TotalUncertainty",
            "length_ladder",
            "total_uncertainty",
            "uncertainty_gates",
            "uncertainty_summary",
        ),
        ".wheels": (
            "WHEEL_CAPTURE_SCHEMA",
            "WheelHealth",
            "load_wheel_capture",
            "wheel_gates",
            "wheel_health",
            "wheel_summary",
        ),
    },
)

__all__ = [
    "LEKIWI_BASE",
    "PLAN_SCHEMA",
    "PLAN_SCHEMA_V1",
    "REFERENCE_TORQUE_NOISE_NM",
    "predicted_half_width",
    "POSE_TOLERANCE_TICKS",
    "PROTOCOL_SCHEMA",
    "BatteryProtocol",
    "CaptureProtocol",
    "JointProtocol",
    "SegmentScore",
    "StabilityOfFit",
    "WHEEL_CAPTURE_SCHEMA",
    "BACKLASH_CAPTURE_SCHEMA",
    "LostMotion",
    "ReversalFit",
    "backlash_summary",
    "fit_reversal",
    "load_backlash_capture",
    "reversal_lost_motion",
    "BIAS_DOMINANT_FRACTION",
    "CONFIDENCE_RELATIVE_LIMIT",
    "TotalUncertainty",
    "length_ladder",
    "total_uncertainty",
    "uncertainty_gates",
    "uncertainty_summary",
    "WheelHealth",
    "capture_protocol",
    "load_wheel_capture",
    "wheel_gates",
    "wheel_health",
    "wheel_summary",
    "commanded_velocity",
    "fit_stability",
    "segment_identifiability",
    "SCHEMA",
    "CARRIED_FORWARD_RECIPE",
    "carried_forward",
    "BaseProfile",
    "BatteryCheckup",
    "CapturePlan",
    "CheckupReport",
    "CheckupStore",
    "DriftAlert",
    "Gate",
    "JointCheckup",
    "PlanEntry",
    "StabilityConstraint",
    "StabilityReport",
    "build_capture_plan",
    "plan_information",
    "render_report_html",
    "run_checkup",
    "validate_capture_motion",
    "zmp_margins",
]
