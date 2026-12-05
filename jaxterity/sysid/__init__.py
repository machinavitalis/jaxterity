# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""System-identification recipes — functions ``(telemetry, robot, hints) ->
SysidResult`` producing a calibrated ``Robot``.

This package defines the shared sysid types: :class:`SysidProtocol` (how to
collect identification data), :class:`SysidResult` (the structured fit
outcome), and the :class:`SysidRecipe` protocol. It also provides
:func:`parameter_jacobian`, the forward-mode differentiation primitive that lets
recipes get gradients w.r.t. robot parameters *through* MJX's constraint solver
(joint limits / contacts), where reverse-mode autodiff cannot. Concrete recipes
include ``actuator``, ``inertial``, ``full_body``, and ``contact``.
"""

from typing import TYPE_CHECKING

from .._lazy import attach

if TYPE_CHECKING:
    from ._actuator import actuator
    from ._multirotor import (
        INFORMED_BELOW,
        MULTIROTOR_PARAMETERS,
        MultirotorRecipe,
        fitted_multirotor,
    )
    from ._robot_recipes import contact, full_body, inertial
    from .diff import parameter_jacobian
    from .hybrid import (
        ABSORBED_WARN_FRACTION,
        HUBER_DELTA_RAD,
        ModelCompleteness,
        ResidualModel,
        fit_residual,
        model_completeness,
        residual_gates,
    )
    from .protocol import SysidProtocol
    from .recipes import (
        IdentifiabilityReport as IdentifiabilityReport,
    )
    from .recipes import (
        bldc_identifiability as bldc_identifiability,
    )
    from .recipes import (
        bldc_recipe as bldc_recipe,
    )
    from .recipes import (
        dc_motor_identifiability as dc_motor_identifiability,
    )
    from .recipes import (
        dc_motor_recipe as dc_motor_recipe,
    )
    from .recipes import (
        design_bldc_excitation as design_bldc_excitation,
    )
    from .recipes import (
        design_dc_motor_excitation as design_dc_motor_excitation,
    )
    from .recipes import (
        identifiability_from_jacobian as identifiability_from_jacobian,
    )
    from .result import SysidRecipe, SysidResult
    from .uncertainty import (
        bootstrap_covariance,
        laplace_covariance,
        per_parameter_variance,
    )

#: Designed-excitation + identifiability-checked recipes, lazily loaded.
_RECIPE_NAMES = frozenset(
    {
        "IdentifiabilityReport",
        "identifiability_from_jacobian",
        "design_dc_motor_excitation",
        "dc_motor_identifiability",
        "dc_motor_recipe",
        "design_bldc_excitation",
        "bldc_identifiability",
        "bldc_recipe",
    }
)

__all__ = [
    "ABSORBED_WARN_FRACTION",
    "HUBER_DELTA_RAD",
    "ModelCompleteness",
    "ResidualModel",
    "fit_residual",
    "model_completeness",
    "residual_gates",
    "SysidProtocol",
    "SysidResult",
    "SysidRecipe",
    "parameter_jacobian",
    "laplace_covariance",
    "bootstrap_covariance",
    "per_parameter_variance",
    "actuator",
    "inertial",
    "full_body",
    "contact",
    "MultirotorRecipe",
    "fitted_multirotor",
    "MULTIROTOR_PARAMETERS",
    "INFORMED_BELOW",
    *sorted(_RECIPE_NAMES),
]


# Each name loads its submodule on first use (jaxterity._lazy): importing the package
# imports none of them, and so not the engine (``diff`` simulates). The recipes'
# implementations live in private modules (``_actuator``, ``_robot_recipes``) so that a
# public name such as ``sysid.actuator`` is the function, not a submodule.
__getattr__, __dir__ = attach(
    __name__,
    {
        ".diff": ("parameter_jacobian",),
        ".hybrid": (
            "ABSORBED_WARN_FRACTION",
            "HUBER_DELTA_RAD",
            "ModelCompleteness",
            "ResidualModel",
            "fit_residual",
            "model_completeness",
            "residual_gates",
        ),
        ".protocol": ("SysidProtocol",),
        ".result": ("SysidRecipe", "SysidResult"),
        ".uncertainty": (
            "bootstrap_covariance",
            "laplace_covariance",
            "per_parameter_variance",
        ),
        "._actuator": ("actuator",),
        "._robot_recipes": ("inertial", "full_body", "contact"),
        "._multirotor": (
            "INFORMED_BELOW",
            "MULTIROTOR_PARAMETERS",
            "MultirotorRecipe",
            "fitted_multirotor",
        ),
        ".recipes": tuple(sorted(_RECIPE_NAMES)),
    },
)
