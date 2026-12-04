# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Multirotor flight control: a cascade from position to rotor speeds.

``position → velocity → attitude → body rate → allocation``, each loop a block at
its own discrete rate (:mod:`.blocks`), each law a pure function (:mod:`.laws`),
and :func:`quadrotor_diagram` closing them around an airframe such as
:func:`x500_airframe`.

The controller reads the true state: there is no estimator, no sensor model in
the loop, no mission or mode logic. World z points up and the rotors push along
body ``+z``.
"""

from .blocks import (
    AttitudeController,
    ControlAllocator,
    PositionController,
    RateController,
    RotorForce,
    VelocityController,
)
from .laws import (
    RateLaw,
    VelocityLaw,
    allocate_yaw_last,
    attitude_and_thrust,
    attitude_rate_setpoint,
    matrix_to_quat,
    rate_law,
    velocity_law,
    velocity_setpoint,
)
from .quadrotor import (
    Airframe,
    FlightBlocks,
    LoopRates,
    quadrotor_diagram,
    x500_airframe,
)

__all__ = [
    "PositionController",
    "VelocityController",
    "AttitudeController",
    "RateController",
    "ControlAllocator",
    "RotorForce",
    "velocity_setpoint",
    "velocity_law",
    "VelocityLaw",
    "attitude_and_thrust",
    "matrix_to_quat",
    "attitude_rate_setpoint",
    "rate_law",
    "RateLaw",
    "allocate_yaw_last",
    "Airframe",
    "x500_airframe",
    "LoopRates",
    "FlightBlocks",
    "quadrotor_diagram",
]
