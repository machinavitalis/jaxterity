# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Multirotor flight control: a cascade from position to rotor speeds.

``position → velocity → attitude → body rate → allocation``, each loop a block at
its own discrete rate (:mod:`.blocks`), each law a pure function (:mod:`.laws`),
and :func:`quadrotor_diagram` closing them around an airframe such as
:func:`x500_airframe`, with ideal rotors behind a first-order speed lag.

:func:`quadrotor_system` is the electric aircraft: the same cascade with speed
controllers, motors and propellers on one battery (:mod:`.propulsion`), air
whose density follows altitude, wind with shear, turbulence and gusts
(:class:`Wind`, :mod:`.environment`), sensors and a state estimator
(:class:`SensorSettings`, :mod:`.navigation`) and a flight manager with a ground
(:class:`Mission`, :mod:`.mission`).

World z points up and the rotors push along body ``+z``. Everything is
simulation on nominal values.
"""

from .blocks import (
    AttitudeController,
    ControlAllocator,
    PositionController,
    RateController,
    RotorForce,
    VelocityController,
)
from .environment import (
    AirData,
    Gust,
    Wind,
    WindAtVehicle,
    enu_to_world,
    frd_to_body,
    ned_to_world,
    px4_attitude_to_world,
    seed_turbulence,
    set_wind,
    turbulence_parameters,
)
from .excitation import (
    ExcitationSource,
    ManoeuvrePlan,
    identification_plan,
    validation_plan,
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
from .mission import (
    Arming,
    Cause,
    FlightEvents,
    GroundContact,
    Guidance,
    LinkLossAction,
    Mission,
    Mode,
    Transition,
    TransitionLog,
    flight_state_machine,
)
from .navigation import (
    NavigationBlocks,
    SampledNoise,
    SensorSettings,
    seed_sensors,
)
from .propulsion import (
    Circuit,
    ElectricPropulsion,
    HoverPoint,
    PackSpec,
    PropulsionSpec,
    SpeedController,
    duty_for_speed,
    hover_endurance,
    hover_point,
    open_circuit_voltage,
    propeller_thrust,
    propeller_torque,
    propulsion_derivative,
    set_soc,
    solve_circuit,
)
from .quadrotor import (
    Airframe,
    CascadeBlocks,
    FlightBlocks,
    LoopRates,
    add_cascade,
    quadrotor_diagram,
    wire_cascade,
    x500_airframe,
)
from .system import QuadrotorSystem, quadrotor_system, set_flying_mass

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
    "add_cascade",
    "wire_cascade",
    "CascadeBlocks",
    "PropulsionSpec",
    "PackSpec",
    "ElectricPropulsion",
    "set_soc",
    "SpeedController",
    "Circuit",
    "solve_circuit",
    "propulsion_derivative",
    "duty_for_speed",
    "HoverPoint",
    "hover_point",
    "hover_endurance",
    "open_circuit_voltage",
    "propeller_thrust",
    "propeller_torque",
    "AirData",
    "Wind",
    "Gust",
    "WindAtVehicle",
    "enu_to_world",
    "ned_to_world",
    "frd_to_body",
    "px4_attitude_to_world",
    "ManoeuvrePlan",
    "ExcitationSource",
    "identification_plan",
    "validation_plan",
    "turbulence_parameters",
    "set_wind",
    "SensorSettings",
    "SampledNoise",
    "NavigationBlocks",
    "Mission",
    "Mode",
    "Cause",
    "LinkLossAction",
    "Transition",
    "flight_state_machine",
    "FlightEvents",
    "Guidance",
    "Arming",
    "GroundContact",
    "TransitionLog",
    "quadrotor_system",
    "QuadrotorSystem",
    "set_flying_mass",
    "seed_turbulence",
    "seed_sensors",
]
