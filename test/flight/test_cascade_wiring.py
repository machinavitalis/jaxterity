# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The cascade wired into a caller's own diagram, with public names."""

from __future__ import annotations

import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import DiagramBuilder, SimulatorOptions
from jaxonomy.library import Adder, Constant, isa_density

pytest.importorskip("mujoco")

from jaxterity.flight import (  # noqa: E402
    AirData,
    CascadeBlocks,
    ElectricPropulsion,
    LoopRates,
    RotorForce,
    SpeedController,
    add_cascade,
    hover_point,
    quadrotor_system,
    wire_cascade,
    x500_airframe,
)
from jaxterity.robot import RobotBlock  # noqa: E402
from jaxterity.zoo import x500  # noqa: E402

# None of these is a default, so one that is dropped or swapped shows.
_RATES = LoopRates(position=40.0, velocity=40.0, attitude=200.0, rate=800.0)
_GAINS = {
    "position": {"kp": (1.0, 1.0, 0.9)},
    "velocity": {"kp": (2.5, 2.5, 3.5)},
    "attitude": {"kp": (6.0, 6.0, 1.8)},
    "rate": {"kp": (18.0, 18.0, 7.0)},
}
_SETPOINT = (0.6, -0.4, 0.3)
_YAW = 0.5


def _own_diagram():
    """The aircraft of ``quadrotor_system``, part by part, in the same order."""
    airframe, unit, pack = x500_airframe(), x500.propulsion(), x500.battery()
    start = hover_point(
        unit, pack, airframe.mass * 9.81 / 4, density=isa_density(0.0), soc=1.0
    )
    builder = DiagramBuilder()

    def constant(value, name):
        return builder.add(Constant(jnp.asarray(value, dtype=float), name=name))

    setpoint = constant(_SETPOINT, "position_setpoint")
    yaw = constant(_YAW, "yaw_setpoint")
    wind = constant((0.0, 0.0, 0.0), "wind")
    disturbance = constant(jnp.zeros(6), "disturbance")
    cascade = add_cascade(builder, airframe, rates=_RATES, **_GAINS)
    speed_controller = builder.add(
        SpeedController(unit, 4, duty0=jnp.full(4, start.duty))
    )
    power = builder.add(
        ElectricPropulsion(unit, pack, 4, w0=jnp.full(4, start.speed), soc0=1.0)
    )
    air = builder.add(AirData(field_elevation=0.0))
    force = builder.add(
        RotorForce(
            airframe.rotors,
            drag_coefficient=airframe.drag_coefficient,
            density_input=True,
        )
    )
    body = builder.add(
        RobotBlock(airframe.robot, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0] * 6)
    )
    total = builder.add(Adder(2, name="total_force"))
    q, qd = body.output_ports
    speeds, soc, voltage = power.output_ports[:3]
    wire_cascade(
        builder,
        cascade,
        position_setpoint=setpoint.output_ports[0],
        yaw_setpoint=yaw.output_ports[0],
        q=q,
        qd=qd,
    )
    for source, destination in (
        (cascade.allocator.output_ports[0], speed_controller.input_ports[0]),
        (speeds, speed_controller.input_ports[1]),
        (voltage, speed_controller.input_ports[2]),
        (speed_controller.output_ports[0], power.input_ports[0]),
        (q, air.input_ports[0]),
        (air.output_ports[0], power.input_ports[1]),
        (speeds, force.input_ports[0]),
        (q, force.input_ports[1]),
        (qd, force.input_ports[2]),
        (wind.output_ports[0], force.input_ports[3]),
        (air.output_ports[0], force.input_ports[4]),
        (force.output_ports[0], total.input_ports[0]),
        (disturbance.output_ports[0], total.input_ports[1]),
        (total.output_ports[0], body.input_ports[0]),
    ):
        builder.connect(source, destination)
    signals = {"q": q, "qd": qd, "speeds": speeds, "soc": soc}
    return builder.build(), cascade, signals


def _fly(diagram, context, signals):
    result = jaxonomy.simulate(
        diagram,
        context,
        (0.0, 0.5),
        options=SimulatorOptions(
            math_backend="jax",
            ode_solver_method="rk4",
            max_minor_step_size=1e-3,
            max_major_steps=1000,  # the 800 Hz and 1 kHz instants differ
            buffer_length=4000,
        ),
        recorded_signals=signals,
    )
    return {"t": np.asarray(result.time)} | {
        name: np.asarray(value) for name, value in result.outputs.items()
    }


def test_a_callers_diagram_flies_step_for_step_as_the_built_system_does():
    system = quadrotor_system(
        x500_airframe(),
        x500.propulsion(),
        x500.battery(),
        position_setpoint=_SETPOINT,
        yaw_setpoint=_YAW,
        rates=_RATES,
        **_GAINS,
    )
    built = _fly(
        system.diagram,
        system.context(),
        {
            "q": system.body.output_ports[0],
            "qd": system.body.output_ports[1],
            "speeds": system.propulsion.output_ports[0],
            "soc": system.propulsion.output_ports[1],
        },
    )
    diagram, cascade, signals = _own_diagram()
    own = _fly(diagram, diagram.create_context(), signals)

    assert isinstance(cascade, CascadeBlocks)
    assert [loop.dt for loop in cascade[:4]] == [1 / 40, 1 / 40, 1 / 200, 1 / 800]
    for name, loop in zip(_GAINS, cascade[:4]):
        kp = loop.dynamic_parameters["kp"].get()
        np.testing.assert_array_equal(kp, _GAINS[name]["kp"], err_msg=name)
    assert own["t"][-1] == pytest.approx(0.5)
    assert np.linalg.norm(own["q"][-1, :3]) > 0.1  # it went somewhere
    assert own.keys() == built.keys()
    for name, value in built.items():
        np.testing.assert_array_equal(own[name], value, err_msg=name)


def test_the_cascades_earlier_names_still_build_it():
    from jaxterity.flight.quadrotor import _add_cascade, _wire_cascade

    assert _wire_cascade is wire_cascade
    blocks = _add_cascade(
        DiagramBuilder(),
        x500_airframe(),
        LoopRates(10.0, 20.0, 30.0, 40.0),
        {"name": "p"},
        {"name": "v"},
        {"name": "a"},
        {"name": "r"},
    )
    assert [(loop.name, loop.dt) for loop in blocks[:4]] == [
        ("p", 1 / 10),
        ("v", 1 / 20),
        ("a", 1 / 30),
        ("r", 1 / 40),
    ]
