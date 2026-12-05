# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The end of the pack: no charge below zero, no power from an empty pack.

On the X500's nominal units and its illustrative pack.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import DiagramBuilder, SimulatorOptions, library

pytest.importorskip("mujoco")

from jaxterity.flight import (  # noqa: E402
    ElectricPropulsion,
    propeller_torque,
    propulsion_derivative,
    quadrotor_system,
    solve_circuit,
    x500_airframe,
)
from jaxterity.zoo import x500  # noqa: E402

_N = 4
_DUTY = jnp.array([0.2, 0.55, 0.8, 1.0])
_SPEED = jnp.array([300.0, 700.0, 900.0, 1000.0])
_POLARISATION = 0.3
_EMPTY_VOLTS = 12.8  # the pack's open-circuit curve at zero charge


def _options(t_end, *, stiff=False, **kwargs):
    return SimulatorOptions(
        math_backend="jax",
        ode_solver_method="bdf" if stiff else "rk4",
        max_minor_step_size=None if stiff else 1e-3,
        rtol=1e-8 if stiff else 1e-3,
        atol=1e-10 if stiff else 1e-6,
        max_major_steps=int(t_end * 1000) + 10,
        **kwargs,
    )


# --- the circuit ----------------------------------------------------------------


def test_an_empty_pack_gives_no_current():
    unit, pack = x500.propulsion(), x500.battery()
    for soc in (0.0, -0.01):
        voltage, current, motor = solve_circuit(
            unit, pack, _DUTY, _SPEED, soc, _POLARISATION
        )
        assert float(current) == 0.0
        assert np.all(np.asarray(motor) == 0.0)
        assert float(voltage) == pytest.approx(_EMPTY_VOLTS - _POLARISATION)
        speed_rate, soc_rate, polarisation_rate = propulsion_derivative(
            unit, pack, _DUTY, _SPEED, soc, _POLARISATION
        )
        assert float(soc_rate) == 0.0
        # Only the propellers act on the shafts.
        np.testing.assert_allclose(
            speed_rate, -propeller_torque(unit, _SPEED) / unit.inertia, rtol=1e-12
        )
        assert float(polarisation_rate) == pytest.approx(
            -_POLARISATION
            / float(pack.polarisation_resistance * pack.polarisation_capacitance)
        )


@pytest.mark.parametrize(
    "soc, share", [(0.0004, 0.4), (0.00075, 0.75), (0.001, 1.0), (0.7, 1.0)]
)
def test_over_the_last_charge_a_falling_share_is_delivered(soc, share):
    unit, pack = x500.propulsion(), x500.battery()
    voltage, current, motor = solve_circuit(
        unit, pack, _DUTY, _SPEED, soc, _POLARISATION
    )
    resistance = unit.motor_resistance + _DUTY**2 * unit.supply_resistance
    connected = (_DUTY * voltage - unit.motor_constant * _SPEED) / resistance
    np.testing.assert_allclose(motor, share * connected, rtol=1e-12)
    np.testing.assert_allclose(current, jnp.sum(_DUTY * motor), rtol=1e-12)
    source = np.interp(soc, pack.soc_points, pack.voltage_points) - _POLARISATION
    np.testing.assert_allclose(voltage, source - pack.resistance * current, rtol=1e-12)


# --- the block on a constant duty -----------------------------------------------


@pytest.fixture(scope="module")
def powered_block():
    """Four units at 70 % duty: ``run(soc0, t_end, capacity)`` to the state."""
    builder = DiagramBuilder()
    duty = builder.add(library.Constant(jnp.full(_N, 0.7), name="duty"))
    density = builder.add(library.Constant(1.225, name="density"))
    block = builder.add(
        ElectricPropulsion(
            x500.propulsion(), x500.battery(), _N, w0=jnp.full(_N, 700.0)
        )
    )
    builder.connect(duty.output_ports[0], block.input_ports[0])
    builder.connect(density.output_ports[0], block.input_ports[1])
    diagram = builder.build()
    base = diagram.create_context()

    def context(soc0, capacity=5.0):
        sub = base[block.system_id]
        sub = sub.with_continuous_state(sub.continuous_state.at[_N].set(soc0))
        return base.with_subcontext(
            block.system_id, sub.with_parameter("capacity", capacity)
        )

    def run(soc0, t_end):
        result = jaxonomy.simulate(
            diagram,
            context(soc0),
            (0.0, t_end),
            options=_options(t_end, enable_autodiff=True),
        )
        return result.context[block.system_id].continuous_state

    return diagram, block, context, run


def test_a_step_that_overshoots_empty_still_reads_zero(powered_block):
    """A 2 mA·h pack empties within a few of the solver's 1 ms steps."""
    diagram, block, context, _ = powered_block
    result = jaxonomy.simulate(
        diagram,
        context(0.01, capacity=0.002),
        (0.0, 0.05),
        options=_options(0.05),
        recorded_signals={"soc": block.output_ports[1]},
    )
    assert float(result.context[block.system_id].continuous_state[_N]) < 0.0
    assert float(np.min(result.outputs["soc"])) == 0.0


def test_the_end_is_the_same_under_jit_and_vmap(powered_block):
    *_, run = powered_block
    one = jax.jit(lambda soc0: run(soc0, 1.0))
    starts = jnp.array([0.0, 0.002, 0.5])
    batched = np.asarray(jax.jit(jax.vmap(lambda soc0: run(soc0, 1.0)))(starts))
    np.testing.assert_allclose(
        batched, np.stack([one(soc0) for soc0 in starts]), rtol=1e-12
    )
    # Empty from the start: no charge drawn, and the rotors have run down.
    assert batched[0, _N] == 0.0
    assert np.all(batched[0, :_N] < 300.0)
    assert np.all(batched[2, :_N] > 800.0)


def test_the_gradient_follows_the_instant_the_pack_empties(powered_block):
    """Shaft speed at 1.5 s of a run whose pack empties at about 0.8 s: more
    charge empties it later, so the rotors have coasted for less long."""
    *_, run = powered_block

    def speed(soc0):
        return run(soc0, 1.5)[0]

    value = jax.jit(speed)
    assert float(value(0.001)) < 500.0
    gradient = float(jax.jit(jax.grad(speed))(0.001))
    step = 2e-5  # moves the emptying by some fifteen solver steps
    difference = float(value(0.001 + step) - value(0.001 - step)) / (2 * step)
    assert gradient == pytest.approx(difference, rel=0.01)
    assert gradient > 1e5


# --- in flight ------------------------------------------------------------------


def _hover_high(soc0, **kwargs):
    return quadrotor_system(
        x500_airframe(),
        x500.propulsion(),
        x500.battery(),
        position_setpoint=[0.0, 0.0, 20.0],
        q0=[0.0, 0.0, 20.0, 1.0, 0.0, 0.0, 0.0],
        soc0=soc0,
        **kwargs,
    )


def test_a_flight_that_drains_the_pack_comes_down():
    """A hover at 20 m with 0.4 % of charge left, about 3 s of it."""
    system = _hover_high(0.004)
    ports = system.propulsion.output_ports
    result = jaxonomy.simulate(
        system.diagram,
        system.context(),
        (0.0, 6.0),
        options=_options(6.0, buffer_length=40_000),
        recorded_signals={
            "q": system.body.output_ports[0],
            "qd": system.body.output_ports[1],
            "speeds": ports[0],
            "soc": ports[1],
            "voltage": ports[2],
            "current": ports[3],
        },
    )
    t = np.asarray(result.time)
    out = {name: np.asarray(value) for name, value in result.outputs.items()}
    state = np.asarray(result.context[system.propulsion.system_id].continuous_state)
    hover = out["speeds"][0, 0]

    assert out["soc"].min() >= 0.0 and state[_N] >= 0.0
    # Hover holds while there is charge to speak of.
    charged = out["soc"] > 1e-3
    assert np.abs(out["q"][charged, 2] - 20.0).max() < 0.05
    assert out["current"][charged].min() > 15.0
    # Then the pack is empty, and gives nothing.
    assert 3.0 < t[np.argmax(out["soc"] < 1e-5)] < 3.6
    empty = out["soc"] < 1e-9
    assert empty[-1]
    assert np.abs(out["current"][empty]).max() < 0.01
    assert out["voltage"][-1] == pytest.approx(_EMPTY_VOLTS - state[_N + 1], abs=1e-6)
    # The rotors run down and the vehicle falls.
    assert out["speeds"][-1].max() < 0.2 * hover
    assert out["q"][-1, 2] < 5.0
    assert out["qd"][-1, 2] < -10.0


def test_the_compiled_units_stop_at_an_empty_pack():
    pytest.importorskip("sympy")
    system = _hover_high(0.0004, network=True)
    power = system.propulsion
    result = jaxonomy.simulate(
        system.diagram,
        system.context(),
        (0.0, 0.45),
        options=_options(0.45, stiff=True, buffer_length=100_000),
        recorded_signals={
            "speeds": power.speeds,
            "soc": power.soc,
            "current": power.current,
        },
    )
    t = np.asarray(result.time)
    out = {name: np.asarray(value) for name, value in result.outputs.items()}
    assert out["soc"].min() == 0.0 and out["soc"][-1] == 0.0
    emptied = t[np.argmax(out["soc"] == 0.0)]
    assert 0.25 < emptied < 0.4
    assert out["current"][(t > 0.01) & (t < 0.25)].min() > 15.0
    assert np.abs(out["current"][t > emptied + 5e-3]).max() < 1e-3
    assert out["speeds"][-1].max() < 0.5 * out["speeds"][0, 0]
