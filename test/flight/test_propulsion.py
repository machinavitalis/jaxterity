# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Electric propulsion: the averaged block, and the X500 flown through it.

The reference for the block is Jaxonomy's compiled propulsion unit: one unit on
its own battery for the dynamics, the hover current and the endurance, and four
units on one pack in the flight loop. The flights are held to the bounds of the
ideal-rotor cascade (``test_flight.py``). All on nominal values.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import DiagramBuilder, SimulatorOptions, library
from jaxonomy.library import isa_density

from jaxterity.errors import JaxterityError
from jaxterity.flight import (
    ElectricPropulsion,
    PackSpec,
    PropulsionSpec,
    hover_endurance,
    hover_point,
    open_circuit_voltage,
    propeller_thrust,
    quadrotor_system,
    solve_circuit,
    x500_airframe,
)
from jaxterity.physics import add_propulsion_network
from jaxterity.testing import tolerances as tol
from jaxterity.testing.determinism import assert_deterministic
from jaxterity.zoo import x500

pytest.importorskip("mujoco")

_THRUST = x500.MASS * 9.81 / 4.0  # per rotor, N
_N = 4


def _options(t_end, *, stiff=False, **kwargs):
    return SimulatorOptions(
        math_backend="jax",
        ode_solver_method="bdf" if stiff else "rk4",
        max_minor_step_size=None if stiff else 1e-3,
        rtol=1e-8 if stiff else 1e-3,
        atol=1e-10 if stiff else 1e-6,
        max_major_steps=int(t_end * 1000) + 10,
        buffer_length=40_000,
        **kwargs,
    )


def _quarter(pack: PackSpec) -> PackSpec:
    """The share of the pack one of four equally loaded units sees."""
    return PackSpec(
        capacity=pack.capacity / 4,
        soc_points=pack.soc_points,
        voltage_points=pack.voltage_points,
        resistance=4 * pack.resistance,
        polarisation_resistance=4 * pack.polarisation_resistance,
        polarisation_capacitance=pack.polarisation_capacitance / 4,
    )


# --- the parts ----------------------------------------------------------------


def test_the_x500_propeller_reproduces_the_airframe_rotor_constants():
    propulsion = pytest.importorskip("jaxonomy.acausal").propulsion
    unit = x500.propulsion()
    k_f, k_m = unit.rotor_constants()
    assert float(k_f) == pytest.approx(x500.K_F, rel=1e-12)
    assert float(k_m) == pytest.approx(x500.K_M, rel=1e-12)
    upstream = propulsion.propeller_rotor_constants(
        float(unit.thrust_coefficient),
        float(unit.torque_coefficient),
        float(unit.diameter),
    )
    np.testing.assert_allclose(upstream, (x500.K_F, x500.K_M), rtol=1e-12)
    speed = 700.0
    assert float(propeller_thrust(unit, speed)) == pytest.approx(x500.K_F * speed**2)


def test_the_circuit_solution_satisfies_every_equation():
    unit, pack = x500.propulsion(), x500.battery()
    duty = jnp.array([0.2, 0.55, 0.8, 1.0])
    speed = jnp.array([300.0, 700.0, 900.0, 1000.0])
    soc, polarisation = 0.7, 0.3
    voltage, current, motor = solve_circuit(unit, pack, duty, speed, soc, polarisation)
    source = np.interp(soc, pack.soc_points, pack.voltage_points) - polarisation
    np.testing.assert_allclose(voltage, source - pack.resistance * current, rtol=1e-12)
    np.testing.assert_allclose(current, jnp.sum(duty * motor), rtol=1e-12)
    # The motor sees the duty's share of what is left after the supply wiring.
    at_motor = duty * (voltage - unit.supply_resistance * duty * motor)
    np.testing.assert_allclose(
        at_motor,
        unit.motor_resistance * motor + unit.motor_constant * speed,
        rtol=1e-12,
    )


def test_bad_specs_are_refused():
    with pytest.raises(JaxterityError, match="soc_points"):
        PackSpec(5.0, [1.0, 0.0], [16.0, 13.0], 0.01, 0.02, 500.0)
    with pytest.raises(JaxterityError, match="inertia"):
        PropulsionSpec(0.1, 0.01, 0.0, 0.02, 0.254, 0.07, 0.004)
    with pytest.raises(JaxterityError, match="cannot hover"):
        quadrotor_system(
            x500_airframe(),
            x500.propulsion(),
            PackSpec(5.0, [0.0, 1.0], [6.0, 7.0], 0.015, 0.02, 500.0),
        )


# --- against Jaxonomy's compiled unit ------------------------------------------


def _upstream_unit(duty_block, w0, *, pack=None):
    """Jaxonomy's unit on a quarter of the pack. ``duty_block`` None closes a
    loop that holds the hover thrust."""
    acausal = pytest.importorskip("jaxonomy.acausal")
    pytest.importorskip("sympy")
    unit, pack = x500.propulsion(), _quarter(x500.battery()) if pack is None else pack
    ev, ad = acausal.EqnEnv(), acausal.AcausalDiagram()
    handle = acausal.propulsion.electric_propulsion_unit(
        ev,
        ad,
        battery=acausal.electrical.Battery(
            ev,
            name="battery",
            AH=float(pack.capacity),
            OCV_soc=pack.soc_points,
            OCV_volts=pack.voltage_points,
            R=float(pack.resistance),
            Rp=float(pack.polarisation_resistance),
            Cp=float(pack.polarisation_capacitance),
            initial_soc=1.0,
            initial_soc_fixed=True,
            enable_soc_port=True,
        ),
        motor=acausal.electrical.IdealMotor(
            ev,
            name="motor",
            R=float(unit.motor_resistance),
            K=float(unit.motor_constant),
            L=2e-5,
            J=float(unit.inertia),
            initial_velocity=float(w0),
            initial_velocity_fixed=True,
        ),
        propeller=acausal.rotational.Propeller(
            ev,
            name="propeller",
            D=float(unit.diameter),
            CT=float(unit.thrust_coefficient),
            CQ=float(unit.torque_coefficient),
        ),
        supply_resistance=float(unit.supply_resistance),
    )
    system = acausal.AcausalCompiler(ev, ad)(name="drive")
    builder = DiagramBuilder()
    builder.add(system)
    ports = {
        name: handle.output_port(system, name)
        for name in ("speed", "thrust", "battery_current", "battery_voltage", "soc")
    }
    if duty_block is None:
        error = builder.add(library.Adder(2, operators="+-", name="error"))
        target = builder.add(library.Constant(_THRUST, name="target"))
        gain = builder.add(library.Gain(0.3, name="gain"))
        point = hover_point(unit, x500.battery(), _THRUST)
        duty_block = builder.add(library.Integrator(float(point.duty), name="duty"))
        builder.connect(target.output_ports[0], error.input_ports[0])
        builder.connect(ports["thrust"], error.input_ports[1])
        builder.connect(error.output_ports[0], gain.input_ports[0])
        builder.connect(gain.output_ports[0], duty_block.input_ports[0])
    else:
        builder.add(duty_block)
    builder.connect(duty_block.output_ports[0], handle.input_port(system, "duty"))
    return builder.build(), ports


def test_the_averaged_block_follows_the_compiled_unit():
    """One unit on its share of the pack, through a duty step: shaft speed within
    0.2 %, pack current and voltage within 1 % once the motor's inductance (which
    the block leaves out) has had a millisecond."""
    unit, pack = x500.propulsion(), _quarter(x500.battery())
    w0, t_end = 700.0, 0.4
    step = library.Step(start_value=0.5, end_value=0.65, step_time=0.1, name="duty")
    diagram, ports = _upstream_unit(step, w0)
    upstream = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=_options(t_end, stiff=True, max_major_step_length=1e-3),
        recorded_signals=ports,
    )

    builder = DiagramBuilder()
    duty = builder.add(
        library.Step(start_value=0.5, end_value=0.65, step_time=0.1, name="duty")
    )
    rho = builder.add(library.Constant(1.225, name="rho"))
    block = builder.add(ElectricPropulsion(unit, pack, 1, w0=[w0]))
    builder.connect(duty.output_ports[0], block.input_ports[0])
    builder.connect(rho.output_ports[0], block.input_ports[1])
    diagram = builder.build()
    mine = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=_options(t_end),
        recorded_signals={
            "speed": block.output_ports[0],
            "soc": block.output_ports[1],
            "battery_voltage": block.output_ports[2],
            "battery_current": block.output_ports[3],
        },
    )
    times = np.arange(0.002, t_end, 0.002)
    times = times[(times < 0.1) | (times > 0.102)]  # past the inductance's step

    def at(result, name):
        values = np.asarray(result.outputs[name]).reshape(len(result.time), -1)[:, 0]
        return np.interp(times, np.asarray(result.time), values)

    for name, rtol in (
        ("speed", 2e-3),
        ("battery_current", 1e-2),
        ("battery_voltage", 1e-2),
        ("soc", 1e-5),
    ):
        np.testing.assert_allclose(at(mine, name), at(upstream, name), rtol=rtol)
    assert at(mine, "speed")[-1] > 1.1 * at(mine, "speed")[0]  # the step did it


def test_hover_current_and_endurance_are_the_compiled_unit_s():
    """The unit holding a quarter of the X500's weight on a quarter of its pack,
    run for ten minutes: its current is what :func:`hover_point` gives (0.2 %),
    and the time it takes to reach its final charge is what
    :func:`hover_endurance` gives (0.5 %)."""
    unit, pack = x500.propulsion(), x500.battery()
    point = hover_point(unit, pack, _THRUST)
    diagram, ports = _upstream_unit(None, point.speed)
    t_end = 600.0
    result = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=_options(t_end, stiff=True, max_major_step_length=2.0),
        recorded_signals=ports,
    )
    time = np.asarray(result.time)
    soc = np.asarray(result.outputs["soc"])
    current = np.asarray(result.outputs["battery_current"])
    assert time[-1] == pytest.approx(t_end)
    assert 0.2 < soc[-1] < 0.4
    for moment in (60.0, 300.0, 590.0):
        k = np.searchsorted(time, moment)
        want = hover_point(unit, pack, _THRUST, soc=float(soc[k])).current / 4
        assert current[k] == pytest.approx(float(want), rel=2e-3)
    lasted = hover_endurance(unit, pack, _THRUST, soc_end=float(soc[-1]))
    assert float(lasted) == pytest.approx(t_end, rel=5e-3)


def test_four_compiled_units_flying_match_the_averaged_block():
    """The first quarter second of a step, flown through four compiled units on
    one pack and through the block: position within 0.1 mm, shaft speeds within
    1 rad/s."""
    pytest.importorskip("sympy")
    t_end = 0.25

    def fly(network):
        system = quadrotor_system(
            x500_airframe(),
            x500.propulsion(),
            x500.battery(),
            position_setpoint=[0.5, 0.0, 0.3],
            network=network,
        )
        speeds = (
            system.propulsion.speeds if network else system.propulsion.output_ports[0]
        )
        result = jaxonomy.simulate(
            system.diagram,
            system.context(),
            (0.0, t_end),
            options=_options(t_end, stiff=network),
            recorded_signals={"q": system.body.output_ports[0], "speeds": speeds},
        )
        time = np.asarray(result.time)
        return (
            time,
            np.asarray(result.outputs["q"]),
            np.asarray(result.outputs["speeds"]),
        )

    def on(times, time, values):
        return np.stack(
            [np.interp(times, time, values[:, i]) for i in range(values.shape[1])]
        )

    times = np.linspace(0.01, t_end, 25)
    fast_t, fast_q, fast_w = fly(False)
    full_t, full_q, full_w = fly(True)
    np.testing.assert_allclose(
        on(times, fast_t, fast_q), on(times, full_t, full_q), atol=1e-4
    )
    np.testing.assert_allclose(
        on(times, fast_t, fast_w), on(times, full_t, full_w), atol=1.0
    )
    assert np.ptp(full_w) > 50.0  # the rotors were worked
    assert np.linalg.norm(full_q[-1, :3]) > 0.01  # and it moved


def test_the_compiled_pack_reads_its_series_drop_from_the_start():
    """At t = 0 the RC pair is relaxed, so the terminals read the open-circuit
    voltage less the series drop of the current the pack starts with."""
    pytest.importorskip("sympy")
    pack, soc0, current0 = x500.battery(), 0.8, 20.0
    builder = DiagramBuilder()
    net = add_propulsion_network(
        builder, x500.propulsion(), pack, soc0=soc0, current0=current0
    )
    duty = builder.add(library.Constant(jnp.zeros(_N)))
    density = builder.add(library.Constant(1.225))
    builder.connect(duty.output_ports[0], net.duty)
    builder.connect(density.output_ports[0], net.density)
    diagram = builder.build()
    result = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 1e-4),
        options=_options(1e-4, stiff=True),
        recorded_signals={"voltage": net.voltage},
    )
    drop = float(pack.resistance) * current0
    want = float(open_circuit_voltage(pack, soc0)) - drop
    assert float(result.outputs["voltage"][0]) == pytest.approx(want, abs=1e-6)


# --- flying ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def powered():
    return quadrotor_system(x500_airframe(), x500.propulsion(), x500.battery())


def _fly(system, t_end, setpoint=(0.0, 0.0, 0.0), soc0=None):
    context = system.context()
    block = system.position_setpoint
    sub = context[block.system_id].with_parameter(
        "value", jnp.asarray(setpoint, dtype=float)
    )
    context = context.with_subcontext(block.system_id, sub)
    result = jaxonomy.simulate(
        system.diagram,
        context,
        (0.0, t_end),
        options=_options(t_end),
        recorded_signals={
            "q": system.body.output_ports[0],
            "speeds": system.propulsion.output_ports[0],
            "current": system.propulsion.output_ports[3],
            "duty": system.speed_controller.output_ports[0],
            "saturation": system.allocator.output_ports[1],
        },
    )
    assert np.asarray(result.time)[-1] == pytest.approx(t_end)
    return np.asarray(result.time), {
        k: np.asarray(v) for k, v in result.outputs.items()
    }


@pytest.mark.parametrize(
    "axis,sign", [(0, 1), (1, -1), (2, 1), (2, -1)], ids=["x", "-y", "up", "down"]
)
def test_a_one_metre_step_meets_the_ideal_rotor_bounds(powered, axis, sign):
    target = np.zeros(3)
    target[axis] = sign
    time, out = _fly(powered, 5.0, target)
    along = sign * out["q"][:, axis]
    assert along.max() - 1.0 < 0.15
    assert time[np.abs(along - 1.0) > 0.02].max() < 3.0
    assert np.abs(np.delete(out["q"][:, :3], axis, axis=1)).max() < 0.05
    assert not np.any(out["saturation"])
    assert out["duty"].max() < 0.97 and out["duty"].min() > 0.05


def test_hover_holds_and_draws_the_hover_point_s_current(powered):
    t_end = 5.0
    time, out = _fly(powered, t_end)
    assert np.abs(out["q"][:, :3]).max() < 5e-3
    unit, pack = x500.propulsion(), x500.battery()
    # The pack's polarisation has settled by 1 − exp(−t / R_p C_p) of its value.
    settled = 1.0 - np.exp(-t_end / 10.0)
    partly = PackSpec(
        pack.capacity,
        pack.soc_points,
        pack.voltage_points,
        pack.resistance,
        pack.polarisation_resistance * settled,
        pack.polarisation_capacitance,
    )
    point = hover_point(unit, partly, _THRUST)
    assert out["current"][-1] == pytest.approx(float(point.current), rel=5e-3)
    np.testing.assert_allclose(out["speeds"][-1], float(point.speed), rtol=2e-3)
    assert 17.0 < out["current"][-1] < 18.0


def test_thin_air_reaches_both_the_propellers_and_the_rotor_forces():
    """At 3000 m the hover needs faster shafts and draws more power: after the
    velocity integrator has taken up the controller's sea-level thrust map, the
    speeds and current are the hover point's at that altitude's density. Until
    then the vehicle sags, by about 0.75 m."""
    elevation = 3000.0
    density = float(isa_density(elevation))
    system = quadrotor_system(
        x500_airframe(),
        x500.propulsion(),
        x500.battery(),
        field_elevation=elevation,
    )
    _, out = _fly(system, 15.0)
    assert 0.6 < -out["q"][:, 2].min() < 0.9
    assert np.abs(out["q"][-1, :3]).max() < 0.02
    point = hover_point(x500.propulsion(), x500.battery(), _THRUST, density=density)
    sea = hover_point(x500.propulsion(), x500.battery(), _THRUST)
    assert float(point.speed) > 1.1 * float(sea.speed)
    assert float(point.current) > 1.1 * float(sea.current)
    np.testing.assert_allclose(out["speeds"][-1], float(point.speed), rtol=3e-3)
    assert out["current"][-1] == pytest.approx(float(point.current), rel=5e-3)


def test_thrust_falls_as_the_pack_sags():
    """The same duty ratio from a full pack and from one at 20 %: the open
    circuit voltage falls 12 %, the thrust 20 %."""
    unit, pack = x500.propulsion(), x500.battery()
    duty = float(hover_point(unit, pack, _THRUST).duty)  # settled polarisation
    builder = DiagramBuilder()
    command = builder.add(library.Constant(jnp.full(_N, duty), name="duty"))
    rho = builder.add(library.Constant(1.225, name="rho"))
    thrust = {}
    block = builder.add(
        ElectricPropulsion(unit, pack, _N, w0=jnp.full(_N, 700.0), soc0=1.0)
    )
    builder.connect(command.output_ports[0], block.input_ports[0])
    builder.connect(rho.output_ports[0], block.input_ports[1])
    diagram = builder.build()
    context = diagram.create_context()
    for soc in (1.0, 0.2):
        sub = context[block.system_id]
        start = sub.continuous_state.at[_N].set(soc)
        result = jaxonomy.simulate(
            diagram,
            context.with_subcontext(block.system_id, sub.with_continuous_state(start)),
            (0.0, 0.5),
            options=_options(0.5),
        )
        state = result.context[block.system_id].continuous_state
        thrust[soc] = float(jnp.sum(propeller_thrust(unit, state[:_N])))
    # A fresh pack gives a little more than hover; at 20 % it can no longer.
    assert thrust[1.0] > 4 * _THRUST > thrust[0.2]
    assert 1.0 - thrust[0.2] / thrust[1.0] == pytest.approx(0.20, abs=0.005)


def test_two_powered_runs_are_bit_identical(powered):
    def run():
        return _fly(powered, 0.5, (0.5, -0.3, 0.2))[1]["q"]

    assert_deterministic(run, label="X500 with propulsion units")


def test_the_powered_flight_matches_its_golden(powered):
    """Three seconds toward a corner: body state, shaft speeds and pack state."""
    context = powered.context()
    block = powered.position_setpoint
    sub = context[block.system_id].with_parameter(
        "value", jnp.asarray([1.0, -0.5, 0.3])
    )
    context = context.with_subcontext(block.system_id, sub)
    result = jaxonomy.simulate(
        powered.diagram, context, (0.0, 3.0), options=_options(3.0)
    )
    state = np.asarray(result.context[powered.body.system_id].continuous_state)
    power = np.asarray(result.context[powered.propulsion.system_id].continuous_state)
    path = Path(__file__).with_name("golden_x500_powered.npz")
    if os.environ.get("JAXTERITY_REGEN_GOLDEN"):
        np.savez(path, state=state, power=power)
        pytest.skip("regenerated the powered flight golden")
    golden = np.load(path)
    for got, want, quantity in (
        (state[:7], golden["state"][:7], "joint_position"),
        (state[7:], golden["state"][7:], "joint_velocity"),
        (power[:_N], golden["power"][:_N], "joint_velocity"),
        (power[_N:], golden["power"][_N:], "joint_position"),
    ):
        np.testing.assert_allclose(
            got,
            want,
            atol=tol.atol(quantity, "rk4", str(got.dtype)),
            rtol=tol.rtol(quantity, "rk4", str(got.dtype)),
        )


def test_the_endurance_gradient_in_capacity_is_its_elasticity():
    """Twice the capacity at the same pack current lasts twice as long."""
    unit, pack = x500.propulsion(), x500.battery()

    def lasts(capacity):
        scaled = PackSpec(
            capacity,
            pack.soc_points,
            pack.voltage_points,
            pack.resistance,
            pack.polarisation_resistance,
            pack.polarisation_capacitance,
        )
        return hover_endurance(unit, scaled, _THRUST)

    gradient = jax.grad(lasts)(5.0)
    assert float(gradient * 5.0 / lasts(5.0)) == pytest.approx(1.0, rel=1e-9)
