# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The whole aircraft flown through a mission, and through its failures.

The X500 on its propulsion units, one pack, its sensors and estimator, in a
5 m/s wind with turbulence, under the flight manager. Each failsafe flight
plants the cause and reads the transition off the record. All on nominal
values and illustrative mission numbers.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import DiagramBuilder, LeafSystem, SimulatorOptions
from jaxonomy.simulation.types import ResultsMode, ResultsOptions

pytest.importorskip("mujoco")

from jaxterity.errors import JaxterityError  # noqa: E402
from jaxterity.flight import (  # noqa: E402
    Cause,
    Mission,
    Mode,
    PackSpec,
    SensorSettings,
    Wind,
    quadrotor_system,
    x500_airframe,
)
from jaxterity.flight.navigation import seed_sensors  # noqa: E402
from jaxterity.testing import tolerances as tol  # noqa: E402
from jaxterity.zoo import x500  # noqa: E402

_WIND = Wind(5.0, from_direction=np.pi / 4)
#: Largest rotor speed the allocator may ask for, rad/s.
_SPEED_MAX = 1000.0
#: Spacing of the recorded samples, s. The rate loop and speed controllers run
#: at 1 ms, so a limit touched for less than this could go unseen.
_DT = 0.0025


def _system(**kwargs):
    kwargs = {
        "mission": Mission(),
        "sensors": SensorSettings(),
        "wind": _WIND,
        **kwargs,
    }
    return quadrotor_system(
        x500_airframe(), x500.propulsion(), x500.battery(), **kwargs
    )


def _flyer(system, t_end):
    """A compiled flight of ``system``: key in; time, signals and record out."""
    manager = {port.name: port for port in system.manager.output_ports}
    signals = {
        "q": system.body.output_ports[0],
        "qd": system.body.output_ports[1],
        "mode": manager["mode"],
        "saturated": system.allocator.output_ports[1],
        "command": system.allocator.output_ports[0],
        "duty": system.speed_controller.output_ports[0],
        "soc": system.propulsion.output_ports[1],
    }
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=int(t_end * 1000) + 10,
    )
    results = ResultsOptions(
        mode=ResultsMode.fixed_interval, fixed_results_interval=_DT
    )

    @jax.jit
    def run(context):
        result = jaxonomy.simulate(
            system.diagram,
            context,
            (0.0, t_end),
            options=options,
            results_options=results,
            recorded_signals=signals,
            postprocess=False,
        )
        record = result.context[system.log.system_id].discrete_state
        return result.time, result.outputs, record

    def fly(seed=0):
        time, out, record = run(system.context(jax.random.PRNGKey(seed)))
        time = np.asarray(time)
        kept = np.isfinite(time)
        flight = {name: np.asarray(value)[kept] for name, value in out.items()}
        flight["t"] = time[kept]
        flight["record"] = system.log.entries(np.asarray(record))
        return flight

    return fly


def _at(flight, entry, name="q"):
    """A recorded signal at the instant of a record's entry."""
    index = np.searchsorted(flight["t"], entry.time_ns / 1e9)
    return flight[name][min(index, flight["t"].size - 1)]


def _causes(flight):
    return [entry.cause for entry in flight["record"]]


def _entry(flight, cause):
    (found,) = [e for e in flight["record"] if e.cause == cause]
    return found


def _assert_down(flight):
    """Ended disarmed, on the ground, still."""
    assert flight["record"][-1].cause == Cause.TOUCHDOWN
    assert flight["mode"][-1] == Mode.DISARMED
    assert abs(flight["q"][-1, 2]) < 0.05
    assert np.linalg.norm(flight["qd"][-1]) < 0.05
    # Never harder on the ground than a landing at the landing speed.
    airborne = np.flatnonzero(flight["q"][:, 2] > 0.5)
    if airborne.size:
        contact = airborne[-1] + np.argmax(flight["q"][airborne[-1] :, 2] <= 0.0)
        assert -1.0 < flight["qd"][contact, 2] <= 0.0


def _from_home(flight, index=-1):
    return float(np.linalg.norm(flight["q"][index, :2]))


_NOMINAL = [
    Cause.START,
    Cause.HEIGHT_REACHED,
    Cause.WAYPOINT_REACHED,
    Cause.WAYPOINT_REACHED,
    Cause.MISSION_COMPLETE,
    Cause.HOME_REACHED,
    Cause.TOUCHDOWN,
]


@pytest.fixture(scope="module")
def nominal():
    """The nominal mission flown from four keys."""
    fly = _flyer(_system(), 60.0)
    return fly, [fly(seed) for seed in range(4)]


def test_the_nominal_mission_lands_home_with_its_reserve(nominal):
    mission = Mission()
    for flight in nominal[1]:
        assert _causes(flight) == _NOMINAL
        _assert_down(flight)
        assert _from_home(flight) < 0.5
        assert flight["soc"][-1] > 0.9 > mission.battery_reserve
        assert flight["record"][-1].time_ns < 55e9
        reached = [
            e
            for e in flight["record"]
            if e.cause in (Cause.WAYPOINT_REACHED, Cause.MISSION_COMPLETE)
        ]
        for entry, waypoint in zip(reached, mission.waypoints):
            # Judged on the estimate; the truth is within its error of that.
            assert np.linalg.norm(_at(flight, entry)[:3] - waypoint) < 1.5


def test_no_rotor_saturates_on_the_nominal_mission(nominal):
    for flight in nominal[1]:
        armed = flight["mode"] != Mode.DISARMED
        assert not np.any(flight["saturated"][armed])
        assert flight["command"][armed].max() < 0.95 * _SPEED_MAX
        assert flight["duty"][armed].max() < 0.95


def test_one_key_gives_one_mission(nominal):
    fly, flights = nominal
    again = fly(0)
    for name in ("q", "qd", "soc", "mode"):
        np.testing.assert_array_equal(again[name], flights[0][name])
    assert again["record"] == flights[0]["record"]
    assert not np.array_equal(flights[1]["q"], flights[0]["q"])


def test_the_nominal_mission_matches_its_golden(nominal):
    """The record, the position once a second and the final charge."""
    flight = nominal[1][0]
    record = np.array(flight["record"], dtype=np.int64)
    position = flight["q"][:: round(1.0 / _DT), :3]
    soc = flight["soc"][-1:]
    path = Path(__file__).with_name("golden_x500_mission.npz")
    if os.environ.get("JAXTERITY_REGEN_GOLDEN"):
        np.savez(path, record=record, position=position, soc=soc)
        pytest.skip("regenerated the mission golden")
    golden = np.load(path)
    np.testing.assert_array_equal(record, golden["record"])
    for got, want in ((position, golden["position"]), (soc, golden["soc"])):
        np.testing.assert_allclose(
            got,
            want,
            atol=tol.atol("joint_position", "rk4", str(got.dtype)),
            rtol=tol.rtol("joint_position", "rk4", str(got.dtype)),
        )


def test_thirty_two_seeded_missions_under_vmap_all_land_home():
    system = _system()
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=60_010,
    )

    def run(context):
        result = jaxonomy.simulate(
            system.diagram, context, (0.0, 60.0), options=options, postprocess=False
        )
        end = result.context
        return (
            end[system.log.system_id].discrete_state,
            end[system.body.system_id].continuous_state,
            system.propulsion.output_ports[1].eval(end),
        )

    contexts = [system.context(jax.random.PRNGKey(seed)) for seed in range(32)]
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *contexts)
    record, state, soc = jax.jit(jax.vmap(run))(stacked)
    for entries in map(system.log.entries, np.asarray(record)):
        assert [entry.cause for entry in entries] == _NOMINAL
        assert entries[-1].time_ns < 55e9
    state = np.asarray(state)
    assert np.linalg.norm(state[:, :2], axis=1).max() < 0.5
    assert np.abs(state[:, 2]).max() < 0.05
    assert np.asarray(soc).min() > 0.9


# -- the failsafes ------------------------------------------------------------


def test_a_battery_below_reserve_returns_and_lands():
    flight = _flyer(_system(soc0=0.32), 50.0)(0)
    entry = _entry(flight, Cause.BATTERY_LOW)
    assert (entry.source, entry.dest) == (Mode.MISSION, Mode.RETURN)
    # The first sample of the manager that sees the charge under the reserve.
    assert 0.2995 < float(_at(flight, entry, "soc")) <= 0.3001
    assert Cause.MISSION_COMPLETE not in _causes(flight)
    _assert_down(flight)
    assert _from_home(flight) < 0.5
    assert flight["soc"][-1] > 0.25


def test_a_battery_low_in_take_off_lands_there():
    flight = _flyer(_system(soc0=0.3003), 8.0)(0)
    entry = _entry(flight, Cause.BATTERY_LOW)
    assert (entry.source, entry.dest) == (Mode.TAKEOFF, Mode.LAND)
    _assert_down(flight)
    assert _from_home(flight) < 0.5
    assert flight["q"][:, 2].max() < 0.5


def test_a_pack_under_reserve_does_not_take_off():
    flight = _flyer(_system(soc0=0.29), 3.0)(0)
    assert flight["record"] == []
    assert np.all(flight["mode"] == Mode.DISARMED)
    assert np.all(flight["command"] >= 0.0)
    assert flight["q"][:, 2].max() <= 0.0


def test_a_mission_longer_than_the_pack_turns_back_and_falls_short():
    """The manager gives the mission up at the reserve and flies for home. It has
    no estimate of the energy that takes: the pack empties on the way, the
    vehicle comes down where it is, and the manager stays in return."""
    far = Mission(
        waypoints=[(200.0, 0.0, 5.0)],
        takeoff_height=5.0,
        return_height=5.0,
        geofence_radius=np.inf,
    )
    full = x500.battery()
    small = PackSpec(
        0.1,  # A·h: some twenty seconds of this aircraft
        full.soc_points,
        full.voltage_points,
        full.resistance,
        full.polarisation_resistance,
        full.polarisation_capacitance,
    )
    system = _system(
        mission=far, sensors=None, wind=(0.0, 0.0, 0.0), plant_battery=small
    )
    flight = _flyer(system, 24.0)()
    assert _causes(flight) == [Cause.START, Cause.HEIGHT_REACHED, Cause.BATTERY_LOW]
    turned = _entry(flight, Cause.BATTERY_LOW)
    assert (turned.source, turned.dest) == (Mode.MISSION, Mode.RETURN)
    assert flight["soc"].min() >= 0.0 and flight["soc"][-1] < 1e-9
    assert flight["mode"][-1] == Mode.RETURN
    # On the ground, still, well short of home.
    assert flight["q"][:, 2].max() > 4.5
    assert abs(flight["q"][-1, 2]) < 0.05
    assert np.linalg.norm(flight["qd"][-1]) < 0.05
    assert _from_home(flight) > 10.0


def test_a_lost_gnss_holds_then_lands():
    lost = SensorSettings(gnss_dropouts=[(15.0, float("inf"))])
    flight = _flyer(_system(sensors=lost), 50.0)(0)
    hold = _entry(flight, Cause.GNSS_LOST)
    land = _entry(flight, Cause.GNSS_TIMEOUT)
    assert (hold.source, hold.dest) == (Mode.MISSION, Mode.HOLD)
    assert (land.source, land.dest) == (Mode.HOLD, Mode.LAND)
    assert hold.time_ns / 1e9 == pytest.approx(16.0, abs=0.1)
    assert land.time_ns / 1e9 == pytest.approx(23.0, abs=0.1)
    _assert_down(flight)
    # Dead reckoning on the IMU: it comes down within 15 m of where it held.
    drift = np.linalg.norm(flight["q"][-1, :2] - _at(flight, hold)[:2])
    assert drift < 15.0


def test_a_gnss_that_comes_back_resumes_the_mission():
    back = SensorSettings(gnss_dropouts=[(15.0, 18.0)])
    flight = _flyer(_system(sensors=back), 62.0)(0)
    held = _entry(flight, Cause.GNSS_LOST)
    resumed = _entry(flight, Cause.GNSS_REGAINED)
    assert (resumed.source, resumed.dest) == (Mode.HOLD, Mode.MISSION)
    assert resumed.waypoint == held.waypoint
    assert resumed.time_ns / 1e9 == pytest.approx(18.0, abs=0.2)
    assert _causes(flight).count(Cause.WAYPOINT_REACHED) == 2
    assert Cause.MISSION_COMPLETE in _causes(flight)
    _assert_down(flight)
    assert _from_home(flight) < 0.5


@pytest.mark.parametrize(
    ("mission", "farthest", "highest"),
    [
        (Mission(waypoints=((60.0, 0.0, 10.0),), geofence_radius=30.0), 35.0, 12.0),
        (Mission(waypoints=((0.0, 0.0, 30.0),), geofence_ceiling=15.0), 3.0, 17.0),
    ],
    ids=["radius", "ceiling"],
)
def test_leaving_the_geofence_returns(mission, farthest, highest):
    flight = _flyer(_system(mission=mission), 56.0)(0)
    entry = _entry(flight, Cause.GEOFENCE)
    assert (entry.source, entry.dest) == (Mode.MISSION, Mode.RETURN)
    assert Cause.MISSION_COMPLETE not in _causes(flight)
    assert np.linalg.norm(flight["q"][:, :2], axis=1).max() < farthest
    assert flight["q"][:, 2].max() < highest
    _assert_down(flight)
    assert _from_home(flight) < 0.5


def test_a_mission_starts_on_the_ground():
    with pytest.raises(JaxterityError, match="q0"):
        _system(q0=[0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0])


def test_a_hold_shorter_than_a_fix_may_be_old_cannot_chatter():
    # lost and fixed would both be true between the two ages
    with pytest.raises(JaxterityError, match="gnss_hold_after"):
        Mission(gnss_hold_after=0.2)


def test_the_integrators_hold_nothing_while_the_vehicle_waits():
    system = _system(mission=Mission(start_time=60.0))
    result = jaxonomy.simulate(
        system.diagram,
        system.context(jax.random.PRNGKey(0)),
        (0.0, 3.0),
        options=SimulatorOptions(
            math_backend="jax",
            ode_solver_method="rk4",
            max_minor_step_size=1e-3,
            max_major_steps=3010,
        ),
    )
    for block in (system.velocity, system.rate):
        state = result.context[block.system_id].discrete_state
        np.testing.assert_array_equal(state[:3], np.zeros(3))


def test_a_system_without_a_mission_has_no_record():
    system = quadrotor_system(x500_airframe(), x500.propulsion(), x500.battery())
    assert system.manager is None
    with pytest.raises(JaxterityError, match="no mission"):
        system.transitions(system.context())


# -- gradients ------------------------------------------------------------------


class _Cost(LeafSystem):
    """Integral of the squared distance of the position from a target."""

    def __init__(self, target):
        super().__init__(name="cost")
        self.declare_input_port(name="q")
        self.declare_continuous_state(
            default_value=jnp.zeros(()),
            ode=lambda time, state, q: jnp.sum((q[:3] - jnp.asarray(target)) ** 2),
        )
        self.declare_continuous_state_output(name="cost")


def test_gradients_without_a_switch_match_finite_differences():
    """Forward-mode through propulsion, pack, wind, sensors and estimator, in
    one position gain and in the vehicle's mass, with no manager, no turbulence
    and no bound reached."""
    start = [0.0, 0.0, 10.0]
    target = np.add(start, [0.3, 0.2, 0.1])
    system = quadrotor_system(
        x500_airframe(),
        x500.propulsion(),
        x500.battery(),
        position_setpoint=target,
        q0=[*start, 1.0, 0.0, 0.0, 0.0],
        sensors=SensorSettings(),
        wind=[3.0, 1.0, 0.0],
    )
    builder = DiagramBuilder()
    inner = builder.add(system.diagram)
    cost = builder.add(_Cost(target))
    builder.connect(inner.output_ports[0], cost.input_ports[0])
    diagram = builder.build()
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        enable_autodiff=False,
    )
    duty = system.speed_controller.output_ports[0]

    # Contexts are built outside the traced function.
    base = seed_sensors(
        diagram.create_context(), system.navigation, jax.random.PRNGKey(0)
    )

    def run(gain, mass, **record):
        context = base
        # The accelerometer's truth divides by the mass too: both move.
        for block, name, value in (
            (system.position, "kp", jnp.array([gain, 0.95, 1.0])),
            (system.body, "x500.mass", mass),
            (system.navigation.truth, "mass", mass),
        ):
            sub = context[block.system_id].with_parameter(name, value)
            context = context.with_subcontext(block.system_id, sub)
        result = jaxonomy.simulate(
            diagram, context, (0.0, 1.0), options=options, **record
        )
        if record:
            return result.outputs
        return result.context[cost.system_id].continuous_state

    at = (0.95, float(system.airframe.mass))
    value = jax.jit(run)
    analytic = [float(g) for g in jax.jit(jax.jacfwd(run, argnums=(0, 1)))(*at)]
    h = 1e-5
    numeric = [
        float(value(at[0] + h, at[1]) - value(at[0] - h, at[1])) / (2 * h),
        float(value(at[0], at[1] + h) - value(at[0], at[1] - h)) / (2 * h),
    ]
    assert min(abs(g) for g in analytic) > 1e-3  # both matter
    np.testing.assert_allclose(
        analytic,
        numeric,
        rtol=tol.gradient_rtol("float64"),
        atol=tol.gradient_atol("float64"),
    )
    outputs = run(*at, recorded_signals={"duty": duty})
    assert 0.0 < np.asarray(outputs["duty"]).min()
    assert np.asarray(outputs["duty"]).max() < 1.0
