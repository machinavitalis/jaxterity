# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The flight manager, its conditions, guidance, ground and record.

Each block is driven on its own here; the flights are in
``test_mission_flight``.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy.library import Clock, SourceBlock

pytest.importorskip("mujoco")

from jaxterity.errors import JaxterityError  # noqa: E402
from jaxterity.flight.blocks import (  # noqa: E402
    RateController,
    VelocityController,
)
from jaxterity.flight.mission import (  # noqa: E402
    Arming,
    Cause,
    FlightEvents,
    GroundContact,
    Guidance,
    Mission,
    Mode,
    TransitionLog,
    flight_state_machine,
)

_CONDITIONS = (
    "go",
    "climbed",
    "reached",
    "last",
    "low",
    "lost",
    "fixed",
    "expired",
    "outside",
    "home",
    "landed",
)


def _scripted(schedule, t_end=1.0, capacity=64):
    """Run the manager on conditions that are true inside the given windows."""
    builder = jaxonomy.DiagramBuilder()
    manager = builder.add(flight_state_machine())
    log = builder.add(TransitionLog(capacity=capacity))
    clock = builder.add(Clock(name="clock"))
    inputs = {port.name: port for port in manager.input_ports}
    outputs = {port.name: port for port in manager.output_ports}
    for name in _CONDITIONS:
        windows = schedule.get(name, [])

        def value(t, windows=windows):
            out = jnp.asarray(False)
            for start, stop in windows:
                out = out | ((t >= start) & (t < stop))
            return out

        source = builder.add(SourceBlock(value, name=f"source_{name}"))
        builder.connect(source.output_ports[0], inputs[name])
    builder.connect(clock.output_ports[0], inputs["t"])
    for name, port in zip(("mode", "wp", "cause", "entered"), log.input_ports):
        builder.connect(outputs[name], port)
    diagram = builder.build()
    result = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, t_end),
        options=SimulatorOptions(math_backend="jax"),
    )
    return log.entries(result.context[log.system_id].discrete_state)


def _steps(entries):
    return [(e.source, e.dest, e.cause, e.waypoint) for e in entries]


#: A window that holds exactly one sample of the 50 Hz manager.
def _at(t):
    return [(t - 0.01, t + 0.01)]


_ALWAYS = [(0.0, 99.0)]
_START = {"go": _ALWAYS, "fixed": _ALWAYS}

M = Mode
C = Cause


def test_a_mission_runs_through_its_modes_in_order():
    entries = _scripted(
        {
            **_START,
            "climbed": [(0.09, 99.0)],
            "reached": _at(0.2) + _at(0.3) + _at(0.4),
            "last": [(0.35, 99.0)],
            "home": [(0.49, 99.0)],
            "landed": [(0.59, 99.0)],
        }
    )
    assert _steps(entries) == [
        (M.DISARMED, M.TAKEOFF, C.START, 0),
        (M.TAKEOFF, M.MISSION, C.HEIGHT_REACHED, 0),
        (M.MISSION, M.MISSION, C.WAYPOINT_REACHED, 1),
        (M.MISSION, M.MISSION, C.WAYPOINT_REACHED, 2),
        (M.MISSION, M.RETURN, C.MISSION_COMPLETE, 2),
        (M.RETURN, M.LAND, C.HOME_REACHED, 2),
        (M.LAND, M.DISARMED, C.TOUCHDOWN, 2),
    ]
    instants = [e.time_ns for e in entries]
    assert instants == sorted(instants)
    # Each instant is that of the sample that saw the condition.
    for instant, expected in zip(instants[1:], (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)):
        assert abs(instant - expected * 1e9) <= 0.02e9 + 1


def test_it_stays_down_after_landing():
    entries = _scripted(
        {
            **_START,
            "climbed": _ALWAYS,
            "reached": [(0.09, 99.0)],
            "last": _ALWAYS,
            "home": _ALWAYS,
            "landed": _ALWAYS,
        }
    )
    assert entries[-1].cause == C.TOUCHDOWN
    assert [e.cause for e in entries].count(C.START) == 1


@pytest.mark.parametrize("condition", ["low", "fixed"])
def test_it_does_not_take_off_without_a_fix_and_the_reserve(condition):
    schedule = dict(_START)
    schedule[condition] = _ALWAYS if condition == "low" else []
    assert _scripted(schedule, t_end=0.3) == []


@pytest.mark.parametrize(
    ("mode", "before"),
    [
        (M.TAKEOFF, {}),
        (M.MISSION, {"climbed": [(0.09, 0.12)]}),
        (
            M.RETURN,
            {
                "climbed": [(0.09, 0.12)],
                "reached": _at(0.16),
                "last": _ALWAYS,
            },
        ),
    ],
)
def test_a_lost_fix_holds_and_a_regained_one_resumes_the_same_mode(mode, before):
    entries = _scripted(
        {
            "go": _ALWAYS,
            "fixed": [(0.0, 0.25), (0.39, 99.0)],
            "lost": [(0.29, 0.32)],
            **before,
        }
    )
    assert _steps(entries)[-2:] == [
        (mode, M.HOLD, C.GNSS_LOST, 0),
        (M.HOLD, mode, C.GNSS_REGAINED, 0),
    ]


@pytest.mark.parametrize(
    ("conditions", "dest", "cause"),
    [
        (("lost", "low", "outside", "reached"), M.HOLD, C.GNSS_LOST),
        (("low", "outside", "reached"), M.RETURN, C.BATTERY_LOW),
        (("outside", "reached"), M.RETURN, C.GEOFENCE),
    ],
)
def test_the_failsafes_take_priority_over_the_mission(conditions, dest, cause):
    entries = _scripted(
        {
            **_START,
            "climbed": [(0.09, 0.12)],
            **{name: [(0.19, 0.22)] for name in conditions},
        },
        t_end=0.3,
    )
    assert _steps(entries)[2] == (M.MISSION, dest, cause, 0)


@pytest.mark.parametrize(
    ("conditions", "cause"),
    [
        (("low", "expired", "fixed"), C.BATTERY_LOW),
        (("expired", "fixed"), C.GNSS_TIMEOUT),
    ],
)
def test_a_hold_ends_in_a_landing(conditions, cause):
    entries = _scripted(
        {
            "go": _ALWAYS,
            "fixed": [(0.0, 0.05)] + [(0.29, 99.0) for c in conditions if c == "fixed"],
            "lost": [(0.19, 0.22)],
            **{name: [(0.29, 99.0)] for name in conditions if name != "fixed"},
        },
        t_end=0.4,
    )
    assert _steps(entries)[-1] == (M.HOLD, M.LAND, cause, 0)


def test_a_low_battery_in_take_off_lands():
    entries = _scripted({**_START, "low": [(0.09, 99.0)]}, t_end=0.3)
    assert _steps(entries)[-1] == (M.TAKEOFF, M.LAND, C.BATTERY_LOW, 0)


def test_a_log_that_overflows_says_so():
    with pytest.raises(JaxterityError, match="holds 2"):
        _scripted(
            {
                **_START,
                "climbed": [(0.09, 99.0)],
                "reached": _at(0.2) + _at(0.3),
            },
            t_end=0.4,
            capacity=2,
        )


# -- the conditions ---------------------------------------------------------


def _events(mission=Mission()):
    return FlightEvents(mission, home=(1.0, 2.0, 0.0), mass=2.0)


def _conditions(
    block,
    *,
    position=(1.0, 2.0, 0.0),
    thrust=19.62,
    vz=0.0,
    valid=1.0,
    soc=1.0,
    mode=M.MISSION,
    wp=0,
    t=1.0,
    lost_for=0.0,
    settled=0.0,
):
    params = {name: value.get() for name, value in block.dynamic_parameters.items()}

    class State:
        discrete_state = jnp.array([lost_for, settled])

    values = block._all(
        State,
        jnp.array([*position, 1.0, 0.0, 0.0, 0.0]),
        jnp.array([0.0, 0.0, vz, 0.0, 0.0, 0.0]),
        thrust,
        valid,
        soc,
        mode,
        wp,
        t,
        params,
    )
    return {name: bool(value) for name, value in zip(_CONDITIONS, values)}


def test_the_conditions_are_relative_to_home():
    block = _events()
    here = _conditions(block, position=(21.0, 2.0, 10.0))
    assert here["reached"] and here["climbed"] and not here["last"]
    assert not here["home"] and not here["outside"]
    assert not _conditions(block, position=(19.9, 2.0, 10.0))["reached"]
    assert _conditions(block, position=(1.5, 2.0, 10.0))["home"]
    assert _conditions(block, position=(62.0, 2.0, 10.0))["outside"]
    assert not _conditions(block, position=(60.0, 2.0, 10.0))["outside"]
    assert _conditions(block, position=(1.0, 2.0, 40.5))["outside"]
    assert _conditions(block, wp=2)["last"]
    assert not _conditions(block, position=(1.0, 2.0, 8.9))["climbed"]


def test_the_limits_are_where_the_mission_says():
    block = _events()
    assert _conditions(block, soc=0.299)["low"]
    assert not _conditions(block, soc=0.301)["low"]
    assert not _conditions(block, lost_for=0.9)["lost"]
    assert _conditions(block, lost_for=1.1)["lost"]
    assert not _conditions(block, lost_for=7.9)["expired"]
    assert _conditions(block, lost_for=8.1)["expired"]
    assert _conditions(block, lost_for=0.2)["fixed"]
    assert not _conditions(block, lost_for=0.4)["fixed"]
    assert not _conditions(block, t=0.4)["go"]
    assert _conditions(block, t=0.6)["go"]
    assert _conditions(block, settled=1.0)["landed"]
    assert not _conditions(block, settled=0.9)["landed"]


@pytest.mark.parametrize(
    ("inputs", "resting"),
    [
        ({}, True),
        ({"mode": M.MISSION}, False),
        ({"thrust": 0.81 * 2.0 * 9.81}, False),
        ({"vz": -0.3}, False),
    ],
)
def test_on_the_ground_is_low_thrust_and_no_climb_while_landing(inputs, resting):
    block = _events()
    values = dict(thrust=0.7 * 2.0 * 9.81, vz=0.1, mode=M.LAND)
    values.update(inputs)

    class State:
        discrete_state = jnp.array([0.5, 0.4])

    after = block._update(
        0.0,
        State,
        jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        jnp.array([0.0, 0.0, values["vz"], 0.0, 0.0, 0.0]),
        values["thrust"],
        0.0,
        1.0,
        values["mode"],
        0,
        1.0,
        mass=2.0,
    )
    assert float(after[0]) == pytest.approx(0.52)  # no fix: it grows
    assert float(after[1]) == pytest.approx(0.42 if resting else 0.0)


def test_a_fix_restarts_the_loss_timer():
    block = _events()

    class State:
        discrete_state = jnp.array([5.0, 0.0])

    q = jnp.array([0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0])
    after = block._update(
        0.0, State, q, jnp.zeros(6), 19.0, 1.0, 1.0, int(M.MISSION), 0, 1.0, mass=2.0
    )
    assert float(after[0]) == 0.0


# -- guidance, arming and the ground ----------------------------------------

_HOME = np.array([1.0, 2.0, 0.0])
_HERE = [5.0, 6.0, 7.0, 1.0, 0.0, 0.0, 0.0]


def _guide(
    block, mode, *, setpoint=_HOME, anchor=_HOME, before=None, wp=0, cause=C.NONE
):
    """One update of the guidance: the new setpoint and anchor."""
    params = {name: value.get() for name, value in block.dynamic_parameters.items()}
    before = mode if before is None else before

    class State:
        discrete_state = jnp.concatenate(
            [
                jnp.asarray(setpoint, dtype=float),
                jnp.asarray(anchor, dtype=float),
                jnp.array([float(before)]),
            ]
        )

    after = block._update(
        0.0, State, int(mode), wp, int(cause), jnp.asarray(_HERE), **params
    )
    return np.asarray(after[:3]), np.asarray(after[3:6])


@pytest.mark.parametrize(
    ("mode", "target"),
    [
        (M.TAKEOFF, _HOME + [0.0, 0.0, 10.0]),
        (M.MISSION, _HOME + [20.0, -15.0, 12.0]),
        (M.RETURN, _HOME + [0.0, 0.0, 10.0]),
    ],
)
def test_the_setpoint_travels_to_its_mode_target_and_stays(mode, target):
    block = Guidance(Mission(), _HOME)
    start = _HOME + [0.5, -0.5, 1.0]
    moved, _ = _guide(block, mode, setpoint=start, wp=1)
    step = moved - start
    way = target - start
    # At the mission's speeds, along the way, in one 20 ms sample.
    assert np.linalg.norm(step[:2]) <= 3.0 * 0.02 + 1e-9
    assert -1.0 * 0.02 - 1e-9 <= step[2] <= 1.5 * 0.02 + 1e-9
    if np.linalg.norm(way[:2]) > 0.1:
        assert np.linalg.norm(step[:2]) == pytest.approx(0.06)
        np.testing.assert_allclose(
            step[:2] / np.linalg.norm(step[:2]),
            way[:2] / np.linalg.norm(way[:2]),
        )
    # Arrived, it does not move.
    still, _ = _guide(block, mode, setpoint=target, wp=1)
    np.testing.assert_allclose(still, target, atol=1e-9)


def test_disarmed_the_setpoint_is_home():
    block = Guidance(Mission(), _HOME)
    setpoint, _ = _guide(block, M.DISARMED, setpoint=[9.0, 9.0, 9.0])
    np.testing.assert_allclose(setpoint, _HOME)


def test_a_hold_stays_where_the_vehicle_was():
    block = Guidance(Mission(), _HOME)
    setpoint, anchor = _guide(block, M.HOLD, before=M.MISSION)
    np.testing.assert_allclose(setpoint, _HERE[:3], atol=1e-9)
    np.testing.assert_allclose(anchor, _HERE[:3])
    # The anchor is taken once, on entry.
    setpoint, anchor = _guide(
        block, M.HOLD, setpoint=[4.0, 4.0, 4.0], anchor=[4.0, 4.0, 4.0]
    )
    np.testing.assert_allclose(anchor, [4.0, 4.0, 4.0])
    np.testing.assert_allclose(setpoint, [4.0, 4.0, 4.0], atol=1e-9)


def test_a_landing_comes_down_at_the_landing_speed():
    block = Guidance(Mission(), _HOME)
    # From a hold or a take-off: straight down from the vehicle.
    setpoint, _ = _guide(block, M.LAND, before=M.HOLD)
    np.testing.assert_allclose(setpoint, [5.0, 6.0, 7.0 - 0.7 * 0.02])
    # Having returned: the setpoint goes on from where it was, over home.
    setpoint, _ = _guide(
        block,
        M.LAND,
        setpoint=_HOME + [0.0, 0.0, 10.0],
        before=M.RETURN,
        cause=C.HOME_REACHED,
    )
    np.testing.assert_allclose(setpoint, _HOME + [0.0, 0.0, 10.0 - 0.7 * 0.02])
    bottom = _HOME - [0.0, 0.0, Guidance.UNDERSHOOT]
    setpoint, _ = _guide(block, M.LAND, setpoint=bottom, cause=C.HOME_REACHED)
    np.testing.assert_allclose(setpoint, bottom, atol=1e-9)


def test_disarmed_rotors_are_still_and_spool_up_after_arming():
    block = Arming(4, spool_time=0.5)
    command = jnp.array([500.0, 600.0, 700.0, 800.0])

    class State:
        def __init__(self, armed_for):
            self.discrete_state = jnp.array([armed_for])

    for armed_for, part in ((0.0, 0.0), (0.25, 0.5), (0.5, 1.0)):
        out = block._armed(
            0.0, State(armed_for), command, int(M.MISSION), spool_time=0.5
        )
        np.testing.assert_allclose(np.asarray(out), part * np.asarray(command))
    out = block._armed(0.0, State(0.5), command, int(M.DISARMED), spool_time=0.5)
    np.testing.assert_array_equal(np.asarray(out), np.zeros(4))
    grown = block._update(0.0, State(0.1), command, int(M.TAKEOFF), spool_time=0.5)
    assert float(grown[0]) == pytest.approx(0.12)
    reset = block._update(0.0, State(0.1), command, int(M.DISARMED), spool_time=0.5)
    assert float(reset[0]) == 0.0
    with pytest.raises(JaxterityError):
        Arming(4, spool_time=0.0)


def _ground_force(block, z, *, vz=0.0, vx=0.0, roll=0.0):
    params = {name: value.get() for name, value in block.dynamic_parameters.items()}
    q = jnp.array([0.0, 0.0, z, np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0])
    qd = jnp.array([vx, 0.0, vz, 0.0, 0.0, 0.0])
    return np.asarray(block._force(0.0, None, q, qd, **params))


def test_the_ground_carries_the_weight_levels_and_never_pulls():
    block = GroundContact(2.0, (0.02, 0.03, 0.04))
    np.testing.assert_allclose(_ground_force(block, 0.01), np.zeros(6))
    rest = _ground_force(block, -0.01)
    np.testing.assert_allclose(rest, [0, 0, 2.0 * 9.81, 0, 0, 0], atol=1e-9)
    # Leaving fast, the damper would pull: it does not.
    assert _ground_force(block, -0.001, vz=5.0)[2] == 0.0
    assert _ground_force(block, -0.01, vz=-0.5)[2] > rest[2]
    assert _ground_force(block, -0.01, vx=1.0)[0] < 0.0
    assert _ground_force(block, -0.01, roll=0.2)[3] < 0.0
    assert _ground_force(block, -0.01, roll=-0.2)[3] > 0.0


@pytest.mark.parametrize(
    "change",
    [
        {"waypoints": ()},
        {"waypoints": ((0.0, 0.0),)},
        {"waypoints": ((0.0, 0.0, 5.0),) * 17},
        {"cruise_speed": 0.0},
        {"cruise_acceleration": 0.0},
        {"battery_reserve": 1.0},
        {"gnss_hold_after": 9.0},
        {"gnss_hold_after": 0.1},
        {"geofence_radius": -1.0},
        {"waypoints": (20.0, 0.0, 10.0)},
        {"waypoints": ((np.nan, 0.0, 10.0),)},
        {"waypoints": ((0.0, np.inf, 10.0),)},
        {"waypoints": ((5.0, 0.0, -5.0),)},
        {"takeoff_height": np.inf},
        {"takeoff_height": 40.0},
        {"return_height": 41.0},
        {"cruise_speed": np.inf},
        {"start_time": np.nan},
        {"start_time": -1.0},
        {"gnss_land_after": np.inf},
    ],
)
def test_a_mission_out_of_range_is_refused(change):
    with pytest.raises(JaxterityError, match=next(iter(change))):
        dataclasses.replace(Mission(), **change)


def test_a_mission_without_a_fence_is_allowed():
    open_sky = Mission(geofence_radius=np.inf, geofence_ceiling=np.inf)
    assert open_sky.geofence_radius == np.inf


def test_every_port_of_the_manager_blocks_has_a_unit():
    home = np.zeros(3)
    mixed = {"q", "qd", "force"}  # more than one unit in one vector
    for block in (
        FlightEvents(Mission(), home, 2.0),
        Guidance(Mission(), home),
        Arming(4),
        GroundContact(2.0, (0.02, 0.03, 0.04)),
        TransitionLog(),
    ):
        for port in (*block.input_ports, *block.output_ports):
            if port.name not in mixed:
                assert port.units is not None, (block.name, port.name)
        for name, parameter in block.dynamic_parameters.items():
            assert parameter.units is not None, (block.name, name)


@pytest.mark.parametrize("controller", ["velocity", "rate"])
def test_a_held_integrator_stays_empty_until_released(controller):
    block = (
        VelocityController(2.0, reset_input=True)
        if controller == "velocity"
        else RateController((0.02, 0.03, 0.04), reset_input=True)
    )
    params = {name: value.get() for name, value in block.dynamic_parameters.items()}
    qd = jnp.array([1.0, -1.0, 0.5, 0.3, -0.2, 0.1])
    inputs = (jnp.zeros(3), qd) + ((0.0,) if controller == "velocity" else ())

    class State:
        discrete_state = jnp.ones(7)

    held = block._update(0.0, State, *inputs, True, **params)
    np.testing.assert_array_equal(held, np.zeros(7))
    State.discrete_state = held
    free = block._update(0.0, State, *inputs, False, **params)
    assert np.abs(np.asarray(free[:3])).max() > 0.0
    assert free[6] == 1.0
