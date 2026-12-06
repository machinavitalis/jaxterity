# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A lost command link and a terminated flight.

The manager's transitions are driven on their own first, then flown on the
X500. All on nominal values and illustrative mission numbers.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy.library import Clock, Constant, SourceBlock
from jaxonomy.simulation.types import ResultsMode, ResultsOptions

pytest.importorskip("mujoco")

from jaxterity.errors import JaxterityError  # noqa: E402
from jaxterity.flight import (  # noqa: E402
    Arming,
    Cause,
    FlightEvents,
    Guidance,
    LinkLossAction,
    Mission,
    Mode,
    SensorSettings,
    TransitionLog,
    Wind,
    flight_state_machine,
    quadrotor_system,
    x500_airframe,
)
from jaxterity.zoo import x500  # noqa: E402

M, C, L = Mode, Cause, LinkLossAction
_INF = float("inf")

# -- ports and numbers ----------------------------------------------------------

_EVENT_INPUTS = ["q", "qd", "thrust", "gnss_valid", "soc", "mode", "wp", "t"]
_CONDITIONS = [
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
]
_MANAGER_INPUTS = sorted(_CONDITIONS) + ["t"]


def _names(ports):
    return [port.name for port in ports]


@pytest.mark.parametrize(
    ("link", "terminate"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_the_new_ports_come_after_the_old_ones(link, terminate):
    flags = {"link_input": link, "terminate_input": terminate}
    events = FlightEvents(Mission(), np.zeros(3), 2.0, **flags)
    manager = flight_state_machine(**flags)
    assert (
        _names(events.input_ports)
        == _EVENT_INPUTS + ["link_valid"] * link + ["terminate"] * terminate
    )
    assert (
        _names(events.output_ports)
        == _CONDITIONS + ["terminate"] * terminate + ["uplink"] * link
    )
    assert (
        _names(manager.input_ports)
        == _MANAGER_INPUTS + ["terminate"] * terminate + ["uplink"] * link
    )
    assert _names(manager.output_ports) == ["cause", "entered", "mode", "wp", "out_4"]


def test_modes_causes_and_actions_keep_their_numbers():
    assert [(m.name, m.value) for m in Mode] == [
        ("DISARMED", 0),
        ("TAKEOFF", 1),
        ("MISSION", 2),
        ("HOLD", 3),
        ("RETURN", 4),
        ("LAND", 5),
        ("TERMINATED", 6),
    ]
    assert [c.value for c in Cause] == list(range(14))
    assert (Cause.TOUCHDOWN, Cause.LINK_LOST, Cause.TERMINATED) == (11, 12, 13)
    # PX4's NAV_DLL_ACT values.
    assert [(a.name, a.value) for a in L] == [
        ("NONE", 0),
        ("HOLD", 1),
        ("RETURN", 2),
        ("LAND", 3),
        ("TERMINATE", 5),
    ]
    mission = Mission()
    assert (mission.link_loss_after, mission.link_loss_action) == (10.0, L.NONE)
    assert [f.name for f in dataclasses.fields(Mission)][-3:] == [
        "geofence_ceiling",
        "link_loss_after",
        "link_loss_action",
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"link_loss_after": -1.0},
        {"link_loss_after": _INF},
        {"link_loss_action": 4},
        {"link_loss_action": 6},
        {"link_loss_action": "return"},
    ],
)
def test_a_link_setting_out_of_range_is_refused(change):
    with pytest.raises(JaxterityError, match=next(iter(change))):
        dataclasses.replace(Mission(), **change)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"link_dropouts": [(1.0, 2.0)], "mission": None}, "give a mission"),
        ({"terminate_at": 1.0, "mission": None}, "give a mission"),
        ({"link_dropouts": [(2.0, 2.0)]}, "link_dropouts"),
        ({"link_dropouts": [(-1.0, 2.0)]}, "link_dropouts"),
        ({"link_dropouts": (1.0, 2.0)}, "link_dropouts"),
        ({"terminate_at": -1.0}, "terminate_at"),
        ({"terminate_at": float("nan")}, "terminate_at"),
    ],
)
def test_a_script_out_of_range_is_refused(kwargs, match):
    with pytest.raises(JaxterityError, match=match):
        quadrotor_system(
            x500_airframe(),
            x500.propulsion(),
            x500.battery(),
            **{"mission": Mission(), **kwargs},
        )


# -- the manager on scripted conditions -----------------------------------------


def _manager(schedule, uplink=(), t_end=0.6):
    """Run the manager with each condition true inside its windows.

    ``uplink`` is ``(start, stop, action)`` triples.
    """
    builder = jaxonomy.DiagramBuilder()
    manager = builder.add(flight_state_machine(link_input=True, terminate_input=True))
    log = builder.add(TransitionLog())
    clock = builder.add(Clock(name="clock"))
    inputs = {port.name: port for port in manager.input_ports}
    outputs = {port.name: port for port in manager.output_ports}
    for name in [*_CONDITIONS, "terminate"]:
        windows = schedule.get(name, [])

        def value(t, windows=windows):
            out = jnp.asarray(False)
            for start, stop in windows:
                out = out | ((t >= start) & (t < stop))
            return out

        source = builder.add(SourceBlock(value, name=f"source_{name}"))
        builder.connect(source.output_ports[0], inputs[name])

    def code(t):
        out = jnp.asarray(0)
        for start, stop, action in uplink:
            out = jnp.where((t >= start) & (t < stop), int(action), out)
        return out

    source = builder.add(SourceBlock(code, name="source_uplink"))
    builder.connect(source.output_ports[0], inputs["uplink"])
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
    entries = log.entries(result.context[log.system_id].discrete_state)
    return [(e.source, e.dest, e.cause) for e in entries]


_ALWAYS = [(0.0, 99.0)]
_FROM = [(0.19, 99.0)]  # from the manager's sample at 0.2 s


def _before(mode):
    """Conditions that take the manager to ``mode`` before 0.2 s, once."""
    start = {"go": _ALWAYS, "fixed": _ALWAYS}
    climbed = {"climbed": [(0.05, 0.07)]}
    return {
        M.DISARMED: {"fixed": _ALWAYS},
        M.TAKEOFF: start,
        M.MISSION: {**start, **climbed},
        M.RETURN: {**start, **climbed, "reached": [(0.09, 0.11)], "last": _ALWAYS},
        M.LAND: {**start, "low": [(0.05, 0.07)]},
    }[mode]


@pytest.mark.parametrize(
    ("mode", "action", "also", "dest", "cause"),
    [
        (M.TAKEOFF, L.HOLD, (), M.HOLD, C.LINK_LOST),
        (M.TAKEOFF, L.RETURN, (), M.RETURN, C.LINK_LOST),
        (M.TAKEOFF, L.LAND, (), M.LAND, C.LINK_LOST),
        (M.TAKEOFF, L.TERMINATE, (), M.TERMINATED, C.LINK_LOST),
        (M.TAKEOFF, L.RETURN, ("low",), M.LAND, C.BATTERY_LOW),
        (M.TAKEOFF, L.LAND, ("lost",), M.HOLD, C.GNSS_LOST),
        (M.TAKEOFF, L.HOLD, ("climbed",), M.HOLD, C.LINK_LOST),
        (M.MISSION, L.HOLD, (), M.HOLD, C.LINK_LOST),
        (M.MISSION, L.RETURN, (), M.RETURN, C.LINK_LOST),
        (M.MISSION, L.LAND, (), M.LAND, C.LINK_LOST),
        (M.MISSION, L.TERMINATE, (), M.TERMINATED, C.LINK_LOST),
        (M.MISSION, L.LAND, ("low",), M.LAND, C.LINK_LOST),
        (M.MISSION, L.RETURN, ("low",), M.RETURN, C.BATTERY_LOW),
        (M.MISSION, L.HOLD, ("low",), M.RETURN, C.BATTERY_LOW),
        (M.MISSION, L.RETURN, ("outside",), M.RETURN, C.LINK_LOST),
        (M.MISSION, L.HOLD, ("outside",), M.RETURN, C.GEOFENCE),
        (M.MISSION, L.RETURN, ("lost",), M.HOLD, C.GNSS_LOST),
        (M.MISSION, L.HOLD, ("reached",), M.HOLD, C.LINK_LOST),
        (M.MISSION, L.TERMINATE, ("lost", "low"), M.TERMINATED, C.LINK_LOST),
        (M.RETURN, L.LAND, (), M.LAND, C.LINK_LOST),
        (M.RETURN, L.TERMINATE, (), M.TERMINATED, C.LINK_LOST),
    ],
)
def test_what_a_link_loss_does_in_flight(mode, action, also, dest, cause):
    schedule = {**_before(mode), **{name: _FROM for name in also}}
    steps = _manager(schedule, [(0.19, 99.0, action)], t_end=0.26)
    # The first change after those that led to ``mode``.
    assert steps[len(_manager(_before(mode)))] == (mode, dest, cause)


@pytest.mark.parametrize(
    ("mode", "action"),
    [
        (M.DISARMED, L.TERMINATE),
        (M.RETURN, L.RETURN),
        (M.RETURN, L.HOLD),
        (M.LAND, L.HOLD),
        (M.LAND, L.RETURN),
        (M.LAND, L.LAND),
        (M.LAND, L.TERMINATE),
    ],
)
def test_a_link_loss_that_does_nothing(mode, action):
    without = _manager(_before(mode))
    assert _manager(_before(mode), [(0.19, 99.0, action)]) == without
    assert (without[-1][1] if without else M.DISARMED) == mode


@pytest.mark.parametrize(
    "mode", [M.DISARMED, M.TAKEOFF, M.MISSION, M.RETURN, M.LAND], ids=lambda m: m.name
)
def test_termination_leaves_every_mode_for_good(mode):
    # A pulse, and then everything that could start or move a flight.
    schedule = {**_before(mode), "terminate": [(0.19, 0.22)]}
    for name in ("go", "climbed", "reached", "last", "home", "landed", "low"):
        schedule[name] = schedule.get(name, []) + [(0.29, 99.0)]
    steps = _manager(schedule, [(0.29, 99.0, L.LAND)])
    assert steps[-1] == (mode, M.TERMINATED, C.TERMINATED)
    assert [s[2] for s in steps].count(C.TERMINATED) == 1


def test_termination_comes_before_everything():
    schedule = {**_before(M.MISSION), "terminate": _FROM, "lost": _FROM, "low": _FROM}
    steps = _manager(schedule, [(0.19, 99.0, L.TERMINATE)], t_end=0.26)
    assert steps[-1] == (M.MISSION, M.TERMINATED, C.TERMINATED)


def _gnss_hold(**more):
    """In the mission, no fix from 0.2 to 0.3 s, then a fix again."""
    return {
        **_before(M.MISSION),
        "fixed": [(0.0, 0.15), (0.29, 99.0)],
        "lost": [(0.19, 0.22)],
        **more,
    }


@pytest.mark.parametrize(
    ("action", "after"),
    [
        (L.RETURN, [(M.HOLD, M.MISSION), (M.MISSION, M.RETURN)]),
        (L.HOLD, [(M.HOLD, M.MISSION), (M.MISSION, M.HOLD)]),
    ],
)
def test_a_link_return_or_hold_waits_for_a_fix(action, after):
    steps = _manager(_gnss_hold(), [(0.23, 99.0, action)])
    assert [(source, dest) for source, dest, _ in steps[-2:]] == after
    assert [cause for *_, cause in steps[-2:]] == [C.GNSS_REGAINED, C.LINK_LOST]


@pytest.mark.parametrize(
    ("action", "dest"), [(L.LAND, M.LAND), (L.TERMINATE, M.TERMINATED)]
)
def test_a_link_landing_or_termination_does_not_wait_for_a_fix(action, dest):
    steps = _manager(_gnss_hold(), [(0.23, 99.0, action)])
    assert steps[-1] == (M.HOLD, dest, C.LINK_LOST)


def test_a_gnss_hold_can_be_terminated():
    steps = _manager(_gnss_hold(terminate=[(0.23, 0.25)]))
    assert steps[-1] == (M.HOLD, M.TERMINATED, C.TERMINATED)


@pytest.mark.parametrize(
    ("condition", "cause"),
    [("low", C.BATTERY_LOW), ("expired", C.GNSS_TIMEOUT)],
)
def test_a_link_hold_ends_only_in_a_landing(condition, cause):
    # The link is back from 0.3 s, and a fix is there throughout.
    lost = [(0.19, 0.3, L.HOLD)]
    held = [(M.MISSION, M.HOLD, C.LINK_LOST)]
    assert _manager(_before(M.MISSION), lost)[-1:] == held
    steps = _manager({**_before(M.MISSION), condition: [(0.39, 99.0)]}, lost)
    assert steps[-2:] == [*held, (M.HOLD, M.LAND, cause)]


def test_a_link_hold_can_be_terminated():
    schedule = {**_before(M.MISSION), "terminate": [(0.29, 0.31)]}
    steps = _manager(schedule, [(0.19, 99.0, L.HOLD)])
    assert steps[-1] == (M.HOLD, M.TERMINATED, C.TERMINATED)


# -- the blocks -----------------------------------------------------------------


def _outputs(block, *, link_lost_for, link_valid=1.0, t=1.0, **params):
    class State:
        discrete_state = jnp.array([0.0, 0.0, link_lost_for])

    values = {name: p.get() for name, p in block.dynamic_parameters.items()}
    values.update(params)
    inputs = (
        jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        jnp.zeros(6),
        0.0,
        1.0,
        1.0,
        M.DISARMED,
        0,
        t,
    )
    go = block._condition(0)(0.0, State, *inputs, link_valid, **values)
    uplink = block._uplink(0.0, State, *inputs, link_valid, **values)
    state = block._update(0.0, State, *inputs, link_valid, **values)
    return bool(go), int(uplink), float(state[2])


def test_the_link_is_acted_on_only_when_lost_for_long_enough():
    mission = Mission(link_loss_after=2.0, link_loss_action=L.RETURN)
    block = FlightEvents(mission, np.zeros(3), 2.0, link_input=True)
    assert _outputs(block, link_lost_for=1.9)[1] == 0
    assert _outputs(block, link_lost_for=2.1)[1] == L.RETURN
    assert _outputs(block, link_lost_for=2.1, link_loss_action=3)[1] == L.LAND
    assert _outputs(block, link_lost_for=2.1, link_loss_after=3.0)[1] == 0
    # The timer runs without the link and starts again with it.
    assert _outputs(block, link_lost_for=1.0, link_valid=0.0)[2] == pytest.approx(1.02)
    assert _outputs(block, link_lost_for=1.0, link_valid=1.0)[2] == 0.0


def test_it_does_not_arm_without_a_link_it_would_act_on():
    mission = Mission(link_loss_action=L.LAND)
    block = FlightEvents(mission, np.zeros(3), 2.0, link_input=True)
    assert _outputs(block, link_lost_for=0.0, link_valid=1.0)[0]
    assert not _outputs(block, link_lost_for=0.0, link_valid=0.0)[0]
    assert not _outputs(block, link_lost_for=0.0, t=0.1)[0]  # before start_time
    assert _outputs(block, link_lost_for=0.0, link_valid=0.0, link_loss_action=0)[0]


def test_terminated_rotors_are_stopped_at_once():
    block = Arming(4)
    command = jnp.array([500.0, 600.0, 700.0, 800.0])

    class State:
        discrete_state = jnp.array([0.5])

    out = block._armed(0.0, State, command, int(M.TERMINATED), spool_time=0.5)
    np.testing.assert_array_equal(np.asarray(out), np.zeros(4))
    after = block._update(0.0, State, command, int(M.TERMINATED), spool_time=0.5)
    assert float(after[0]) == 0.0


def test_the_setpoint_of_a_terminated_flight_is_where_it_ended():
    block = Guidance(Mission(), np.zeros(3))
    params = {name: value.get() for name, value in block.dynamic_parameters.items()}

    class State:
        discrete_state = jnp.concatenate([jnp.zeros(6), jnp.array([2.0])])

    q = jnp.array([7.0, -3.0, 9.0, 1.0, 0.0, 0.0, 0.0])
    after = block._update(
        0.0, State, int(M.TERMINATED), 0, int(C.TERMINATED), q, **params
    )
    np.testing.assert_allclose(np.asarray(after[:3]), [7.0, -3.0, 9.0], atol=1e-12)


def test_the_public_blocks_can_be_wired_by_hand():
    """A link and a termination from the caller's own signals."""
    flags = {"link_input": True, "terminate_input": True}
    mission = Mission(link_loss_after=0.1, link_loss_action=L.RETURN)
    builder = jaxonomy.DiagramBuilder()
    events = builder.add(FlightEvents(mission, np.zeros(3), 2.0, **flags))
    manager = builder.add(flight_state_machine(**flags))
    log = builder.add(TransitionLog())
    clock = builder.add(Clock(name="clock"))
    out = {port.name: port for port in manager.output_ports}
    into = {port.name: port for port in manager.input_ports}
    read = {port.name: port for port in events.input_ports}
    for name, value in (
        ("q", jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])),
        ("qd", jnp.zeros(6)),
        ("thrust", 19.62),
        ("gnss_valid", 1.0),
        ("soc", 1.0),
    ):
        source = builder.add(Constant(value, name=f"constant_{name}"))
        builder.connect(source.output_ports[0], read[name])
    link = builder.add(SourceBlock(lambda t: jnp.where(t < 1.0, 1.0, 0.0), name="link"))
    end = builder.add(SourceBlock(lambda t: t >= 1.5, name="end"))
    builder.connect(link.output_ports[0], read["link_valid"])
    builder.connect(end.output_ports[0], read["terminate"])
    for name, source in (("mode", out["mode"]), ("wp", out["wp"])):
        builder.connect(source, read[name])
    builder.connect(clock.output_ports[0], read["t"])
    builder.connect(clock.output_ports[0], into["t"])
    for port in events.output_ports:
        builder.connect(port, into[port.name])
    for name, port in zip(("mode", "wp", "cause", "entered"), log.input_ports):
        builder.connect(out[name], port)
    diagram = builder.build()
    result = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 2.0),
        options=SimulatorOptions(math_backend="jax"),
    )
    entries = log.entries(result.context[log.system_id].discrete_state)
    assert [(e.dest, e.cause) for e in entries] == [
        (M.TAKEOFF, C.START),
        (M.RETURN, C.LINK_LOST),
        (M.LAND, C.HOME_REACHED),  # it is at home already
        (M.TERMINATED, C.TERMINATED),
    ]
    assert entries[1].time_ns / 1e9 == pytest.approx(1.1, abs=0.05)
    assert entries[3].time_ns / 1e9 == pytest.approx(1.5, abs=0.03)


# -- flights --------------------------------------------------------------------

#: Spacing of the recorded samples, s.
_DT = 0.0025
#: A dropout window no flight reaches.
_NEVER = (1e9, 2e9)


class _Flights:
    """One compiled flight of a system with a link and a termination.

    The times and the action are parameters of a context, so one build serves
    every case.
    """

    def __init__(self, t_end, **kwargs):
        kwargs = {
            "mission": Mission(link_loss_after=1.0),
            "sensors": SensorSettings(),
            "wind": Wind(5.0, from_direction=np.pi / 4),
            **kwargs,
        }
        system = quadrotor_system(
            x500_airframe(),
            x500.propulsion(),
            x500.battery(),
            link_dropouts=[_NEVER],
            terminate_at=_INF,
            **kwargs,
        )
        manager = {port.name: port for port in system.manager.output_ports}
        signals = {
            "q": system.body.output_ports[0],
            "qd": system.body.output_ports[1],
            "mode": manager["mode"],
            "duty": system.speed_controller.output_ports[0],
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

        self.system, self._run = system, run

    def __call__(self, *, action=L.NONE, lost=_NEVER, terminate_at=_INF, seed=0):
        system = self.system
        context = system.context(jax.random.PRNGKey(seed))
        for block, name, value in (
            (system.events, "link_loss_action", jnp.asarray(int(action))),
            (system.commands, "link_dropouts", jnp.asarray([lost], dtype=float)),
            (system.commands, "terminate_at", jnp.asarray(terminate_at, dtype=float)),
        ):
            sub = context[block.system_id].with_parameter(name, value)
            context = context.with_subcontext(block.system_id, sub)
        time, out, record = self._run(context)
        time = np.asarray(time)
        kept = np.isfinite(time)
        flight = {name: np.asarray(value)[kept] for name, value in out.items()}
        flight["t"] = time[kept]
        flight["record"] = system.log.entries(np.asarray(record))
        return flight


@pytest.fixture(scope="module")
def flights():
    return _Flights(52.0)


@pytest.fixture(scope="module")
def nominal(flights):
    return flights()


def _entry(flight, cause):
    (found,) = [e for e in flight["record"] if e.cause == cause]
    return found


def _position(flight, seconds):
    index = min(np.searchsorted(flight["t"], seconds), flight["t"].size - 1)
    return flight["q"][index, :3]


def _assert_landed(flight, near, within):
    assert flight["record"][-1].cause == C.TOUCHDOWN
    assert flight["mode"][-1] == M.DISARMED
    assert abs(flight["q"][-1, 2]) < 0.05
    assert np.linalg.norm(flight["qd"][-1]) < 0.05
    assert np.linalg.norm(flight["q"][-1, :2] - np.asarray(near)[:2]) < within


#: Phase of the nominal mission: instant the link goes, mode it goes in.
_PHASES = {"take-off": (3.0, M.TAKEOFF), "out": (15.0, M.MISSION)}
_PHASES["back"] = (29.0, M.RETURN)


@pytest.mark.parametrize("phase", list(_PHASES))
def test_a_link_lost_in_flight_lands_where_it_is(flights, phase):
    start, mode = _PHASES[phase]
    flight = flights(action=L.LAND, lost=(start, _INF))
    entry = _entry(flight, C.LINK_LOST)
    assert (entry.source, entry.dest) == (mode, M.LAND)
    acted = entry.time_ns / 1e9
    assert acted == pytest.approx(start + 1.0, abs=0.05)
    # It stops from up to cruise speed and comes down there.
    _assert_landed(flight, _position(flight, acted), 1.0)


@pytest.mark.parametrize("phase", ["take-off", "out"])
def test_a_link_lost_in_flight_returns_home(flights, phase):
    start, mode = _PHASES[phase]
    flight = flights(action=L.RETURN, lost=(start, _INF))
    entry = _entry(flight, C.LINK_LOST)
    assert (entry.source, entry.dest) == (mode, M.RETURN)
    assert entry.time_ns / 1e9 == pytest.approx(start + 1.0, abs=0.05)
    assert C.MISSION_COMPLETE not in [e.cause for e in flight["record"]]
    _assert_landed(flight, (0.0, 0.0), 0.5)


@pytest.mark.parametrize("action", [L.RETURN, L.HOLD])
def test_a_link_lost_on_the_way_back_changes_nothing(flights, nominal, action):
    flight = flights(action=action, lost=(_PHASES["back"][0], _INF))
    assert flight["record"] == nominal["record"]
    np.testing.assert_array_equal(flight["q"], nominal["q"])


@pytest.mark.parametrize("action", [L.HOLD, L.RETURN, L.LAND, L.TERMINATE])
def test_a_link_back_inside_the_timeout_changes_nothing(flights, nominal, action):
    flight = flights(action=action, lost=(15.0, 15.9))
    assert flight["record"] == nominal["record"]
    np.testing.assert_array_equal(flight["q"], nominal["q"])


def test_with_no_action_a_lost_link_changes_nothing(flights, nominal):
    flight = flights(lost=(0.0, _INF))
    np.testing.assert_array_equal(flight["q"], nominal["q"])


def test_a_link_hold_goes_on_after_the_link_returns(flights):
    flight = flights(action=L.HOLD, lost=(15.0, 18.0))
    entry = flight["record"][-1]
    assert (entry.source, entry.dest, entry.cause) == (
        M.MISSION,
        M.HOLD,
        C.LINK_LOST,
    )
    assert entry.time_ns / 1e9 == pytest.approx(16.0, abs=0.05)
    assert flight["mode"][-1] == M.HOLD
    held = _position(flight, entry.time_ns / 1e9)
    late = flight["q"][flight["t"] > 25.0, :3]
    assert np.linalg.norm(late - held, axis=1).max() < 1.0


def test_without_the_link_it_does_not_take_off(flights):
    flight = flights(action=L.LAND, lost=(0.0, _INF))
    assert flight["record"] == []
    assert flight["q"][:, 2].max() <= 0.0
    # Back a moment later, it goes.
    flight = flights(action=L.LAND, lost=(0.0, 1.0))
    assert flight["record"][0].cause == C.START
    assert flight["record"][0].time_ns / 1e9 == pytest.approx(1.0, abs=0.05)


@pytest.fixture(scope="module")
def through_gnss_loss():
    """No fix from 15 to 21 s."""
    return _Flights(48.0, sensors=SensorSettings(gnss_dropouts=[(15.0, 21.0)]))


def test_a_link_lost_while_holding_returns_once_there_is_a_fix(through_gnss_loss):
    flight = through_gnss_loss(action=L.RETURN, lost=(17.0, _INF))
    causes = [e.cause for e in flight["record"]]
    assert causes[3:6] == [C.GNSS_LOST, C.GNSS_REGAINED, C.LINK_LOST]
    entry = _entry(flight, C.LINK_LOST)
    assert (entry.source, entry.dest) == (M.MISSION, M.RETURN)
    assert entry.time_ns / 1e9 == pytest.approx(21.0, abs=0.2)
    _assert_landed(flight, (0.0, 0.0), 0.5)


def test_a_link_lost_while_holding_lands_there(through_gnss_loss):
    flight = through_gnss_loss(action=L.LAND, lost=(17.0, _INF))
    entry = _entry(flight, C.LINK_LOST)
    assert (entry.source, entry.dest) == (M.HOLD, M.LAND)
    assert entry.time_ns / 1e9 == pytest.approx(18.0, abs=0.05)
    assert C.GNSS_REGAINED not in [e.cause for e in flight["record"]]
    _assert_landed(flight, _position(flight, 18.0), 2.0)


# -- termination in flight ------------------------------------------------------


def _fall(flight, at):
    """Height and speed at ``at``, and the way on to first touching the ground."""
    index = np.searchsorted(flight["t"], at)
    q, qd = flight["q"][index], flight["qd"][index]
    down = index + np.argmax(flight["q"][index:, 2] <= 0.0)
    distance = np.linalg.norm(flight["q"][down, :2] - q[:2])
    return q[2], np.linalg.norm(qd[:2]), distance, flight["t"][down] - at


def _assert_ended(flight, at):
    """The rotors stop at once, for good, and the vehicle ends at rest."""
    after = flight["t"] >= at + 0.002
    np.testing.assert_array_equal(flight["duty"][after], 0.0)
    assert np.all(flight["mode"][after] == M.TERMINATED)
    assert flight["record"][-1].dest == M.TERMINATED
    assert abs(flight["q"][-1, 2]) < 0.05
    assert np.linalg.norm(flight["qd"][-1]) < 0.05


_STILL_AIR = {"sensors": None, "wind": (0.0, 0.0, 0.0)}


@pytest.fixture(scope="module", params=[(10.0, 3.0), (30.0, 6.0)], ids=["10m", "30m"])
def cruising(request):
    """Straight and level in still air, on the true state."""
    height, speed = request.param
    mission = Mission(
        waypoints=((80.0, 0.0, height),),
        takeoff_height=height,
        return_height=height,
        cruise_speed=speed,
        geofence_radius=np.inf,
        link_loss_after=1.0,
    )
    at = {10.0: 15.0, 30.0: 27.0}[height]
    return _Flights(at + 6.0, mission=mission, **_STILL_AIR), height, speed, at


@pytest.mark.parametrize("offset", [0.0, 0.005], ids=["on-a-sample", "between"])
def test_a_termination_in_cruise_falls_like_a_thrown_body(cruising, offset):
    flights, height, speed, at = cruising
    at += offset
    flight = flights(terminate_at=at)
    entry = _entry(flight, C.TERMINATED)
    assert (entry.source, entry.dest) == (M.MISSION, M.TERMINATED)
    acted = entry.time_ns / 1e9
    assert at - 1e-6 <= acted <= at + 0.02 + 1e-6
    h, v, distance, took = _fall(flight, at)
    assert h == pytest.approx(height, abs=0.1)
    assert v == pytest.approx(speed, abs=0.1)
    # Drag-free: speed x sqrt(2 h / g). Over that by no more than one sample of
    # the manager and 0.1 m while the propellers brake.
    drag_free = v * np.sqrt(2.0 * h / 9.81)
    assert 0.98 * drag_free < distance < drag_free + 0.02 * v + 0.1
    assert took == pytest.approx(np.sqrt(2.0 * h / 9.81), abs=0.1)
    _assert_ended(flight, acted)
    # Never armed again, with every start condition still true.
    assert [e.cause for e in flight["record"]].count(C.START) == 1


def test_a_link_loss_can_terminate(cruising):
    flights, height, speed, at = cruising
    flight = flights(action=L.TERMINATE, lost=(at - 1.0, _INF))
    entry = _entry(flight, C.LINK_LOST)
    assert (entry.source, entry.dest) == (M.MISSION, M.TERMINATED)
    acted = entry.time_ns / 1e9
    assert acted == pytest.approx(at, abs=0.05)
    h, v, distance, _ = _fall(flight, acted)
    assert distance < v * np.sqrt(2.0 * h / 9.81) + 0.02 * v + 0.1
    _assert_ended(flight, acted)


def test_a_termination_on_the_ground_is_harmless(flights):
    # Before start_time: the same vehicle waits, terminated or not.
    ended = flights(terminate_at=0.2)
    assert [(e.source, e.dest, e.cause) for e in ended["record"]] == [
        (M.DISARMED, M.TERMINATED, C.TERMINATED)
    ]
    np.testing.assert_array_equal(ended["duty"], 0.0)
    assert np.abs(ended["q"][:, 2]).max() < 0.02
    assert np.linalg.norm(ended["q"][:, :2], axis=1).max() < 1e-6
    assert np.linalg.norm(ended["qd"][-1]) < 1e-3


def test_a_termination_after_landing_is_harmless(flights, nominal):
    flight = flights(terminate_at=51.0)
    assert flight["record"][:-1] == nominal["record"]
    assert flight["record"][-1].source == M.DISARMED
    np.testing.assert_allclose(flight["q"], nominal["q"], atol=1e-9)


def test_termination_times_can_be_vmapped(cruising):
    flights, height, speed, at = cruising
    system = flights.system
    options = SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=int((at + 6.0) * 1000) + 10,
    )

    def run(context):
        result = jaxonomy.simulate(
            system.diagram,
            context,
            (0.0, at + 6.0),
            options=options,
            postprocess=False,
        )
        return result.context[system.body.system_id].continuous_state[:3]

    contexts = []
    for when in (at - 1.0, at):
        context = system.context()
        sub = context[system.commands.system_id].with_parameter(
            "terminate_at", jnp.asarray(when)
        )
        contexts.append(context.with_subcontext(system.commands.system_id, sub))
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *contexts)
    ends = np.asarray(jax.jit(jax.vmap(run))(stacked))
    # One second of cruise further along, and both on the ground.
    assert ends[1, 0] - ends[0, 0] == pytest.approx(speed, abs=0.2)
    assert np.abs(ends[:, 2]).max() < 0.05
