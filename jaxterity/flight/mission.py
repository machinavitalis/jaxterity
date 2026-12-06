# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A flight manager: take off, fly waypoints, return, land, and the failsafes.

A Jaxonomy ``StateMachine`` at 50 Hz decides the mode; :class:`FlightEvents`
turns the estimate, the battery and the GNSS flag into the conditions it reads;
:class:`Guidance` turns the mode into a moving position setpoint;
:class:`Arming` stops the rotors while disarmed and spools them up after;
:class:`GroundContact` is the ground; :class:`TransitionLog` keeps every change
with its instant and cause. :func:`~jaxterity.flight.quadrotor_system` wires
them in when given a :class:`Mission`.

Modes (:class:`Mode`) and what leaves each, in order of priority. "Link" is
the action of a command link lost for long enough (below); a flight terminated
goes to *terminated* from every mode, before anything else:

===========  ===============================================================
disarmed     start time reached, with a fix and the battery above reserve
             (and, with a link action set, the link present) → take-off
             (once: after landing it stays down)
take-off     link terminate → terminated; GNSS lost → hold; battery below
             reserve → land; link land → land; link return → return; link
             hold → link hold; height reached → mission
mission      link terminate → terminated; GNSS lost → hold; link land →
             land; battery below reserve → return; link return → return;
             outside the geofence → return; link hold → link hold; last
             waypoint reached → return; waypoint reached → the next one
hold         link terminate → terminated; battery below reserve → land;
             link land → land; GNSS still lost → land; GNSS back → the mode
             it left
link hold    battery below reserve → land; GNSS lost for
             ``gnss_land_after`` → land
return       link terminate → terminated; GNSS lost → hold; link land →
             land; above home → land
land         on the ground → disarmed
terminated   nothing: it is never left
===========  ===============================================================

*Hold* and *link hold* are both :attr:`Mode.HOLD`; the record's cause tells
them apart (:attr:`Cause.GNSS_LOST`, :attr:`Cause.LINK_LOST`).

Command link
------------
The link follows PX4's data-link-loss failsafe. ``Mission.link_loss_after`` is
the time without the link before acting (PX4's ``COM_DL_LOSS_T``, 10 s) and
``Mission.link_loss_action`` what is then done (:class:`LinkLossAction`, with
the values of PX4's ``NAV_DLL_ACT``; none by default). As in PX4:

* the action taken is not undone when the link comes back (a return goes on, a
  landing goes on, a link hold goes on until the battery or GNSS conditions end
  it); a link back inside ``link_loss_after`` changes nothing;
* the link is not looked at while landing or disarmed, but with an action set
  the vehicle does not take off without it;
* between the battery's action and the link's, the more severe is taken: a
  link landing comes before the battery's return, which comes before a link
  return or hold.

A link return or hold needs a position, so one that falls due while holding for
a GNSS fix waits for the fix (PX4 would land instead of returning without
one); a landing or termination does not wait. PX4's delay in hold before a
failsafe acts (``COM_FAIL_ACT_T``), its disarm action, its per-mode exceptions
and an operator taking over are not modelled.

Termination
-----------
Once the manager sees the command (at its next sample), :class:`Arming`
commands every rotor to zero, with no ramp, and the mode is never left: the
vehicle falls under whatever dynamics it has until the ground catches it, and
does not arm again.

Both are opt-in: ``link_input`` and ``terminate_input`` of
:class:`FlightEvents` and :func:`flight_state_machine` add the ports. With no
link wired the link is present for ever.

"On the ground" is what the vehicle can tell: the commanded thrust under 80 % of
its weight while it barely moves vertically, for a second.

The conditions read the estimated state, except the battery's state of charge,
which is read exactly, as from a perfect battery monitor. A fix counts as
present while the last one is under 0.3 s old.

Not modelled: an operator, the radio itself (range, latency, what is sent over
it; the link is a flag), terrain and obstacles, a rally point, a motor or
sensor failure, a parachute, a landing-site check, and any regulatory
requirement.

Frame
-----
world (x north, y west, z up); ground is ``z = 0``, where a mission starts.

Units
-----
m, m/s, s, state of charge in ``[0, 1]``.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jaxonomy import StateMachineBuilder
from jaxonomy.framework.dependency_graph import DependencyTicket
from jaxonomy.framework.leaf_system import LeafSystem

from ..errors import JaxterityError
from ..robot._rotation import quat_to_matrix
from ._units import declare_units

#: Standard gravity [m/s²] of the default MJX model.
_G = 9.81
#: Rate of the manager, guidance and log, Hz.
_RATE_HZ = 50.0
#: Longest a held fix may be old and still count as a fix, s.
_FRESH = 0.3


class Mode(enum.IntEnum):
    """The flight manager's modes."""

    DISARMED = 0
    TAKEOFF = 1
    MISSION = 2
    HOLD = 3
    RETURN = 4
    LAND = 5
    TERMINATED = 6


class Cause(enum.IntEnum):
    """Why the manager changed mode or waypoint."""

    NONE = 0
    START = 1
    HEIGHT_REACHED = 2
    WAYPOINT_REACHED = 3
    MISSION_COMPLETE = 4
    BATTERY_LOW = 5
    GNSS_LOST = 6
    GNSS_REGAINED = 7
    GNSS_TIMEOUT = 8
    GEOFENCE = 9
    HOME_REACHED = 10
    TOUCHDOWN = 11
    LINK_LOST = 12
    TERMINATED = 13


class LinkLossAction(enum.IntEnum):
    """What a lost command link makes the manager do.

    The values are those of PX4's ``NAV_DLL_ACT``; its 6 (disarm) is not
    offered.

    Frame
    -----
    n/a.

    Units
    -----
    n/a.
    """

    NONE = 0
    HOLD = 1
    RETURN = 2
    LAND = 3
    TERMINATE = 5


@dataclasses.dataclass(frozen=True)
class Mission:
    """What a flight is to do, and when to give it up.

    The defaults are illustrative, not a product's or an operator's.

    Args
    ----
    waypoints : sequence of ``(x, y, z)``
        World positions relative to home, m, flown in order.
    takeoff_height : float
        Height above home climbed to before the first waypoint, m.
    return_height : float
        Height above home flown back at, m.
    cruise_speed, climb_speed, descent_speed : float
        Bounds on the horizontal, upward and downward speed, m/s.
    landing_speed : float
        Rate the setpoint descends in a landing, m/s.
    cruise_acceleration : float
        Bound on the horizontal acceleration asked for, m/s² (PX4's
        ``MPC_ACC_HOR``, below the loop's own limit so that a turn at a waypoint
        stays inside the rotors' range).
    acceptance_radius : float
        How close counts as reached, m.
    start_time : float
        When the manager arms and takes off, s.
    battery_reserve : float
        State of charge below which the flight is given up.
    gnss_hold_after : float
        Time without a fix before holding, s; at least 0.3, the age up to which
        a held fix still counts.
    gnss_land_after : float
        Time without a fix before landing, s.
    geofence_radius : float
        Horizontal distance from home beyond which to return, m; ``inf`` for
        none. Acted on while flying the waypoints.
    geofence_ceiling : float
        Height above home beyond which to return, m; ``inf`` for none. Acted on
        while flying the waypoints; the take-off and return heights must be
        below it.
    link_loss_after : float
        Time without the command link before acting, s (PX4's
        ``COM_DL_LOSS_T``).
    link_loss_action : LinkLossAction
        What is then done (PX4's ``NAV_DLL_ACT``). Neither matters unless a
        link is wired; the module's mode table says what each action does.

    Raises
    ------
    JaxterityError
        Unless there are 1 to 16 finite waypoints none below home, and every
        value is in the range given above (speeds, heights and radii positive
        and finite, ``start_time`` and ``link_loss_after`` finite and not
        negative, ``battery_reserve`` in ``[0, 1)``, ``link_loss_action`` a
        :class:`LinkLossAction`).

    Frame
    -----
    world, relative to home.

    Units
    -----
    m, m/s, s.

    Examples
    --------
    >>> Mission().waypoints[0]
    (20.0, 0.0, 10.0)
    """

    waypoints: tuple = ((20.0, 0.0, 10.0), (20.0, -15.0, 12.0), (0.0, -15.0, 10.0))
    takeoff_height: float = 10.0
    return_height: float = 10.0
    cruise_speed: float = 3.0
    climb_speed: float = 1.5
    descent_speed: float = 1.0
    landing_speed: float = 0.7
    cruise_acceleration: float = 3.0
    acceptance_radius: float = 1.0
    start_time: float = 0.5
    battery_reserve: float = 0.3
    gnss_hold_after: float = 1.0
    gnss_land_after: float = 8.0
    geofence_radius: float = 60.0
    geofence_ceiling: float = 40.0
    link_loss_after: float = 10.0
    link_loss_action: LinkLossAction = LinkLossAction.NONE

    def __post_init__(self):
        refused = JaxterityError(
            f"Mission.waypoints needs 1 to 16 (x, y, z) points, got {self.waypoints}."
        )
        try:
            waypoints = tuple(tuple(float(v) for v in w) for w in self.waypoints)
        except (TypeError, ValueError):
            raise refused from None
        object.__setattr__(self, "waypoints", waypoints)
        if not 1 <= len(waypoints) <= 16 or any(len(w) != 3 for w in waypoints):
            raise refused
        if not all(math.isfinite(v) for w in waypoints for v in w) or any(
            w[2] < 0.0 for w in waypoints
        ):
            raise JaxterityError(
                f"Mission.waypoints must be finite and not below home, got {waypoints}."
            )
        for name in (
            "takeoff_height",
            "return_height",
            "cruise_speed",
            "climb_speed",
            "descent_speed",
            "landing_speed",
            "cruise_acceleration",
            "acceptance_radius",
        ):
            if not 0.0 < getattr(self, name) < math.inf:
                raise JaxterityError(
                    f"Mission.{name} must be finite and > 0, got {getattr(self, name)}."
                )
        for name in ("geofence_radius", "geofence_ceiling"):
            if not getattr(self, name) > 0.0:
                raise JaxterityError(
                    f"Mission.{name} must be > 0, got {getattr(self, name)}."
                )
        for name in ("takeoff_height", "return_height"):
            if not getattr(self, name) < self.geofence_ceiling:
                raise JaxterityError(
                    f"Mission.{name} must be below geofence_ceiling="
                    f"{self.geofence_ceiling}, got {getattr(self, name)}."
                )
        for name in ("start_time", "link_loss_after"):
            if not 0.0 <= getattr(self, name) < math.inf:
                raise JaxterityError(
                    f"Mission.{name} must be finite and >= 0, got "
                    f"{getattr(self, name)}."
                )
        try:
            action = LinkLossAction(self.link_loss_action)
        except ValueError:
            raise JaxterityError(
                "Mission.link_loss_action must be a LinkLossAction, got "
                f"{self.link_loss_action!r}."
            ) from None
        object.__setattr__(self, "link_loss_action", action)
        if not 0.0 <= self.battery_reserve < 1.0:
            raise JaxterityError(
                "Mission.battery_reserve must be in [0, 1), got "
                f"{self.battery_reserve}."
            )
        # A shorter hold would find the fix lost and present at once.
        if not _FRESH <= self.gnss_hold_after < self.gnss_land_after < math.inf:
            raise JaxterityError(
                f"Mission needs {_FRESH} <= gnss_hold_after < gnss_land_after, both "
                f"finite, got {self.gnss_hold_after} and {self.gnss_land_after}."
            )


class _Conditions(NamedTuple):
    """The inputs of the state machine, in the order of the events block."""

    go: str = "go"
    climbed: str = "climbed"
    reached: str = "reached"
    last: str = "last"
    low: str = "low"
    lost: str = "lost"
    fixed: str = "fixed"
    expired: str = "expired"
    outside: str = "outside"
    home: str = "home"
    landed: str = "landed"


_CONDITIONS = tuple(_Conditions())


def flight_state_machine(
    *,
    rate_hz: float = _RATE_HZ,
    name: str = "manager",
    link_input: bool = False,
    terminate_input: bool = False,
):
    """The mode logic as a Jaxonomy ``StateMachine``.

    Inputs are the booleans of :class:`FlightEvents` and ``t`` (the time, s);
    outputs ``mode`` (:class:`Mode`), ``wp`` (waypoint index), ``cause``
    (:class:`Cause`) and ``entered`` (the instant of the last change, s). At
    most one transition per period.

    ``terminate_input`` adds the input ``terminate``, and ``link_input`` the
    input ``uplink`` (the link-loss action due, or 0), both from a
    :class:`FlightEvents` built with the same flags. The ports are in
    alphabetical order, so these two come after all the others.

    Frame
    -----
    n/a.

    Units
    -----
    s.
    """
    builder = StateMachineBuilder()
    idle = builder.add_state("disarmed")
    takeoff = builder.add_state("takeoff")
    mission = builder.add_state("mission")
    homeward = builder.add_state("return")
    land = builder.add_state("land")
    parked = builder.add_state("landed")
    terminated = (
        builder.add_state("terminated") if terminate_input or link_input else None
    )
    link_hold = builder.add_state("hold_link") if link_input else None
    holds = {
        resume.name: builder.add_state(f"hold_{resume.name}")
        for resume in (takeoff, mission, homeward)
    }
    idle.on_entry = ["mode = 0", "wp = 0", "cause = 0", "entered = 0.0"]
    modes = {
        takeoff.name: Mode.TAKEOFF,
        mission.name: Mode.MISSION,
        homeward.name: Mode.RETURN,
        land.name: Mode.LAND,
        parked.name: Mode.DISARMED,
        **{hold.name: Mode.HOLD for hold in holds.values()},
        "hold_link": Mode.HOLD,
        "terminated": Mode.TERMINATED,
    }

    def go(source, dest, guard, cause, *more):
        builder.add_transition(
            source,
            dest,
            guard,
            [
                f"mode = {int(modes[dest.name])}",
                f"cause = {int(cause)}",
                "entered = t",
                *more,
            ],
        )

    # A state's transitions are tried in the order they are added, so these
    # two helpers add theirs only where the flags ask for the inputs.
    def end(source, *, link=True):
        """Termination: commanded, or (``link``) as the link-loss action."""
        if terminate_input:
            go(source, terminated, "terminate", Cause.TERMINATED)
        if link:
            lost_link(source, LinkLossAction.TERMINATE, terminated)

    def lost_link(source, action, dest):
        if link_input:
            go(source, dest, f"uplink == {int(action)}", Cause.LINK_LOST)

    end(idle, link=False)
    go(idle, takeoff, "go and fixed and not low", Cause.START)

    end(takeoff)
    go(takeoff, holds[takeoff.name], "lost", Cause.GNSS_LOST)
    go(takeoff, land, "low", Cause.BATTERY_LOW)
    lost_link(takeoff, LinkLossAction.LAND, land)
    lost_link(takeoff, LinkLossAction.RETURN, homeward)
    lost_link(takeoff, LinkLossAction.HOLD, link_hold)
    go(takeoff, mission, "climbed", Cause.HEIGHT_REACHED)

    end(mission)
    go(mission, holds[mission.name], "lost", Cause.GNSS_LOST)
    lost_link(mission, LinkLossAction.LAND, land)
    go(mission, homeward, "low", Cause.BATTERY_LOW)
    lost_link(mission, LinkLossAction.RETURN, homeward)
    go(mission, homeward, "outside", Cause.GEOFENCE)
    lost_link(mission, LinkLossAction.HOLD, link_hold)
    go(mission, homeward, "reached and last", Cause.MISSION_COMPLETE)
    go(mission, mission, "reached", Cause.WAYPOINT_REACHED, "wp = wp + 1")

    end(homeward)
    go(homeward, holds[homeward.name], "lost", Cause.GNSS_LOST)
    lost_link(homeward, LinkLossAction.LAND, land)
    go(homeward, land, "home", Cause.HOME_REACHED)

    for resume in (takeoff, mission, homeward):
        hold = holds[resume.name]
        end(hold)
        go(hold, land, "low", Cause.BATTERY_LOW)
        lost_link(hold, LinkLossAction.LAND, land)
        go(hold, land, "expired", Cause.GNSS_TIMEOUT)
        go(hold, resume, "fixed", Cause.GNSS_REGAINED)

    if link_input:
        end(link_hold, link=False)
        go(link_hold, land, "low", Cause.BATTERY_LOW)
        go(link_hold, land, "expired", Cause.GNSS_TIMEOUT)

    end(land, link=False)
    go(land, parked, "landed", Cause.TOUCHDOWN)
    end(parked, link=False)

    builder.set_initial_state(idle)
    return builder.build(name=name, time_mode="discrete", dt=1.0 / rate_hz)


class FlightEvents(LeafSystem):
    """The conditions the state machine reads.

    Inputs ``q`` and ``qd`` (the estimate, or the true state), ``thrust`` (the
    velocity loop's command, N), ``gnss_valid``, ``soc``, ``mode``, ``wp`` and
    ``t``. One output per condition of :func:`flight_state_machine`, boolean but
    for ``uplink``.

    With ``link_input``, the further input ``link_valid`` (the command link is
    present) and the further output ``uplink``: the mission's
    :class:`LinkLossAction` once the link has been gone for longer than
    ``link_loss_after``, otherwise 0; and ``go`` waits for the link if an
    action is set. With ``terminate_input``, the further input ``terminate``
    (end the flight) and output ``terminate``. These ports are appended after
    the others, the link's input before the termination's.

    Args
    ----
    mission : Mission
        The waypoints and limits.
    home : array-like ``(3,)``
        World position the mission is relative to, m.
    mass : float
        The vehicle's, kg.
    rate_hz : float
        Rate of the timers.
    name : str
        Block name.
    link_input, terminate_input : bool
        Read a command link; read a termination command.

    Frame
    -----
    world.

    Units
    -----
    m, m/s, N, s.
    """

    #: Vertical speed under which the vehicle may be on the ground, m/s.
    STILL = 0.2
    #: Thrust over weight under which it may be on the ground.
    IDLE_THRUST = 0.8
    #: How long both must hold, s.
    SETTLE = 1.0
    #: Longest a held fix may be old and still count as a fix, s.
    FRESH = _FRESH

    def __init__(
        self,
        mission: Mission,
        home,
        mass: float,
        *,
        rate_hz: float = _RATE_HZ,
        name: str = "flight_events",
        link_input: bool = False,
        terminate_input: bool = False,
    ):
        super().__init__(name=name)
        self.link_input = bool(link_input)
        self.terminate_input = bool(terminate_input)
        self.mission = mission
        self.dt = 1.0 / float(rate_hz)
        self._waypoints = np.asarray(mission.waypoints, dtype=float)
        self.declare_dynamic_parameter("home", jnp.asarray(home, dtype=float))
        self.declare_dynamic_parameter("mass", jnp.asarray(mass, dtype=float))
        for parameter in (
            "takeoff_height",
            "acceptance_radius",
            "start_time",
            "battery_reserve",
            "gnss_hold_after",
            "gnss_land_after",
            "geofence_radius",
            "geofence_ceiling",
        ):
            self.declare_dynamic_parameter(
                parameter, jnp.asarray(getattr(mission, parameter), dtype=float)
            )
        for port in (
            "q",
            "qd",
            "thrust",
            "gnss_valid",
            "soc",
            "mode",
            "wp",
            "t",
        ):
            self.declare_input_port(name=port)
        extra_inputs: dict[str, str] = {}
        extra_outputs: dict[str, str] = {}
        extra_parameters: dict[str, str] = {}
        if self.link_input:
            self.declare_input_port(name="link_valid")
            self.declare_dynamic_parameter(
                "link_loss_after", jnp.asarray(mission.link_loss_after, dtype=float)
            )
            self.declare_dynamic_parameter(
                "link_loss_action", jnp.asarray(int(mission.link_loss_action))
            )
            extra_inputs["link_valid"] = "1"
            extra_parameters.update(link_loss_after="s", link_loss_action="1")
        if self.terminate_input:
            self.declare_input_port(name="terminate")
            extra_inputs["terminate"] = "1"
        # [time without a fix, time settled on the ground], then with a link
        # [time without it]
        self.declare_discrete_state(default_value=jnp.zeros(2 + self.link_input))
        self.declare_periodic_update(self._update, period=self.dt, offset=0.0)
        for index, condition in enumerate(_CONDITIONS):
            self.declare_output_port(
                self._condition(index),
                name=condition,
                default_value=jnp.asarray(False),
            )
        if self.terminate_input:
            self.declare_output_port(
                self._terminate, name="terminate", default_value=jnp.asarray(False)
            )
            extra_outputs["terminate"] = "1"
        if self.link_input:
            self.declare_output_port(
                self._uplink, name="uplink", default_value=jnp.asarray(0)
            )
            extra_outputs["uplink"] = "1"
        declare_units(
            self,
            inputs={  # q and qd hold several units
                "thrust": "N",
                "gnss_valid": "1",
                "soc": "1",
                "mode": "1",
                "wp": "1",
                "t": "s",
                **extra_inputs,
            },
            outputs={**{c: "1" for c in _CONDITIONS}, **extra_outputs},
            parameters={
                "home": "m",
                "mass": "kg",
                "takeoff_height": "m",
                "acceptance_radius": "m",
                "start_time": "s",
                "battery_reserve": "1",
                "gnss_hold_after": "s",
                "gnss_land_after": "s",
                "geofence_radius": "m",
                "geofence_ceiling": "m",
                **extra_parameters,
            },
        )

    def _update(
        self, time, state, q, qd, thrust, valid, soc, mode, wp, t, *more, **params
    ):
        lost_for, settled = state.discrete_state[:2]
        lost_for = jnp.where(valid > 0.5, 0.0, lost_for + self.dt)
        resting = (
            (mode == Mode.LAND)
            & (thrust < self.IDLE_THRUST * params["mass"] * _G)
            & (jnp.abs(qd[2]) < self.STILL)
        )
        settled = jnp.where(resting, settled + self.dt, 0.0)
        timers = [lost_for, settled]
        if self.link_input:  # more[0] is link_valid
            timers.append(
                jnp.where(more[0] > 0.5, 0.0, state.discrete_state[2] + self.dt)
            )
        return jnp.stack(timers)

    def _terminate(self, time, state, *inputs, **params):
        return inputs[-1] > 0.5  # the last input

    def _uplink(self, time, state, *inputs, **params):
        due = state.discrete_state[2] > params["link_loss_after"]
        return jnp.where(due, params["link_loss_action"], 0)

    def _all(self, state, q, qd, thrust, valid, soc, mode, wp, t, params):
        lost_for, settled = state.discrete_state[:2]
        offset = q[:3] - params["home"]
        horizontal = jnp.sqrt(jnp.sum(offset[:2] ** 2))
        n = self._waypoints.shape[0]
        index = jnp.clip(wp, 0, n - 1)
        radius = params["acceptance_radius"]
        target = jnp.asarray(self._waypoints)[index]
        return (
            t >= params["start_time"],
            offset[2] >= params["takeoff_height"] - radius,
            jnp.sqrt(jnp.sum((offset - target) ** 2)) < radius,
            wp >= n - 1,
            soc < params["battery_reserve"],
            lost_for > params["gnss_hold_after"],
            lost_for < self.FRESH,
            lost_for > params["gnss_land_after"],
            (horizontal > params["geofence_radius"])
            | (offset[2] > params["geofence_ceiling"]),
            horizontal < radius,
            settled >= self.SETTLE,
        )

    def _condition(self, index):
        def calc(time, state, q, qd, thrust, valid, soc, mode, wp, t, *more, **params):
            value = self._all(state, q, qd, thrust, valid, soc, mode, wp, t, params)[
                index
            ]
            if self.link_input and _CONDITIONS[index] == "go":
                absent = (more[0] <= 0.5) & (params["link_loss_action"] != 0)
                value = value & ~absent
            return value

        return calc


class Guidance(LeafSystem):
    """The mode as a position setpoint that travels to its target.

    Inputs ``mode``, ``wp``, ``cause`` and ``q`` (the estimate); output
    ``position_setpoint`` (3, world, m), updated at ``rate_hz`` and seen by the
    loops one sample later.

    The target of each mode is, disarmed: home; take-off: above home; mission:
    the waypoint; hold: where the hold began; return: above home at the return
    height; land: below home if the vehicle returned there, otherwise below
    where the landing began; terminated: where the flight was ended (nothing
    flies there: the rotors are stopped). The setpoint moves toward its target at the
    mission's speeds, so the loops follow a moving point instead of a step; a
    hold, and a landing that is not at home, start it at the vehicle.

    Args
    ----
    mission : Mission
        Heights, waypoints and speeds.
    home : array-like ``(3,)``
        World position the mission is relative to, m.
    rate_hz : float
        Update rate.
    name : str
        Block name.

    Frame
    -----
    world.

    Units
    -----
    m, m/s.
    """

    #: How far below home a landing's target is, m.
    UNDERSHOOT = 3.0

    def __init__(
        self,
        mission: Mission,
        home,
        *,
        rate_hz: float = _RATE_HZ,
        name: str = "guidance",
    ):
        super().__init__(name=name)
        self.dt = 1.0 / float(rate_hz)
        self._waypoints = np.asarray(mission.waypoints, dtype=float)
        home = jnp.asarray(home, dtype=float)
        self.declare_dynamic_parameter("home", home)
        for parameter in (
            "takeoff_height",
            "return_height",
            "cruise_speed",
            "climb_speed",
            "descent_speed",
            "landing_speed",
        ):
            self.declare_dynamic_parameter(
                parameter, jnp.asarray(getattr(mission, parameter), dtype=float)
            )
        for port in ("mode", "wp", "cause", "q"):
            self.declare_input_port(name=port)
        # [setpoint (3), anchor (3), the mode the anchor was taken in]
        self.declare_discrete_state(
            default_value=jnp.concatenate([home, home, jnp.zeros(1)])
        )
        self.declare_periodic_update(self._update, period=self.dt, offset=0.0)
        self.declare_output_port(
            self._setpoint,
            name="position_setpoint",
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
            default_value=home,
        )
        declare_units(
            self,
            inputs={"mode": "1", "wp": "1", "cause": "1"},
            outputs={"position_setpoint": "m"},
            parameters={
                "home": "m",
                "takeoff_height": "m",
                "return_height": "m",
                "cruise_speed": "m/s",
                "climb_speed": "m/s",
                "descent_speed": "m/s",
                "landing_speed": "m/s",
            },
        )

    def _setpoint(self, time, state, *inputs, **params):
        return state.discrete_state[:3]

    def _update(self, time, state, mode, wp, cause, q, **params):
        setpoint = state.discrete_state[:3]
        anchor = state.discrete_state[3:6]
        changed = state.discrete_state[6] != mode
        anchor = jnp.where(changed, q[:3], anchor)
        home = params["home"]
        returned = cause == Cause.HOME_REACHED
        at_vehicle = (
            (mode == Mode.HOLD)
            | (mode == Mode.TERMINATED)
            | ((mode == Mode.LAND) & ~returned)
        )
        setpoint = jnp.where(changed & at_vehicle, anchor, setpoint)

        up = jnp.array([0.0, 0.0, 1.0])
        index = jnp.clip(wp, 0, self._waypoints.shape[0] - 1)
        over = jnp.where(returned, home[:2], anchor[:2])
        targets = jnp.stack(
            [
                home,  # disarmed
                home + params["takeoff_height"] * up,
                home + jnp.asarray(self._waypoints)[index],
                anchor,  # hold
                home + params["return_height"] * up,
                jnp.stack([over[0], over[1], home[2] - self.UNDERSHOOT]),
                anchor,  # terminated
            ]
        )
        delta = targets[mode] - setpoint
        reach = params["cruise_speed"] * self.dt
        length = jnp.sqrt(jnp.sum(delta[:2] ** 2) + 1e-24)
        horizontal = delta[:2] * jnp.minimum(1.0, reach / length)
        down = jnp.where(
            mode == Mode.LAND, params["landing_speed"], params["descent_speed"]
        )
        vertical = jnp.clip(delta[2], -down * self.dt, params["climb_speed"] * self.dt)
        setpoint = setpoint + jnp.concatenate([horizontal, vertical[None]])
        setpoint = jnp.where(mode == Mode.DISARMED, home, setpoint)
        return jnp.concatenate([setpoint, anchor, jnp.stack([mode * 1.0])])


class Arming(LeafSystem):
    """Rotor-speed commands: zero while disarmed or terminated, ramped up after
    arming.

    Inputs ``speed_command`` (rad/s) and ``mode``; outputs ``armed_command``,
    the command scaled by the part of ``spool_time`` since arming, so that
    motors at rest are not asked for hover speed in one step, and ``disarmed``
    (boolean), which holds the controllers' integrators empty.

    Args
    ----
    n_rotors : int
        Length of the command.
    spool_time : float
        Time from arming to the full command, s (PX4's ``COM_SPOOLUP_TIME`` is
        1.0).
    rate_hz : float
        Rate of the ramp.
    name : str
        Block name.

    Frame
    -----
    n/a.

    Units
    -----
    rad/s, s.
    """

    def __init__(
        self,
        n_rotors: int = 4,
        *,
        spool_time: float = 0.5,
        rate_hz: float = _RATE_HZ,
        name: str = "arming",
    ):
        super().__init__(name=name)
        if not spool_time > 0.0:
            raise JaxterityError(f"{name}: spool_time must be > 0, got {spool_time}.")
        self.dt = 1.0 / float(rate_hz)
        self.declare_dynamic_parameter(
            "spool_time", jnp.asarray(spool_time, dtype=float)
        )
        self.declare_input_port(name="speed_command")
        self.declare_input_port(name="mode")
        # [time armed]
        self.declare_discrete_state(default_value=jnp.zeros(1))
        self.declare_periodic_update(self._update, period=self.dt, offset=0.0)
        self.declare_output_port(
            self._armed, name="armed_command", default_value=jnp.zeros(n_rotors)
        )
        self.declare_output_port(
            self._disarmed,
            name="disarmed",
            requires_inputs=False,  # from the state: no loop through the rotors
            prerequisites_of_calc=[DependencyTicket.xd],
            default_value=jnp.asarray(True),
        )
        declare_units(
            self,
            inputs={"speed_command": "rad/s", "mode": "1"},
            outputs={"armed_command": "rad/s", "disarmed": "1"},
            parameters={"spool_time": "s"},
        )

    @staticmethod
    def _live(mode):
        """Neither disarmed nor terminated."""
        return (mode != Mode.DISARMED) & (mode != Mode.TERMINATED)

    def _update(self, time, state, command, mode, **params):
        armed_for = jnp.where(self._live(mode), state.discrete_state + self.dt, 0.0)
        return jnp.minimum(armed_for, params["spool_time"])

    def _armed(self, time, state, command, mode, **params):
        part = jnp.clip(state.discrete_state[0] / params["spool_time"], 0.0, 1.0)
        return jnp.where(self._live(mode), part, 0.0) * command

    def _disarmed(self, time, state, *inputs, **params):
        return state.discrete_state[0] <= 0.0  # until the ramp has begun


def _spring(mass, sink, damping_ratio, sqrt):
    """Stiffness and damping of a ground that lets ``mass`` sink ``sink``."""
    stiffness = mass * _G / sink
    return stiffness, 2.0 * damping_ratio * sqrt(stiffness * mass)


class GroundContact(LeafSystem):
    """A flat ground at ``z = 0`` under the vehicle.

    A spring and damper under the centre of mass, damping of sliding, and a
    torque that levels and damps the body, all only while the centre of mass is
    below ground. It is not a landing gear: there is no contact point, friction
    cone or tipping.

    Inputs ``q`` (7) and ``qd`` (6); output ``force`` (6, to add to the
    floating base's generalized force).

    Args
    ----
    mass : float
        The vehicle's, kg; the spring is such that it sinks ``sink`` under its
        weight.
    inertia : array-like ``(3,)``
        Principal inertias, kg·m².
    sink : float
        m.
    damping_ratio : float
        Of the vertical and rotational motion.
    name : str
        Block name.

    Frame
    -----
    force world, torque body.

    Units
    -----
    N, N·m.
    """

    def __init__(
        self,
        mass: float,
        inertia,
        *,
        sink: float = 0.01,
        damping_ratio: float = 0.7,
        name: str = "ground",
    ):
        super().__init__(name=name)
        self._sink, self._damping_ratio = sink, damping_ratio
        stiffness, damping = _spring(mass, sink, damping_ratio, np.sqrt)
        natural = np.sqrt(stiffness / mass)
        inertia = np.asarray(inertia, dtype=float)
        for parameter, value in (
            ("stiffness", stiffness),
            ("damping", damping),
            ("sliding_damping", damping),
            ("levelling", inertia * natural**2),
            ("rotation_damping", 2.0 * damping_ratio * inertia * natural),
        ):
            self.declare_dynamic_parameter(parameter, jnp.asarray(value, dtype=float))
        self.declare_input_port(name="q")
        self.declare_input_port(name="qd")
        self.declare_output_port(self._force, name="force", default_value=jnp.zeros(6))
        declare_units(
            self,  # q, qd and force hold several units
            parameters={
                "stiffness": "N/m",
                "damping": "N*s/m",
                "sliding_damping": "N*s/m",
                "levelling": "N*m",  # per radian
                "rotation_damping": "N*m*s",
            },
        )

    def with_mass(self, context, mass):
        """``context`` with the spring and dampers of a vehicle of ``mass``.

        The stiffness and the damping of the vertical motion and of sliding are
        those a block built for ``mass`` has, with the same ``sink`` and
        ``damping_ratio``. The torque that levels and damps the body depends on
        the inertia alone and stays. Traceable.

        Args
        ----
        context : jaxonomy context
            Of the diagram that holds this block.
        mass : float
            The vehicle's, kg.

        Frame
        -----
        n/a.

        Units
        -----
        kg.
        """
        stiffness, damping = _spring(mass, self._sink, self._damping_ratio, jnp.sqrt)
        leaf = context[self.system_id].with_parameters(
            {"stiffness": stiffness, "damping": damping, "sliding_damping": damping}
        )
        return context.with_subcontext(self.system_id, leaf)

    def _force(self, time, state, q, qd, **params):
        depth = -q[2]
        touching = depth > 0.0
        normal = jnp.maximum(
            params["stiffness"] * depth - params["damping"] * qd[2], 0.0
        )
        slide = -params["sliding_damping"] * qd[:2]
        rotation = quat_to_matrix(q[3:7])
        up = jnp.array([0.0, 0.0, 1.0])
        tilt = rotation.T @ jnp.cross(rotation[:, 2], up)
        torque = params["levelling"] * tilt - params["rotation_damping"] * qd[3:6]
        wrench = jnp.concatenate([slide, normal[None], torque])
        return jnp.where(touching, wrench, 0.0)


class Transition(NamedTuple):
    """One entry of a flight's record."""

    time_ns: int  #: simulated time of the change, ns
    source: Mode
    dest: Mode
    cause: Cause
    waypoint: int  #: the waypoint index after the change


class TransitionLog(LeafSystem):
    """Every change of mode or waypoint, kept in the block's state.

    Inputs ``mode``, ``wp``, ``cause`` and ``entered`` (the manager's). Read it
    from a run's final context with :func:`transitions`.

    Args
    ----
    capacity : int
        Entries kept; later ones are counted but not stored.
    rate_hz : float
        The manager's rate.
    name : str
        Block name.

    Frame
    -----
    n/a.

    Units
    -----
    s.
    """

    def __init__(
        self,
        *,
        capacity: int = 64,
        rate_hz: float = _RATE_HZ,
        name: str = "transition_log",
    ):
        super().__init__(name=name)
        self.capacity = int(capacity)
        self.dt = 1.0 / float(rate_hz)
        for port in ("mode", "wp", "cause", "entered"):
            self.declare_input_port(name=port)
        # rows [time, from, to, cause, wp]; then [count, last entered, mode]
        self.declare_discrete_state(default_value=jnp.zeros(5 * self.capacity + 3))
        self.declare_periodic_update(self._update, period=self.dt, offset=0.0)
        self.declare_output_port(
            self._count,
            name="count",
            requires_inputs=False,
            prerequisites_of_calc=[DependencyTicket.xd],
            default_value=jnp.asarray(0.0),
        )
        declare_units(
            self,
            inputs={"mode": "1", "wp": "1", "cause": "1", "entered": "s"},
            outputs={"count": "1"},
        )

    def _update(self, time, state, mode, wp, cause, entered, **params):
        stored = state.discrete_state
        rows = stored[:-3].reshape(self.capacity, 5)
        count, seen, previous = stored[-3], stored[-2], stored[-1]
        changed = entered > seen
        row = jnp.stack([entered, previous, mode * 1.0, cause * 1.0, wp * 1.0])
        at = jnp.clip(count.astype(jnp.int32), 0, self.capacity - 1)
        # Past the capacity the last row is overwritten; ``entries`` refuses.
        rows = rows.at[at].set(jnp.where(changed, row, rows[at]))
        return jnp.concatenate(
            [
                rows.ravel(),
                jnp.stack(
                    [
                        count + changed,
                        jnp.where(changed, entered, seen),
                        jnp.where(changed, mode * 1.0, previous),
                    ]
                ),
            ]
        )

    def _count(self, time, state, *inputs, **params):
        return state.discrete_state[-3]

    def entries(self, state) -> list[Transition]:
        """The record held in a discrete state of this block.

        Raises
        ------
        JaxterityError
            If the flight made more changes than the log holds.

        Frame
        -----
        n/a.

        Units
        -----
        ns.
        """
        stored = np.asarray(state)
        count = int(stored[-3])
        if count > self.capacity:
            raise JaxterityError(
                f"{self.name}: the flight made {count} changes and the log holds "
                f"{self.capacity}. Fix: a larger capacity."
            )
        rows = stored[:-3].reshape(self.capacity, 5)[:count]
        return [
            Transition(
                int(round(t * 1e9)),
                Mode(int(source)),
                Mode(int(dest)),
                Cause(int(cause)),
                int(wp),
            )
            for t, source, dest, cause, wp in rows
        ]


__all__ = [
    "Arming",
    "Cause",
    "FlightEvents",
    "GroundContact",
    "Guidance",
    "LinkLossAction",
    "Mission",
    "Mode",
    "Transition",
    "TransitionLog",
    "flight_state_machine",
]
