# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Manoeuvres that excite a multirotor's parameters, in one flight mode.

A :class:`ManoeuvrePlan` is a time table: position and heading setpoints, joined
by straight lines, and doublets added to the body-rate setpoint (the way PX4's
autotune injects its excitation). :func:`identification_plan` is the plan the
identification recipe is tested on. Give a plan to
:func:`~jaxterity.flight.quadrotor_system` as ``excitation``.

Frame
-----
positions relative to the start, world (x north, y west, z up); rates body.

Units
-----
s, m, rad, rad/s.
"""

from __future__ import annotations

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
from jaxonomy.framework.dependency_graph import DependencyTicket
from jaxonomy.framework.leaf_system import LeafSystem

from ..errors import JaxterityError
from ._units import declare_units


@dataclasses.dataclass(frozen=True)
class ManoeuvrePlan:
    """Setpoints against time for one flight.

    Args
    ----
    positions : sequence of ``(t, x, y, z)``
        Position setpoints relative to the start, joined by straight lines and
        held after the last.
    yaw : sequence of ``(t, yaw)``
        Heading setpoints, likewise.
    doublets : sequence of ``(t, axis, amplitude, half)``
        From ``t``, ``+amplitude`` rad/s is added to the rate setpoint about
        body ``axis`` (0, 1 or 2) for ``half`` seconds, then ``-amplitude`` for
        as long.
    segments : sequence of ``(name, t0, t1)``
        Labels for the identifiability report.

    Raises
    ------
    JaxterityError
        If a table is empty, not finite or its times do not increase, or a
        doublet names no axis or has no length.

    Frame
    -----
    world, relative to the start; doublets body.

    Units
    -----
    s, m, rad, rad/s.
    """

    positions: tuple
    yaw: tuple = ((0.0, 0.0),)
    doublets: tuple = ()
    segments: tuple = ()

    def __post_init__(self):
        for name, width in (("positions", 4), ("yaw", 2)):
            table = np.asarray(getattr(self, name), dtype=float)
            if not (
                table.ndim == 2
                and table.shape[1] == width
                and np.all(np.isfinite(table))
                and np.all(np.diff(table[:, 0]) > 0.0)
            ):
                raise JaxterityError(
                    f"ManoeuvrePlan.{name} needs rows of {width} finite numbers "
                    "with increasing times."
                )
        for doublet in self.doublets:
            t, axis, amplitude, half = doublet
            if not (axis in (0, 1, 2) and half > 0.0 and math.isfinite(t + amplitude)):
                raise JaxterityError(
                    f"ManoeuvrePlan.doublets: {doublet} needs an axis 0, 1 or 2 "
                    "and a half-length above 0."
                )

    @property
    def duration(self) -> float:
        """The last instant the plan names, s."""
        ends = [self.positions[-1][0], self.yaw[-1][0]]
        ends += [t + 2 * half for t, _, _, half in self.doublets]
        ends += [t1 for _, _, t1 in self.segments]
        return float(max(ends))


def identification_plan() -> ManoeuvrePlan:
    """The 45 s plan the multirotor recipe is tested on.

    Hover, vertical steps, roll and pitch doublets, yaw doublets, forward flight
    out at about 2 and 5 m/s and back, and a fast climb that loads the pack.

    Flown in simulation by the nominal X500 on its sensors, starting charged and
    near sea level, it stays within 35 degrees of level, below 8 m/s, between
    450 and 960 rad/s of shaft speed, and in a box from the start of 1 m to
    each side, 30 m ahead along world x and 1 m below to 9 m above. Give it that
    room and clearance from the ground. Thinner air or a weaker pack needs more
    shaft speed or duty than there is.

    Frame
    -----
    world, relative to the start.

    Units
    -----
    s, m, rad/s.
    """
    return ManoeuvrePlan(
        positions=(
            (0.0, 0.0, 0.0, 0.0),
            (3.0, 0.0, 0.0, 0.0),
            (3.5, 0.0, 0.0, 1.5),
            (6.0, 0.0, 0.0, 1.5),
            (6.5, 0.0, 0.0, 0.0),
            (21.0, 0.0, 0.0, 0.0),
            (25.0, 8.0, 0.0, 0.0),
            (29.0, 28.0, 0.0, 0.0),
            (31.0, 28.0, 0.0, 0.0),
            (35.0, 14.0, 0.0, 0.0),
            (38.0, 8.0, 0.0, 0.0),
            (41.0, 8.0, 0.0, 8.0),
            (44.0, 8.0, 0.0, 3.0),
        ),
        doublets=(
            (10.0, 0, 1.5, 0.2),
            (11.5, 1, 1.5, 0.2),
            (13.0, 0, -1.5, 0.2),
            (14.5, 1, -1.5, 0.2),
            (16.0, 2, 1.0, 0.4),
            (18.0, 2, -1.0, 0.4),
        ),
        segments=(
            ("hover", 0.0, 3.0),
            ("vertical steps", 3.0, 9.0),
            ("roll and pitch doublets", 9.0, 15.5),
            ("yaw doublets", 15.5, 20.0),
            ("forward flight", 20.0, 38.0),
            ("climb", 38.0, 45.0),
        ),
    )


def validation_plan() -> ManoeuvrePlan:
    """A 24 s flight unlike :func:`identification_plan`, to hold a fit to.

    A diagonal dash with a climb in it, doublets about all three axes at other
    times and amplitudes, and a descent on the way back while turning.

    Frame
    -----
    world, relative to the start.

    Units
    -----
    s, m, rad, rad/s.
    """
    return ManoeuvrePlan(
        positions=(
            (0.0, 0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0, 0.0),
            (6.0, 10.0, 8.0, 3.0),
            (8.0, 14.0, 11.0, 3.0),
            (14.0, 14.0, 11.0, 3.0),
            (18.0, 4.0, 3.0, 0.0),
            (22.0, 0.0, 0.0, 1.0),
        ),
        yaw=((0.0, 0.0), (14.0, 0.0), (18.0, 1.2), (24.0, 1.2)),
        doublets=(
            (8.5, 1, -1.2, 0.2),
            (9.8, 0, 1.2, 0.2),
            (11.0, 2, 0.8, 0.4),
            (12.5, 0, -1.2, 0.2),
        ),
        segments=(("held out", 0.0, 24.0),),
    )


class ExcitationSource(LeafSystem):
    """A :class:`ManoeuvrePlan` as signals of time.

    Outputs ``position_setpoint`` (3, world, m), ``yaw_setpoint`` (rad) and
    ``rate_offset`` (3, body, rad/s).

    Args
    ----
    plan : ManoeuvrePlan
        The time table.
    home : array-like ``(3,)``
        World position the plan is relative to, m.
    yaw0 : float
        Heading the plan is relative to, rad.
    name : str
        Block name.

    Frame
    -----
    world and body.

    Units
    -----
    m, rad, rad/s.
    """

    def __init__(
        self,
        plan: ManoeuvrePlan,
        home=(0.0, 0.0, 0.0),
        yaw0: float = 0.0,
        *,
        name: str = "excitation",
    ):
        super().__init__(name=name)
        self.plan = plan
        self._positions = np.asarray(plan.positions, dtype=float)
        self._yaw = np.asarray(plan.yaw, dtype=float)
        self._doublets = np.asarray(plan.doublets, dtype=float).reshape(-1, 4)
        self.declare_dynamic_parameter("home", jnp.asarray(home, dtype=float))
        self.declare_dynamic_parameter("yaw0", jnp.asarray(yaw0, dtype=float))
        for port, calc, default in (
            ("position_setpoint", self._position, jnp.zeros(3)),
            ("yaw_setpoint", self._heading, jnp.asarray(0.0)),
            ("rate_offset", self._rate, jnp.zeros(3)),
        ):
            self.declare_output_port(
                calc,
                name=port,
                requires_inputs=False,
                prerequisites_of_calc=[DependencyTicket.time],
                default_value=default,
            )
        declare_units(
            self,
            outputs={
                "position_setpoint": "m",
                "yaw_setpoint": "rad",
                "rate_offset": "rad/s",
            },
            parameters={"home": "m", "yaw0": "rad"},
        )

    def _position(self, time, state, *inputs, **params):
        table = jnp.asarray(self._positions)
        offset = jnp.stack(
            [jnp.interp(time, table[:, 0], table[:, i]) for i in (1, 2, 3)]
        )
        return params["home"] + offset

    def _heading(self, time, state, *inputs, **params):
        table = jnp.asarray(self._yaw)
        return params["yaw0"] + jnp.interp(time, table[:, 0], table[:, 1])

    def _rate(self, time, state, *inputs, **params):
        table = jnp.asarray(self._doublets)
        since = time - table[:, 0]
        half = table[:, 3]
        sign = jnp.where((since >= 0.0) & (since < half), 1.0, 0.0)
        sign = jnp.where((since >= half) & (since < 2.0 * half), -1.0, sign)
        axes = jnp.asarray(np.eye(3)[self._doublets[:, 1].astype(int)])
        return (sign * table[:, 2]) @ axes


__all__ = [
    "ManoeuvrePlan",
    "ExcitationSource",
    "identification_plan",
    "validation_plan",
]
