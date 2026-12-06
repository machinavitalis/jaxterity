# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""One built flight, many conditions: wind, payload and start charge on a context.

The setters are checked on their own first, then flown on the X500: each
flight of a ``vmap`` over a condition against the flight built for it, and the
gradient of a flight's outcome against a finite difference. All on nominal
values and illustrative mission numbers.
"""

from __future__ import annotations

import dataclasses
import types

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy.library import Constant

pytest.importorskip("mujoco")

from jaxterity.errors import JaxterityError  # noqa: E402
from jaxterity.flight import (  # noqa: E402
    GroundContact,
    Gust,
    Mission,
    SensorSettings,
    Wind,
    quadrotor_system,
    set_flying_mass,
    set_soc,
    set_wind,
    turbulence_parameters,
    x500_airframe,
)
from jaxterity.flight.environment import add_wind  # noqa: E402
from jaxterity.zoo import x500  # noqa: E402

_AIRFRAME = x500_airframe()
_WIND = Wind(5.0, from_direction=0.8, gust=Gust(3.0, 20.0, 1.0))
_MISSION = Mission(start_time=0.5)
_T = 4.0
_TURBULENCE = ("airspeed", "sigma_u", "sigma_v", "sigma_w")


def _options(autodiff=False, t_end=_T):
    return SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=int(t_end * 1000) + 10,
        enable_autodiff=autodiff,
    )


def _plant(payload):
    """The airframe that flies, built heavier by ``payload`` kg."""
    mass = _AIRFRAME.mass + payload
    robot = _AIRFRAME.robot.with_parameters({"x500.mass": mass})
    return _AIRFRAME._replace(robot=robot, mass=mass)


def _system(*, payload=0.0, soc0=1.0, wind=_WIND, **kwargs):
    """A flight built for these conditions, each as a constructor argument."""
    kwargs = {"mission": _MISSION, **kwargs}
    return quadrotor_system(
        _AIRFRAME,
        x500.propulsion(),
        x500.battery(),
        wind=wind,
        soc0=soc0,
        plant=_plant(payload),
        **kwargs,
    )


def _end(system, context, *, t_end=_T, autodiff=False):
    """The final state of the body and of the pack."""
    result = jaxonomy.simulate(
        system.diagram,
        context,
        (0.0, t_end),
        options=_options(autodiff, t_end),
        postprocess=False,
    )
    return jnp.concatenate(
        [
            result.context[system.body.system_id].continuous_state,
            result.context[system.propulsion.system_id].continuous_state,
        ]
    )


def _leaf(context, block):
    return context[block.system_id]


# -- the setters on their own ---------------------------------------------------


def _wind_diagram(wind):
    builder = jaxonomy.DiagramBuilder()
    q = builder.add(Constant(jnp.array([0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0])))
    blocks = add_wind(builder, wind, q.output_ports[0])
    return builder.build(), blocks


@pytest.mark.parametrize(
    "wind",
    [
        Wind(5.0, from_direction=0.8),
        Wind(11.0, from_direction=-2.0, law="log", nominal_height=30.0),
        Wind(0.0, nominal_height=4.0, reference_height=8.0),
    ],
    ids=["power", "log", "calm"],
)
@pytest.mark.parametrize("speed", [0.0, 3.0, 17.5])
def test_set_wind_gives_the_turbulence_of_a_wind_built_at_that_speed(wind, speed):
    diagram, blocks = _wind_diagram(wind)
    context = set_wind(diagram.create_context(), blocks, wind, speed=speed)
    want = turbulence_parameters(dataclasses.replace(wind, speed=speed))
    got = _leaf(context, blocks.turbulence).parameters
    for name in _TURBULENCE:
        assert float(got[name]) == pytest.approx(want[name], rel=1e-12, abs=1e-15)
    assert float(_leaf(context, blocks.wind).parameters["speed"]) == speed
    # The lengths depend on the height alone.
    for name in ("length_u", "length_v", "length_w"):
        assert float(got[name]) == want[name]


def test_set_wind_moves_the_direction_of_the_steady_wind_and_a_default_gust():
    diagram, blocks = _wind_diagram(_WIND)
    context = diagram.create_context()
    moved = set_wind(context, blocks, _WIND, from_direction=2.0)
    shear = _leaf(moved, blocks.wind).parameters
    assert float(shear["from_direction"]) == 2.0
    assert float(shear["gust_from_direction"]) == 2.0
    assert float(shear["speed"]) == 5.0
    own = dataclasses.replace(_WIND, gust=Gust(3.0, 20.0, 1.0, from_direction=0.3))
    diagram, blocks = _wind_diagram(own)
    moved = set_wind(diagram.create_context(), blocks, own, from_direction=2.0)
    assert float(_leaf(moved, blocks.wind).parameters["gust_from_direction"]) == 0.3


def test_the_gust_arrives_at_the_new_wind_speed_unless_it_names_its_own():
    diagram, blocks = _wind_diagram(_WIND)
    context = set_wind(diagram.create_context(), blocks, _WIND, speed=8.0)
    arrival = float(_leaf(context, blocks.gust).parameters["airspeed"])
    assert arrival == pytest.approx(turbulence_parameters(Wind(8.0))["airspeed"])
    own = dataclasses.replace(_WIND, gust=Gust(3.0, 20.0, 1.0, airspeed=4.0))
    diagram, blocks = _wind_diagram(own)
    context = set_wind(diagram.create_context(), blocks, own, speed=8.0)
    assert float(_leaf(context, blocks.gust).parameters["airspeed"]) == 4.0


def test_set_wind_follows_the_shear_parameters_the_context_holds():
    diagram, blocks = _wind_diagram(_WIND)
    context = diagram.create_context()
    leaf = _leaf(context, blocks.wind).with_parameter("reference_height", 20.0)
    context = context.with_subcontext(blocks.wind.system_id, leaf)
    got = set_wind(context, blocks, _WIND, speed=9.0)
    want = turbulence_parameters(
        dataclasses.replace(_WIND, speed=9.0, reference_height=20.0)
    )
    turbulence = _leaf(got, blocks.turbulence).parameters
    assert float(turbulence["sigma_w"]) == pytest.approx(want["sigma_w"], rel=1e-12)


def test_the_shear_speed_alone_leaves_the_turbulence_as_built():
    diagram, blocks = _wind_diagram(_WIND)
    context = diagram.create_context()
    leaf = _leaf(context, blocks.wind).with_parameter("speed", jnp.asarray(12.0))
    context = context.with_subcontext(blocks.wind.system_id, leaf)
    built = turbulence_parameters(_WIND)
    assert (
        float(_leaf(context, blocks.turbulence).parameters["sigma_w"])
        == (built["sigma_w"])
    )


def test_set_wind_without_a_value_changes_nothing_and_refuses_bad_ones():
    diagram, blocks = _wind_diagram(_WIND)
    context = diagram.create_context()
    assert set_wind(context, blocks, _WIND) is context
    for bad in ({"speed": -1.0}, {"speed": float("nan")}, {"from_direction": np.inf}):
        with pytest.raises(JaxterityError, match="set_wind"):
            set_wind(context, blocks, _WIND, **bad)


def test_set_wind_refuses_a_setting_that_has_no_gust_for_the_gust_blocks():
    diagram, blocks = _wind_diagram(_WIND)
    other = dataclasses.replace(_WIND, gust=None)
    with pytest.raises(JaxterityError, match="gust"):
        set_wind(diagram.create_context(), blocks, other, speed=3.0)


def test_set_wind_works_without_turbulence_or_a_gust():
    calm = Wind(5.0, turbulence=False)
    diagram, blocks = _wind_diagram(calm)
    assert blocks.turbulence is None and blocks.gust is None
    context = set_wind(diagram.create_context(), blocks, calm, speed=7.0)
    assert float(_leaf(context, blocks.wind).parameters["speed"]) == 7.0


def test_set_wind_is_traceable():
    diagram, blocks = _wind_diagram(_WIND)
    context = diagram.create_context()

    @jax.jit
    def sigma(speed, direction):
        moved = set_wind(context, blocks, _WIND, speed=speed, from_direction=direction)
        return _leaf(moved, blocks.turbulence).parameters["sigma_w"]

    assert float(sigma(5.0, 0.8)) == pytest.approx(
        turbulence_parameters(_WIND)["sigma_w"], rel=1e-12
    )
    assert float(sigma(10.0, 0.8)) == pytest.approx(
        2.0 * turbulence_parameters(_WIND)["sigma_w"], rel=1e-12
    )


@pytest.fixture(scope="module")
def powered():
    system = _system(mission=None)
    return system, system.context()


def test_set_soc_sets_the_charge_and_nothing_else(powered):
    system, context = powered
    block = system.propulsion
    before = np.asarray(_leaf(context, block).continuous_state)
    after = np.asarray(_leaf(set_soc(context, block, 0.3), block).continuous_state)
    n = block.n_units
    assert after[n] == 0.3 and before[n] == 1.0
    np.testing.assert_array_equal(np.delete(after, n), np.delete(before, n))
    jitted = jax.jit(
        lambda s: _leaf(set_soc(context, block, s), block).continuous_state
    )
    assert float(jitted(0.7)[n]) == 0.7


@pytest.mark.parametrize("soc", [-0.1, 1.1, float("nan")])
def test_set_soc_refuses_a_charge_outside_zero_to_one(powered, soc):
    system, context = powered
    with pytest.raises(JaxterityError, match="soc"):
        set_soc(context, system.propulsion, soc)


def test_a_ground_of_a_given_mass_is_the_ground_built_for_it():
    system = _system(payload=0.0)
    heavy = _system(payload=0.45)
    context = system.ground.with_mass(system.context(), heavy.plant.mass)
    got = _leaf(context, system.ground).parameters
    want = _leaf(heavy.context(), heavy.ground).parameters
    for name in want:
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(want[name]))


def test_a_soft_ground_of_another_damping_keeps_both_when_the_mass_changes():
    inertia = _AIRFRAME.inertia
    soft = GroundContact(_AIRFRAME.mass, inertia, sink=0.03, damping_ratio=0.4)
    heavy = GroundContact(2.9, inertia, sink=0.03, damping_ratio=0.4)
    context = soft.with_mass(_leaf_context(soft), 2.9)
    got = _leaf(context, soft).parameters
    want = _leaf(_leaf_context(heavy), heavy).parameters
    for name in want:
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(want[name]))


def _leaf_context(block):
    return block.create_context()


def test_set_flying_mass_sets_the_body_the_ground_and_the_truth():
    system = _system(sensors=SensorSettings())
    heavy = _system(payload=0.45, sensors=SensorSettings())
    context = set_flying_mass(
        system.context(),
        system.body,
        heavy.plant.mass,
        ground=system.ground,
        truth=system.navigation.truth,
    )
    body = _leaf(context, system.body).parameters
    want = _leaf(heavy.context(), heavy.body).parameters
    for name in ("x500.mass", "x500.com", "x500.inertia_diag"):
        np.testing.assert_array_equal(np.asarray(body[name]), np.asarray(want[name]))
    truth = _leaf(context, system.navigation.truth).parameters["mass"]
    assert float(truth) == heavy.plant.mass
    assert float(_leaf(context, system.ground).parameters["stiffness"]) == float(
        _leaf(heavy.context(), heavy.ground).parameters["stiffness"]
    )


def test_set_flying_mass_refuses_a_body_of_several_links_and_a_bad_mass():
    system = _system()
    with pytest.raises(JaxterityError, match="mass"):
        set_flying_mass(system.context(), system.body, -1.0)
    several = types.SimpleNamespace(robot=types.SimpleNamespace(links=(0, 1)))
    with pytest.raises(JaxterityError, match="one link"):
        set_flying_mass(system.context(), several, 2.0)


# -- with_conditions ------------------------------------------------------------


def test_with_conditions_without_a_value_returns_the_context():
    system = _system()
    context = system.context()
    assert system.with_conditions(context) is context


def test_with_conditions_without_a_payload_keeps_the_built_mass_and_ground():
    system = _system()
    context = system.context()
    moved = system.with_conditions(context, payload=0.0)
    for block in (system.body, system.ground):
        a, b = _leaf(context, block).parameters, _leaf(moved, block).parameters
        for name in a:
            np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]))


def test_a_payload_is_carried_on_top_of_the_aircraft_that_flies():
    """Not on the airframe the controllers were designed for."""
    system = _system(payload=0.3)
    moved = system.with_conditions(system.context(), payload=0.2)
    got = float(_leaf(moved, system.body).parameters["x500.mass"])
    assert got == _AIRFRAME.mass + 0.3 + 0.2
    assert float(_leaf(moved, system.events).parameters["mass"]) == _AIRFRAME.mass


def test_a_constant_wind_has_no_speed_or_direction_to_vary():
    system = quadrotor_system(
        _AIRFRAME, x500.propulsion(), x500.battery(), wind=(2.0, 0.0, 0.0)
    )
    for bad in ({"wind_speed": 3.0}, {"wind_from": 1.0}):
        with pytest.raises(JaxterityError, match="constant wind"):
            system.with_conditions(system.context(), **bad)
    assert system.with_conditions(system.context(), payload=0.2, soc=0.5)


def test_the_compiled_network_fixes_its_start_charge():
    system = quadrotor_system(
        _AIRFRAME, x500.propulsion(), x500.battery(), network=True
    )
    with pytest.raises(JaxterityError, match="network"):
        system.with_conditions(system.context(), soc=0.5)


@pytest.mark.parametrize(
    "bad", [{"payload": -0.1}, {"payload": float("nan")}, {"soc": 1.5}]
)
def test_with_conditions_refuses_values_out_of_range(bad):
    system = _system()
    with pytest.raises(JaxterityError):
        system.with_conditions(system.context(), **bad)


# -- flown ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def base():
    system = _system()
    return system, system.context()


def _separately(**kwargs):
    system = _system(**kwargs)
    return np.asarray(jax.jit(lambda c: _end(system, c))(system.context()))


#: Each condition: the values flown, and how a system is built for one value.
_CASES = {
    "wind_speed": (
        [2.0, 5.0, 11.0],
        lambda v: {"wind": dataclasses.replace(_WIND, speed=v)},
    ),
    "wind_from": (
        [-1.0, 0.8, 2.5],
        lambda v: {"wind": dataclasses.replace(_WIND, from_direction=v)},
    ),
    "payload": ([0.0, 0.3, 0.6], lambda v: {"payload": v}),
    "soc": ([0.2, 0.6, 1.0], lambda v: {"soc0": v}),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_a_vmap_over_one_condition_matches_the_flights_built_for_it(base, name):
    system, context = base
    values, built = _CASES[name]

    def flight(value):
        return _end(system, system.with_conditions(context, **{name: value}))

    flown = np.asarray(jax.jit(jax.vmap(flight))(jnp.asarray(values)))
    separate = np.stack([_separately(**built(v)) for v in values])
    assert np.ptp(separate, axis=0).max() > 1e-3  # the conditions do differ
    np.testing.assert_allclose(flown, separate, rtol=0, atol=1e-9)


def test_a_vmap_over_all_four_matches_the_flights_built_for_them(base):
    system, context = base
    grid = np.array(
        [[2.0, -1.0, 0.0, 1.0], [9.0, 2.0, 0.4, 0.6], [14.0, 0.0, 0.7, 0.3]]
    )

    def flight(speed, direction, payload, soc):
        moved = system.with_conditions(
            context,
            wind_speed=speed,
            wind_from=direction,
            payload=payload,
            soc=soc,
        )
        return _end(system, moved)

    flown = np.asarray(jax.jit(jax.vmap(flight))(*map(jnp.asarray, grid.T)))
    separate = np.stack(
        [
            _separately(
                wind=dataclasses.replace(_WIND, speed=s, from_direction=d),
                payload=p,
                soc0=c,
            )
            for s, d, p, c in grid
        ]
    )
    np.testing.assert_allclose(flown, separate, rtol=0, atol=1e-9)


def test_a_concrete_condition_flies_bit_for_bit_as_the_flight_built_for_it(base):
    """Wind speed, payload and charge are set with the same arithmetic as built."""
    system, context = base
    moved = system.with_conditions(context, wind_speed=9.0, payload=0.4, soc=0.6)
    flown = np.asarray(jax.jit(lambda c: _end(system, c))(moved))
    separate = _separately(
        wind=dataclasses.replace(_WIND, speed=9.0), payload=0.4, soc0=0.6
    )
    np.testing.assert_array_equal(flown, separate)


def test_a_payload_is_carried_through_the_sensors_truth():
    """The accelerometer reads force over the flying mass, not the bare one."""
    kwargs = {"sensors": SensorSettings()}
    system = _system(**kwargs)
    context = system.context()
    moved = system.with_conditions(context, payload=0.4)
    flown = np.asarray(jax.jit(lambda c: _end(system, c, t_end=3.0))(moved))
    heavy = _system(payload=0.4, **kwargs)
    separate = np.asarray(jax.jit(lambda c: _end(heavy, c, t_end=3.0))(heavy.context()))
    np.testing.assert_allclose(flown, separate, rtol=0, atol=1e-9)
    bare = np.asarray(jax.jit(lambda c: _end(system, c, t_end=3.0))(context))
    assert np.abs(flown - bare).max() > 1e-2


def test_a_flight_built_armed_keeps_the_hover_duty_of_its_built_charge():
    """Only a start from the ground is exact in the charge: the shafts and the
    speed controller of an armed start begin at a hover at the built charge."""
    kwargs = {"mission": None, "wind": Wind(5.0, from_direction=0.8)}
    full = _system(**kwargs)
    half = _system(soc0=0.5, **kwargs)
    moved = full.with_conditions(full.context(), soc=0.5)

    def end(system, context):
        return np.asarray(jax.jit(lambda c: _end(system, c, t_end=1.5))(context))

    flown, built = end(full, moved), end(half, half.context())
    difference = np.abs(flown - built)
    assert difference[:3].max() < 1e-3  # position, m
    assert difference[13:17].max() < 0.1  # shaft speeds, of some 770 rad/s
    assert difference[17] < 1e-6  # the charge
    assert difference.max() > 1e-6  # and it is not the flight built for it


def test_the_context_keeps_its_random_stream():
    """Conditions do not reseed the turbulence: stack keys to vary the draw."""
    system = _system()
    keyed = [system.context(jax.random.PRNGKey(k)) for k in (0, 1)]
    a, b = (
        np.asarray(
            jax.jit(lambda c: _end(system, system.with_conditions(c, wind_speed=9.0)))(
                c
            )
        )
        for c in keyed
    )
    assert np.abs(a - b).max() > 1e-3


# -- gradients ------------------------------------------------------------------


def _hover():
    return quadrotor_system(
        _AIRFRAME,
        x500.propulsion(),
        x500.battery(),
        position_setpoint=[0.0, 0.0, 1.0],
        wind=Wind(5.0, from_direction=0.8),
        plant=_plant(0.2),
    )


@pytest.mark.parametrize("mode", ["reverse", "forward"])
@pytest.mark.parametrize(
    "name, at, outcome_slice",
    [
        ("wind_speed", 5.0, slice(0, 3)),  # the position, m
        ("payload", 0.2, slice(0, 3)),
        ("soc", 0.8, slice(17, 18)),  # the charge left
    ],
)
def test_the_gradient_of_a_hover_follows_a_finite_difference(
    mode, name, at, outcome_slice
):
    """An outcome at 1.5 s of a hover in turbulence, without a mode change."""
    system = _hover()
    context = system.context()
    t_end = 1.5

    def outcome(value, autodiff):
        moved = system.with_conditions(context, **{name: value})
        return _end(system, moved, t_end=t_end, autodiff=autodiff)[outcome_slice]

    if mode == "reverse":
        gradient = jax.jit(jax.jacrev(lambda v: outcome(v, True)))(at)
    else:
        gradient = jax.jit(jax.jacfwd(lambda v: outcome(v, False)))(at)
    plain = jax.jit(lambda v: outcome(v, False))
    step = 1e-4 * max(at, 1.0)
    difference = (plain(at + step) - plain(at - step)) / (2.0 * step)
    gradient, difference = np.asarray(gradient), np.asarray(difference)
    assert np.all(np.isfinite(gradient))
    assert np.abs(difference).max() > 1e-3  # the outcome does depend on it
    np.testing.assert_allclose(
        gradient, difference, rtol=1e-3, atol=1e-4 * np.abs(difference).max()
    )
