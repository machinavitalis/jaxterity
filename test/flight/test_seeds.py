# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""One built flight, many random streams: the gust and sensor keys on a context.

The setters are checked on their own first (a traced key gives the state an
eager one does), then flown on the X500: members of a ``vmap`` over seeds, and a
loop over seeds, each against the flight built separately and given that seed.
All on nominal values and illustrative mission numbers.
"""

from __future__ import annotations

import dataclasses
import zlib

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
    Mission,
    SensorSettings,
    Wind,
    quadrotor_system,
    seed_sensors,
    seed_turbulence,
    x500_airframe,
)
from jaxterity.flight.environment import _turbulence_start, add_wind  # noqa: E402
from jaxterity.zoo import x500  # noqa: E402

_AIRFRAME = x500_airframe()
_WIND = Wind(5.0, from_direction=0.8)
_MISSION = Mission(start_time=0.5)
_T = 3.0
_SEEDS = [0, 1, 7]


def _options(t_end=_T):
    return SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=int(t_end * 1000) + 10,
    )


def _system(**kwargs):
    kwargs = {"wind": _WIND, "sensors": SensorSettings(), "mission": _MISSION, **kwargs}
    return quadrotor_system(_AIRFRAME, x500.propulsion(), x500.battery(), **kwargs)


def _end(system, context, t_end=_T):
    """The final state of the body, the pack and the estimator."""
    result = jaxonomy.simulate(
        system.diagram,
        context,
        (0.0, t_end),
        options=_options(t_end),
        postprocess=False,
    )
    final = result.context
    return jnp.concatenate(
        [
            final[system.body.system_id].continuous_state,
            final[system.propulsion.system_id].continuous_state,
            *(
                jnp.ravel(leaf)
                for leaf in jax.tree_util.tree_leaves(
                    final[system.navigation.estimator.system_id].discrete_state
                )
            ),
        ]
    )


def _leaf(context, block):
    return context[block.system_id]


def _wind_diagram(wind=_WIND):
    builder = jaxonomy.DiagramBuilder()
    q = builder.add(Constant(jnp.array([0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0])))
    blocks = add_wind(builder, wind, q.output_ports[0])
    return builder.build(), blocks


def _equal_trees(a, b):
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


# -- the setters on their own ---------------------------------------------------


def test_the_traced_start_is_the_engines_draw_bit_for_bit():
    """The turbulence's start for a traced seed is the engine's for that integer."""
    diagram, blocks = _wind_diagram()
    turbulence = blocks.turbulence
    held = diagram.create_context()[turbulence.system_id].discrete_state
    rng = np.random.default_rng(3)
    seeds = [0, 1, 2, 2**31 - 2] + rng.integers(0, 2**31 - 1, 60).tolist()
    traced = jax.jit(jax.vmap(lambda s: _turbulence_start(held, s)))(jnp.asarray(seeds))
    for i, seed in enumerate(seeds):
        want = turbulence.rng_state_for_seed(int(seed))
        np.testing.assert_array_equal(np.asarray(traced.key[i]), np.asarray(want.key))
        np.testing.assert_array_equal(np.asarray(traced.x[i]), np.asarray(want.x))


@pytest.mark.parametrize(
    "make", [jax.random.PRNGKey, jax.random.key], ids=["raw", "typed"]
)
def test_a_traced_key_seeds_the_turbulence_as_an_eager_one(make):
    diagram, blocks = _wind_diagram()
    context = diagram.create_context()

    def state(seed):
        seeded = seed_turbulence(context, blocks.turbulence, make(seed))
        return _leaf(seeded, blocks.turbulence).discrete_state

    traced = jax.jit(jax.vmap(state))(jnp.asarray(_SEEDS))
    for i, seed in enumerate(_SEEDS):
        _equal_trees(jax.tree_util.tree_map(lambda a: a[i], traced), state(seed))


def test_seed_turbulence_sets_the_stream_and_start_and_nothing_else():
    diagram, blocks = _wind_diagram()
    context = diagram.create_context()
    one = seed_turbulence(context, blocks.turbulence, jax.random.PRNGKey(1))
    again = seed_turbulence(context, blocks.turbulence, jax.random.PRNGKey(1))
    two = seed_turbulence(context, blocks.turbulence, jax.random.PRNGKey(2))
    _equal_trees(
        _leaf(one, blocks.turbulence).discrete_state,
        _leaf(again, blocks.turbulence).discrete_state,
    )
    a = _leaf(one, blocks.turbulence).discrete_state
    b = _leaf(two, blocks.turbulence).discrete_state
    assert not np.array_equal(np.asarray(a.key), np.asarray(b.key))
    assert np.abs(np.asarray(a.x) - np.asarray(b.x)).min() > 0.0
    _equal_trees(
        _leaf(one, blocks.turbulence).parameters,
        _leaf(context, blocks.turbulence).parameters,
    )
    for block in (blocks.wind,):
        _equal_trees(_leaf(one, block).parameters, _leaf(context, block).parameters)


def test_the_gust_stream_is_the_key_folded_with_the_block_name():
    """The documented derivation, written out: a member is its key alone."""
    diagram, blocks = _wind_diagram()
    turbulence = blocks.turbulence
    context = diagram.create_context()
    for seed in _SEEDS:
        key = jax.random.PRNGKey(seed)
        stream = jax.random.fold_in(key, zlib.crc32(b"turbulence") & 0x7FFFFFFF)
        start = jax.random.randint(stream, (), 0, np.iinfo(np.int32).max)
        want = turbulence.rng_state_for_seed(int(start))
        got = _leaf(seed_turbulence(context, turbulence, key), turbulence)
        _equal_trees(got.discrete_state, want)


def test_none_is_the_key_zero():
    diagram, blocks = _wind_diagram()
    context = diagram.create_context()
    _equal_trees(
        _leaf(seed_turbulence(context, blocks.turbulence), blocks.turbulence),
        _leaf(
            seed_turbulence(context, blocks.turbulence, jax.random.PRNGKey(0)),
            blocks.turbulence,
        ),
    )


@pytest.fixture(scope="module")
def flight():
    system = _system()
    return system, system.context()


def _noisy(system):
    nav = system.navigation
    return (nav.gyro, nav.accel, nav.mag, nav.gnss, nav.barometer)


def test_a_traced_key_seeds_the_sensors_as_an_eager_one(flight):
    system, context = flight

    def keys(seed):
        seeded = seed_sensors(context, system.navigation, jax.random.PRNGKey(seed))
        return [_leaf(seeded, b).parameters["noise_key"] for b in _noisy(system)]

    traced = jax.jit(jax.vmap(keys))(jnp.asarray(_SEEDS))
    for i, seed in enumerate(_SEEDS):
        for got, want in zip(traced, keys(seed)):
            np.testing.assert_array_equal(np.asarray(got[i]), np.asarray(want))
    # Each sensor draws from a stream of its own.
    assert len({tuple(np.asarray(k).tolist()) for k in keys(4)}) == len(_noisy(system))


def test_each_sensor_stream_is_the_key_folded_with_its_name(flight):
    system, context = flight
    key = jax.random.PRNGKey(11)
    seeded = seed_sensors(context, system.navigation, key)
    for block in _noisy(system):
        want = jax.random.fold_in(key, zlib.crc32(block.name.encode()) & 0x7FFFFFFF)
        np.testing.assert_array_equal(
            np.asarray(_leaf(seeded, block).parameters["noise_key"]), np.asarray(want)
        )


def test_with_conditions_sets_each_stream_alone(flight):
    system, context = flight
    key = jax.random.PRNGKey(5)
    reference = system.context(key)
    gusts = system.with_conditions(context, gust_key=key)
    _equal_trees(
        _leaf(gusts, system.turbulence).discrete_state,
        _leaf(reference, system.turbulence).discrete_state,
    )
    for block in _noisy(system):
        _equal_trees(_leaf(gusts, block).parameters, _leaf(context, block).parameters)
    noise = system.with_conditions(context, sensor_key=key)
    for block in _noisy(system):
        _equal_trees(_leaf(noise, block).parameters, _leaf(reference, block).parameters)
    _equal_trees(
        _leaf(noise, system.turbulence).discrete_state,
        _leaf(context, system.turbulence).discrete_state,
    )
    assert system.with_conditions(context) is context


def test_with_conditions_refuses_a_key_for_a_stream_the_system_lacks():
    calm = _system(wind=Wind(5.0, turbulence=False), sensors=None)
    context = calm.context()
    with pytest.raises(JaxterityError, match="gust_key"):
        calm.with_conditions(context, gust_key=jax.random.PRNGKey(1))
    with pytest.raises(JaxterityError, match="sensor_key"):
        calm.with_conditions(context, sensor_key=jax.random.PRNGKey(1))


# -- flown ----------------------------------------------------------------------


def _separately(seed, **kwargs):
    """The flight built on its own and given ``seed`` as its run's key."""
    system = _system(**kwargs)
    context = system.context(jax.random.PRNGKey(seed))
    return np.asarray(jax.jit(lambda c: _end(system, c))(context))


def test_a_vmap_over_seeds_matches_the_flights_built_for_them(flight):
    system, context = flight

    def member(seed):
        key = jax.random.PRNGKey(seed)
        return _end(
            system, system.with_conditions(context, gust_key=key, sensor_key=key)
        )

    flown = np.asarray(jax.jit(jax.vmap(member))(jnp.asarray(_SEEDS)))
    separate = np.stack([_separately(seed) for seed in _SEEDS])
    np.testing.assert_allclose(flown, separate, rtol=0, atol=1e-9)
    # The members fly different air and noise.
    for i in range(len(_SEEDS)):
        for j in range(i):
            assert np.abs(flown[i] - flown[j]).max() > 1e-3


def test_a_loop_over_seeds_flies_bit_for_bit_the_flights_built_for_them(flight):
    system, context = flight
    run = jax.jit(lambda c: _end(system, c))
    for seed in _SEEDS:
        key = jax.random.PRNGKey(seed)
        moved = system.with_conditions(context, gust_key=key, sensor_key=key)
        np.testing.assert_array_equal(np.asarray(run(moved)), _separately(seed))


def test_the_same_seed_twice_is_one_flight_and_two_seeds_are_two(flight):
    system, context = flight

    def member(gust_seed, sensor_seed):
        return _end(
            system,
            system.with_conditions(
                context,
                gust_key=jax.random.PRNGKey(gust_seed),
                sensor_key=jax.random.PRNGKey(sensor_seed),
            ),
        )

    flown = np.asarray(
        jax.jit(jax.vmap(member))(jnp.asarray([3, 3, 4, 3]), jnp.asarray([3, 3, 3, 4]))
    )
    np.testing.assert_array_equal(flown[0], flown[1])
    assert np.abs(flown[2] - flown[0]).max() > 1e-3  # another gust stream
    assert np.abs(flown[3] - flown[0]).max() > 1e-3  # another sensor stream


def test_seeds_vary_with_the_other_conditions(flight):
    """A member's seed and its wind and payload set together."""
    system, context = flight

    seeds, speeds, payloads = [2, 9], [3.0, 8.0], [0.0, 0.4]

    def member(seed, speed, payload):
        key = jax.random.PRNGKey(seed)
        moved = system.with_conditions(
            context, wind_speed=speed, payload=payload, gust_key=key, sensor_key=key
        )
        return _end(system, moved)

    flown = np.asarray(
        jax.jit(jax.vmap(member))(*map(jnp.asarray, (seeds, speeds, payloads)))
    )
    for i, (seed, speed, payload) in enumerate(zip(seeds, speeds, payloads)):
        mass = _AIRFRAME.mass + payload
        plant = _AIRFRAME._replace(
            robot=_AIRFRAME.robot.with_parameters({"x500.mass": mass}), mass=mass
        )
        separate = _separately(
            seed, wind=dataclasses.replace(_WIND, speed=speed), plant=plant
        )
        np.testing.assert_allclose(flown[i], separate, rtol=0, atol=1e-9)


def test_a_hand_built_diagram_flies_one_gust_history_per_key():
    """The public blocks without ``quadrotor_system``: the air at a fixed point,
    its filters' state after 2 s of gusts."""
    diagram, blocks = _wind_diagram()
    context = diagram.create_context()
    options = SimulatorOptions(math_backend="jax", max_major_steps=2100)

    def air(diagram, context, turbulence):
        result = jaxonomy.simulate(
            diagram, context, (0.0, 2.0), options=options, postprocess=False
        )
        return result.context[turbulence.system_id].discrete_state.x

    def member(seed):
        key = jax.random.PRNGKey(seed)
        seeded = seed_turbulence(context, blocks.turbulence, key)
        return air(diagram, seeded, blocks.turbulence)

    flown = np.asarray(jax.jit(jax.vmap(member))(jnp.asarray(_SEEDS)))
    for i, seed in enumerate(_SEEDS):
        other, its = _wind_diagram()
        seeded = seed_turbulence(
            other.create_context(), its.turbulence, jax.random.PRNGKey(seed)
        )
        separate = np.asarray(air(other, seeded, its.turbulence))
        np.testing.assert_allclose(flown[i], separate, rtol=0, atol=1e-12)
    assert np.abs(flown[1] - flown[0]).max() > 0.1
