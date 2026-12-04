# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The air around the electric X500: frames, shear, turbulence, gusts.

Position-hold bounds are on nominal values: the only force the wind puts on this
airframe is its rotors' drag (there is no body drag).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jaxonomy
import numpy as np
import pytest
from jaxonomy import SimulatorOptions
from jaxonomy.library import Constant
from jaxonomy.simulation.types import ResultsMode, ResultsOptions

from jaxterity.errors import JaxterityError
from jaxterity.flight import (
    Gust,
    Wind,
    WindAtVehicle,
    enu_to_world,
    quadrotor_system,
    turbulence_parameters,
    x500_airframe,
)
from jaxterity.testing.determinism import assert_deterministic
from jaxterity.zoo import x500

pytest.importorskip("mujoco")

_HEIGHT = 10.0
_HOVER = [0.0, 0.0, _HEIGHT]
_NORTHEAST = math.pi / 4


def _options(t_end, **kwargs):
    return SimulatorOptions(
        math_backend="jax",
        ode_solver_method="rk4",
        max_minor_step_size=1e-3,
        max_major_steps=int(t_end * 1000) + 10,
        **kwargs,
    )


def _system(**kwargs):
    return quadrotor_system(
        x500_airframe(),
        x500.propulsion(),
        x500.battery(),
        position_setpoint=_HOVER,
        q0=[*_HOVER, 1.0, 0.0, 0.0, 0.0],
        **kwargs,
    )


def _fly(system, t_end, key=None):
    result = jaxonomy.simulate(
        system.diagram,
        system.context(key),
        (0.0, t_end),
        options=_options(t_end, buffer_length=40_000),
        recorded_signals={
            "q": system.body.output_ports[0],
            "wind": system.wind.output_ports[0],
            "saturation": system.allocator.output_ports[1],
        },
    )
    assert np.asarray(result.time)[-1] == pytest.approx(t_end)
    return np.asarray(result.time), {
        k: np.asarray(v) for k, v in result.outputs.items()
    }


# --- frames and the parts -------------------------------------------------------


def test_east_north_up_becomes_north_west_up():
    np.testing.assert_array_equal(
        enu_to_world(jnp.eye(3)),
        # east is −y (west is +y), north is +x, up stays up
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    )
    # A wind is named for where it comes from.
    for bearing, blows in (
        (0.0, [-5.0, 0.0, 0.0]),  # northerly: toward the south, −x
        (math.pi / 2, [0.0, 5.0, 0.0]),  # easterly: toward the west, +y
        (3 * math.pi / 2, [0.0, -5.0, 0.0]),  # westerly: toward the east
    ):
        wind = Wind(speed=5.0, from_direction=bearing)
        np.testing.assert_allclose(wind.steady(10.0), blows, atol=1e-12)
    shear = Wind(speed=5.0)
    assert float(jnp.linalg.norm(shear.steady(0.0))) == 0.0
    assert float(jnp.linalg.norm(shear.steady(40.0))) == pytest.approx(
        5.0 * 4.0 ** (1.0 / 7.0)
    )


def test_the_wind_at_the_vehicle_adds_shear_turbulence_and_gust_in_their_axes():
    """A westerly blows east: along it is east, across it (left) is north."""
    wind = Wind(speed=5.0, from_direction=3 * math.pi / 2, gust=Gust(1.0))
    builder = jaxonomy.DiagramBuilder()
    mix = builder.add(WindAtVehicle(wind, turbulence=True, gust=True))
    for value, port in zip(
        (
            jnp.array([0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0]),
            jnp.array([1.0, 2.0, 3.0]),  # along, left, up
            jnp.asarray(0.5),
        ),
        mix.input_ports,
    ):
        source = builder.add(Constant(value, name=f"in_{port.name}"))
        builder.connect(source.output_ports[0], port)
    diagram = builder.build()
    got = mix.output_ports[0].eval(diagram.create_context())
    # east 5 + 1 + 0.5 (world −y), north 2 (world +x), up 3
    np.testing.assert_allclose(got, [2.0, -6.5, 3.0], atol=1e-12)


def test_the_turbulence_takes_the_low_altitude_values():
    parameters = turbulence_parameters(Wind(speed=5.0))
    at_twenty_feet = 5.0 * (6.096 / 10.0) ** (1.0 / 7.0)
    assert parameters["sigma_w"] == pytest.approx(0.1 * at_twenty_feet)
    assert parameters["length_w"] == pytest.approx(10.0)  # the nominal height
    assert parameters["sigma_u"] > parameters["sigma_w"]
    assert parameters["airspeed"] == pytest.approx(5.0)
    assert turbulence_parameters(Wind(speed=0.0))["airspeed"] == 1.0


def test_bad_wind_settings_are_refused():
    with pytest.raises(JaxterityError, match="speed"):
        Wind(speed=-1.0)
    with pytest.raises(JaxterityError, match="nominal_height"):
        Wind(speed=1.0, nominal_height=0.0)


@pytest.mark.parametrize(
    ("setting", "change"),
    [
        (Wind, {"speed": math.inf}),
        (Wind, {"speed": 1.0, "from_direction": math.nan}),
        (Wind, {"speed": 1.0, "exponent": -0.1}),
        (Wind, {"speed": 1.0, "roughness_length": 0.0}),
        (Wind, {"speed": 1.0, "law": "linear"}),
        (Gust, {"amplitude": math.nan}),
        (Gust, {"amplitude": 3.0, "length": 0.0}),
        (Gust, {"amplitude": 3.0, "start_time": math.inf}),
        (Gust, {"amplitude": 3.0, "from_direction": math.nan}),
        (Gust, {"amplitude": 3.0, "airspeed": 0.0}),
    ],
)
def test_wind_and_gust_values_out_of_range_are_refused(setting, change):
    with pytest.raises(JaxterityError, match=list(change)[-1]):
        setting(**change)


def test_every_port_of_the_new_blocks_has_a_unit():
    system = _system(wind=Wind(speed=5.0, gust=Gust(2.0)))
    for block in (
        system.wind,
        system.turbulence,
        system.gust,
        system.air,
        system.propulsion,
        system.speed_controller,
    ):
        for port in (*block.input_ports, *block.output_ports):
            if port.name == "q":  # metres and a quaternion together
                continue
            assert port.units is not None, (block.name, port.name)


# --- flying ---------------------------------------------------------------------


def test_a_westerly_carries_the_vehicle_east_until_the_integrator_holds_it():
    system = _system(
        wind=Wind(speed=5.0, from_direction=3 * math.pi / 2, turbulence=False)
    )
    time, out = _fly(system, 15.0)
    np.testing.assert_allclose(out["wind"][0], [0.0, -5.0, 0.0], atol=1e-9)
    y = out["q"][:, 1]
    assert y.min() < -0.05  # pushed toward the east (−y)
    assert y.max() < 0.05
    assert abs(y[-1]) < 0.01
    assert np.abs(out["q"][:, 0]).max() < 1e-6


def test_a_discrete_gust_arrives_in_its_shape_and_the_vehicle_holds():
    system = _system(
        wind=Wind(
            speed=0.0,
            turbulence=False,
            gust=Gust(amplitude=4.0, length=20.0, airspeed=5.0, start_time=0.5),
        )
    )
    time, out = _fly(system, 8.0)
    north = -out["wind"][:, 0]  # a northerly gust blows toward −x
    for moment, want in ((0.4, 0.0), (2.5, 2.0), (4.5, 4.0), (7.0, 4.0)):
        assert np.interp(moment, time, north) == pytest.approx(want, abs=1e-3)
    assert 0.03 < np.abs(out["q"][:, :3] - np.array(_HOVER)).max() < 0.2
    assert not np.any(out["saturation"])


@pytest.fixture(scope="module")
def windy():
    return _system(wind=Wind(speed=5.0, from_direction=_NORTHEAST))


def test_position_hold_in_wind_and_turbulence_across_32_keys(windy):
    """A 5 m/s north-easterly at the hover height, with Dryden turbulence: over
    20 s, starting when the wind does, no key leaves 0.3 m of the setpoint and
    none has an rms error over 0.1 m."""
    t_end = 20.0
    contexts = [windy.context(jax.random.PRNGKey(seed)) for seed in range(32)]
    batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *contexts)

    def run(context):
        result = jaxonomy.simulate(
            windy.diagram,
            context,
            (0.0, t_end),
            options=_options(t_end),
            recorded_signals={
                "q": windy.body.output_ports[0],
                "wind": windy.wind.output_ports[0],
            },
            results_options=ResultsOptions(
                mode=ResultsMode.fixed_interval, fixed_results_interval=0.02
            ),
            postprocess=False,
        )
        return result.time, result.outputs["q"], result.outputs["wind"]

    time, q, wind = map(np.asarray, jax.jit(jax.vmap(run))(batch))
    assert time.shape == (32, 1001)
    np.testing.assert_allclose(time[:, -1], t_end)
    error = np.linalg.norm(q[:, :, :3] - np.array(_HOVER), axis=2)
    assert error.max() < 0.3
    assert np.sqrt(np.mean(error**2, axis=1)).max() < 0.1
    # The keys do draw different air, of the stated strength.
    mean = wind.mean(axis=(0, 1))
    assert np.linalg.norm(mean[:2]) == pytest.approx(5.0, abs=0.2)
    assert mean[0] < -3.0 and mean[1] > 3.0  # toward the south-west
    sigma = turbulence_parameters(Wind(speed=5.0))["sigma_w"]
    assert wind[:, :, 2].std() == pytest.approx(sigma, rel=0.1)
    assert len({row.tobytes() for row in q}) == 32


def test_one_key_gives_one_run(windy):
    def run(seed):
        return _fly(windy, 1.0, jax.random.PRNGKey(seed))[1]["q"]

    assert_deterministic(lambda: run(3), label="X500 in turbulence")
    assert not np.array_equal(run(3)[-1], run(4)[-1])


@pytest.mark.parametrize(
    "calm",
    [Wind(0.0), Wind(0.0, turbulence=False), Wind(0.0, gust=Gust(0.0))],
    ids=["turbulence", "steady", "gust"],
)
def test_a_wind_of_nothing_is_the_base_flight_bit_for_bit(calm):
    base = _system()
    other = _system(wind=calm)
    for key in (None, jax.random.PRNGKey(5)):
        want = _fly(base, 1.0, key)[1]["q"]
        np.testing.assert_array_equal(_fly(other, 1.0, key)[1]["q"], want)
