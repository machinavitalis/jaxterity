# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The flight MCP tools: JSON in, a simulated flight's answer out."""

from __future__ import annotations

import asyncio
import json

import pytest

from jaxterity.errors import JaxterityError
from jaxterity.mcp.flight_tools import (
    FLIGHT_TOOLS,
    flight_x500_calibration,
    flight_x500_hover_power,
    flight_x500_mission,
    flight_x500_response,
)

pytest.importorskip("mujoco")


def test_a_step_reports_a_settled_unsaturated_flight():
    out = flight_x500_response([1.0, 0.0, 0.0], yaw_deg=30.0, duration_s=4.0)
    assert json.loads(json.dumps(out)) == out  # plain JSON
    assert 0.0 < out["settling_time_s"] < 3.0
    assert 0.0 <= out["overshoot_fraction"] < 0.15
    assert out["final_error_m"] < 0.02 and not out["saturated"]
    assert out["final_yaw_deg"] == pytest.approx(30.0, abs=2.0)
    assert "nominal" in out["vehicle"]


def test_a_hover_has_no_step_to_settle_and_wind_moves_it():
    still = flight_x500_response([0.0, 0.0, 0.0], duration_s=1.0)
    assert still["settling_time_s"] is None and still["overshoot_fraction"] is None
    assert still["max_error_m"] < 1e-6
    windy = flight_x500_response(
        [0.0, 0.0, 0.0], duration_s=1.0, wind_mps=[3.0, 0.0, 0.0]
    )
    assert windy["max_error_m"] > 0.01


def test_bad_requests_are_refused():
    with pytest.raises(JaxterityError, match="position_m"):
        flight_x500_response([1.0, 0.0])
    with pytest.raises(JaxterityError, match="duration_s"):
        flight_x500_response([1.0, 0.0, 0.0], duration_s=1e6)
    for heading in (float("nan"), float("inf")):
        with pytest.raises(JaxterityError, match="yaw_deg"):
            flight_x500_response([1.0, 0.0, 0.0], yaw_deg=heading, duration_s=0.1)


def test_the_server_registers_the_flight_tool():
    pytest.importorskip("fastmcp")
    from jaxterity.mcp import server

    names = {t.name for t in asyncio.run(server.build_server().list_tools())}
    assert {fn.__name__ for fn in FLIGHT_TOOLS} <= names


def test_the_hover_power_tool_reports_the_hover_point_and_endurance():
    out = flight_x500_hover_power()
    assert out["power_w"] == pytest.approx(
        out["pack_voltage_v"] * out["pack_current_a"]
    )
    assert 600.0 < out["endurance_s"] < 900.0
    high = flight_x500_hover_power(field_elevation_m=3000.0)
    assert high["air_density_kg_m3"] < out["air_density_kg_m3"]
    assert high["rotor_speed_rad_s"] > out["rotor_speed_rad_s"]
    assert high["endurance_s"] < out["endurance_s"]
    with pytest.raises(JaxterityError, match="soc_end"):
        flight_x500_hover_power(soc=0.5, soc_end=0.6)
    with pytest.raises(JaxterityError, match="field_elevation_m"):
        flight_x500_hover_power(field_elevation_m=float("nan"))


def test_the_mission_tool_returns_the_record_of_a_flight_given_up():
    # A pack just over the reserve: it takes off, crosses it and lands.
    out = flight_x500_mission(soc=0.3003, wind_mps=4.0, duration_s=6.0)
    assert json.loads(json.dumps(out)) == out  # plain JSON
    assert [e["cause"] for e in out["transitions"]] == [
        "START",
        "BATTERY_LOW",
        "TOUCHDOWN",
    ]
    assert out["landed"] and not out["saturated"]
    assert out["distance_from_home_m"] < 0.5 and out["max_height_m"] < 0.5
    assert out["final_soc"] < 0.3
    assert "simulated" in out["vehicle"]


def test_the_mission_tool_takes_waypoints_and_a_gnss_dropout():
    out = flight_x500_mission(
        waypoints_m=[[5.0, 0.0, 10.0]],
        gnss_dropout_s=[3.0, 100.0],
        duration_s=12.0,
    )
    causes = {e["cause"]: e["time_s"] for e in out["transitions"]}
    assert causes["GNSS_LOST"] == pytest.approx(4.0, abs=0.1)
    assert causes["GNSS_TIMEOUT"] == pytest.approx(11.0, abs=0.1)
    assert not out["landed"] and out["max_height_m"] > 3.0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"duration_s": 1e4}, "duration_s"),
        ({"soc": 0.0}, "soc"),
        ({"wind_mps": 40.0}, "wind_mps"),
        ({"gnss_dropout_s": [5.0, 1.0]}, "gnss_dropout_s"),
        ({"waypoints_m": [[1.0, 2.0]]}, "waypoints_m"),
        ({"geofence_radius_m": -1.0}, "geofence_radius"),
    ],
)
def test_the_mission_tool_refuses_bad_requests(arguments, message):
    with pytest.raises(JaxterityError, match=message):
        flight_x500_mission(**{"duration_s": 1.0, **arguments})


def test_the_calibration_tool_fits_what_it_planted():
    out = flight_x500_calibration(
        thrust_constant=0.95,
        torque_constant=1.1,
        motor_inertia=1.3,
        drag_coefficient=1.5,
        inertia=1.1,
        pack_resistance=1.2,
        seed=3,
    )
    assert json.loads(json.dumps(out)) == out  # plain JSON
    assert len(out["parameters"]) == 8 and out["warnings"] == []
    for name, row in out["parameters"].items():
        assert row["fitted"] == pytest.approx(row["planted"], rel=0.03), name
        low, high = row["interval95"]
        assert low < row["fitted"] < high
    nominal = out["parameters"]["inertia_xx"]["planted"] / 1.1
    assert nominal == pytest.approx(0.02389094, rel=1e-6)
    for error, value in out["held_out"]["fitted"].items():
        assert value < out["held_out"]["nominal"][error], error
    assert "no real vehicle" in out["vehicle"]
    with pytest.raises(JaxterityError, match="drag_coefficient"):
        flight_x500_calibration(drag_coefficient=3.0)
    with pytest.raises(JaxterityError, match="inertia"):
        flight_x500_calibration(inertia=float("nan"))
    with pytest.raises(JaxterityError, match="seed"):
        flight_x500_calibration(seed=-1)
