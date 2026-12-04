# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""The flight MCP tool: JSON in, a flight's response out."""

from __future__ import annotations

import asyncio
import json

import pytest

from jaxterity.errors import JaxterityError
from jaxterity.mcp.flight_tools import (
    FLIGHT_TOOLS,
    flight_x500_hover_power,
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
