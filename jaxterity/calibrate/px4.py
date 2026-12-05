# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A PX4 flight log as the telemetry the multirotor recipe takes.

:func:`px4_telemetry` maps arrays laid out as PX4's logged topics, so it needs
no log file; :func:`read_ulog` reads those arrays from a ULog file with the
optional ``pyulog`` package.

Topics read (the field names are PX4's; times are ``timestamp``, µs):

==================== ========================================= ===================
topic                fields                                    telemetry
==================== ========================================= ===================
sensor_combined      gyro_rad[0..2] (rad/s, front-right-down)  gyro
sensor_combined      accelerometer_m_s2[0..2],                 accel
                     accelerometer_timestamp_relative
vehicle_attitude     q[0..3] (w, x, y, z; body to NED)         attitude
vehicle_local_       x, y, z, vx, vy, vz (north-east-down);    position, velocity
position             xy_valid, z_valid, v_xy_valid, v_z_valid
battery_status       voltage_v, current_a, remaining           pack_voltage,
                                                               pack_current, soc
esc_status           esc[i].esc_rpm, esc[i].esc_current,       rotor_speed,
                     esc[i].actuator_function, esc_count       motor_current
vehicle_air_data     rho (kg/m^3)                              air_density
==================== ========================================= ===================

All are interpolated onto the times of ``sensor_combined``, over the stretch
every topic covers, leaving out where a topic has a gap (more than 2.5 of its
usual intervals, and more than 0.05 s). ``esc_status`` and ``vehicle_air_data``
may be absent; the recipe then says what it cannot determine.

``sensor_combined`` must be logged at 200 Hz or more and ``esc_status`` at 50 Hz
or more (100 Hz for winding currents). PX4's default log records ``esc_status``
at 10 Hz: fly with the logger's high-rate profile (``SDLOG_PROFILE``).

Crop the log to the flight with ``span``.

Not tested on a log from a flight: the mapping is tested on arrays laid out as
these topics, made from simulated flights.

Frame
-----
PX4's north-east-down world and front-right-down body, turned into the flight
package's x north, y west, z up and front, left, up.

Units
-----
SI.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..data.schema import MultirotorTelemetry
from ..errors import CalibrationError
from ..flight.environment import frd_to_body, ned_to_world, px4_attitude_to_world

#: The topics :func:`px4_telemetry` reads, and whether it can do without one.
PX4_TOPICS: dict[str, bool] = {
    "sensor_combined": False,
    "vehicle_attitude": False,
    "vehicle_local_position": False,
    "battery_status": False,
    "esc_status": True,
    "vehicle_air_data": True,
}
_RPM = 2.0 * np.pi / 60.0
# The slowest logging taken, Hz, with 5 % for a logger's jitter.
_IMU_RATE = 200.0
_ESC_RATE = 50.0
_CURRENT_RATE = 100.0
_SLACK = 0.95
_NO_RELATIVE_TIME = 2147483647


def _field(topics, topic, name) -> np.ndarray:
    try:
        return np.asarray(topics[topic][name], dtype=float)
    except KeyError:
        raise CalibrationError(
            f"px4_telemetry: topic {topic!r} has no field {name!r}."
        ) from None


def _stack(topics, topic, name, width) -> np.ndarray:
    return np.stack(
        [_field(topics, topic, f"{name}[{i}]") for i in range(width)], axis=1
    )


def _series(topics, topic, time, values, valid=None):
    """``(time in s, values)`` with invalid rows dropped and times increasing."""
    values = np.asarray(values, dtype=float).reshape(len(time), -1)
    keep = np.all(np.isfinite(values), axis=1)
    if valid is not None:
        keep &= valid
    time, values = np.asarray(time, dtype=float)[keep] * 1e-6, values[keep]
    time, first = np.unique(time, return_index=True)
    if time.size < 2:
        raise CalibrationError(
            f"px4_telemetry: topic {topic!r} has fewer than 2 valid samples."
        )
    return time, values[first]


def _rate(series) -> float:
    return float(1.0 / np.median(np.diff(series[0])))


def _in_gap(clock, series) -> np.ndarray:
    """Which instants of ``clock`` fall inside a gap of one of the ``series``."""
    inside = np.zeros(clock.size, dtype=bool)
    for time, _ in series:
        steps = np.diff(time)
        for k in np.flatnonzero(steps > max(2.5 * np.median(steps), 0.05)):
            inside |= (clock > time[k]) & (clock < time[k + 1])
    return inside


def _on(clock, series) -> np.ndarray:
    time, values = series
    return np.stack(
        [np.interp(clock, time, values[:, i]) for i in range(values.shape[1])], axis=1
    )


def px4_telemetry(
    topics: dict,
    *,
    n_rotors: int = 4,
    winding_current: bool = False,
    span: tuple[float, float] | None = None,
) -> MultirotorTelemetry:
    """PX4 topics as :class:`~jaxterity.data.MultirotorTelemetry`.

    Args
    ----
    topics : dict
        ``{topic: {field: array}}``, the fields named as ``pyulog`` names them
        (``"gyro_rad[0]"``, ``"esc[0].esc_rpm"``), as :func:`read_ulog` returns.
    n_rotors : int
        Motors, numbered as PX4 numbers them, which is the airframe's rotor
        order for a quadrotor in X.
    winding_current : bool
        True if ``esc_current`` is the motor's winding (phase) current. PX4 does
        not say which current a speed controller reports, and many report what
        they draw from the pack, which the recipe cannot use; by default it is
        left out. Left out with a warning where ``esc_status`` is below 100 Hz.
    span : (float, float) or None
        Keep this stretch, in seconds from the log's first ``sensor_combined``
        sample: the flight, without the ground at either end. None keeps all.

    Returns
    -------
    MultirotorTelemetry
        Times in seconds from its first sample; ``sample_rate_hz`` from the
        median interval of ``sensor_combined``. Without ``vehicle_air_data`` or
        ``esc_status`` those channels are ``None``.

    Raises
    ------
    CalibrationError
        If a needed topic or field is absent, a topic has no valid samples or
        is logged too slowly, or the topics share no stretch of time with
        ``span``.

    Frame
    -----
    in: north-east-down, front-right-down; out: x north, y west, z up.

    Units
    -----
    SI.
    """
    needs = {
        "sensor_combined": "the gyro and accelerometer",
        "vehicle_attitude": "the attitude",
        "vehicle_local_position": "position and velocity",
        "battery_status": "pack voltage, current and charge",
    }
    for topic, what in needs.items():
        if topic not in topics:
            raise CalibrationError(
                f"px4_telemetry: the log has no {topic!r} topic, needed for {what}."
            )

    stamp = _field(topics, "sensor_combined", "timestamp")
    gyro = _series(
        topics,
        "sensor_combined",
        stamp,
        _stack(topics, "sensor_combined", "gyro_rad", 3),
    )
    relative = np.asarray(
        topics["sensor_combined"].get(
            "accelerometer_timestamp_relative", np.zeros(stamp.size)
        ),
        dtype=float,
    )
    accel = _series(
        topics,
        "sensor_combined",
        stamp + np.where(relative == _NO_RELATIVE_TIME, 0.0, relative),
        _stack(topics, "sensor_combined", "accelerometer_m_s2", 3),
        valid=relative != _NO_RELATIVE_TIME,
    )
    if _rate(gyro) < _SLACK * _IMU_RATE:
        raise CalibrationError(
            f"px4_telemetry: 'sensor_combined' is logged at {_rate(gyro):.0f} Hz; "
            f"{_IMU_RATE:.0f} Hz or more is needed."
        )

    q = _stack(topics, "vehicle_attitude", "q", 4)
    # q and -q are one attitude: keep to one sign, or interpolation passes
    # through nothing between them.
    flips = np.cumprod(
        np.concatenate([[1.0], np.where(np.sum(q[1:] * q[:-1], 1) < 0, -1.0, 1.0)])
    )
    attitude = _series(
        topics,
        "vehicle_attitude",
        _field(topics, "vehicle_attitude", "timestamp"),
        q * flips[:, None],
    )

    name = "vehicle_local_position"
    when = _field(topics, name, "timestamp")

    def valid(*flags):
        out = np.ones(when.size, dtype=bool)
        for flag in flags:
            if flag in topics[name]:
                out &= np.asarray(topics[name][flag]).astype(bool)
        return out

    position = _series(
        topics,
        name,
        when,
        np.stack([_field(topics, name, a) for a in ("x", "y", "z")], 1),
        valid("xy_valid", "z_valid"),
    )
    velocity = _series(
        topics,
        name,
        when,
        np.stack([_field(topics, name, a) for a in ("vx", "vy", "vz")], 1),
        valid("v_xy_valid", "v_z_valid"),
    )

    # PX4 marks an unknown voltage 0 and an unknown current or charge -1.
    when = _field(topics, "battery_status", "timestamp")
    voltage, current, charge = (
        _field(topics, "battery_status", f)
        for f in ("voltage_v", "current_a", "remaining")
    )
    battery = _series(
        topics,
        "battery_status",
        when,
        np.stack([voltage, current, charge], 1),
        valid=(voltage > 0.0) & (current != -1.0) & (charge >= 0.0),
    )

    series = [gyro, accel, attitude, position, velocity, battery]
    rpm = amps = None
    if "esc_status" in topics:
        esc = _esc(topics, n_rotors)
        when = _field(topics, "esc_status", "timestamp")
        rpm = _series(topics, "esc_status", when, esc[0])
        series.append(rpm)
        if _rate(rpm) < _SLACK * _ESC_RATE:
            raise CalibrationError(
                f"px4_telemetry: 'esc_status' is logged at {_rate(rpm):.0f} Hz; "
                f"{_ESC_RATE:.0f} Hz or more is needed. Fix: fly with the logger's "
                "high-rate profile (SDLOG_PROFILE), or take 'esc_status' out of "
                "topics to fit the pack resistance alone."
            )
        if winding_current and _rate(rpm) < _SLACK * _CURRENT_RATE:
            warnings.warn(
                f"px4_telemetry: 'esc_status' is logged at {_rate(rpm):.0f} Hz, "
                f"below the {_CURRENT_RATE:.0f} Hz winding currents need; they are "
                "left out.",
                stacklevel=2,
            )
        elif winding_current:
            amps = _series(topics, "esc_status", when, esc[1])
            series.append(amps)
    else:
        warnings.warn(
            "px4_telemetry: the log has no 'esc_status' topic, so there are no "
            "shaft speeds or motor currents.",
            stacklevel=2,
        )
    density = None
    if "vehicle_air_data" in topics:
        when = _field(topics, "vehicle_air_data", "timestamp")
        rho = _field(topics, "vehicle_air_data", "rho")
        density = _series(topics, "vehicle_air_data", when, rho, valid=rho > 0.0)
        series.append(density)
    else:
        warnings.warn(
            "px4_telemetry: the log has no 'vehicle_air_data' topic, so there is "
            "no air density.",
            stacklevel=2,
        )

    start = max(t[0] for t, _ in series)
    stop = min(t[-1] for t, _ in series)
    clock = gyro[0][(gyro[0] >= start) & (gyro[0] <= stop)]
    if span is not None:
        first, last = (float(v) for v in span)
        if not first < last:
            raise CalibrationError(
                f"px4_telemetry: span must be (start, end) with start < end, got "
                f"{tuple(span)}."
            )
        since = clock - gyro[0][0]
        # Half a microsecond: the log's own resolution.
        clock = clock[(since >= first - 5e-7) & (since <= last + 5e-7)]
    inside = _in_gap(clock, series)
    if inside.any():
        lost = inside.sum() / _rate(gyro)
        warnings.warn(
            f"px4_telemetry: {lost:.1f} s left out where a topic has a gap.",
            stacklevel=2,
        )
        clock = clock[~inside]
    if clock.size < 2:
        raise CalibrationError(
            "px4_telemetry: the topics share no stretch of time (they cover "
            f"{start:.3f} to {stop:.3f} s, span {span})."
        )

    quat = _on(clock, attitude)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    pack = _on(clock, battery)
    return MultirotorTelemetry(
        time=(clock - clock[0]).astype(np.float64),
        sample_rate_hz=float(1.0 / np.median(np.diff(clock))),
        accel=np.asarray(frd_to_body(_on(clock, accel))),
        gyro=np.asarray(frd_to_body(_on(clock, gyro))),
        attitude=np.asarray(px4_attitude_to_world(quat)),
        velocity=np.asarray(ned_to_world(_on(clock, velocity))),
        position=np.asarray(ned_to_world(_on(clock, position))),
        pack_voltage=pack[:, 0],
        pack_current=pack[:, 1],
        soc=pack[:, 2],
        rotor_speed=None if rpm is None else _on(clock, rpm),
        motor_current=None if amps is None else _on(clock, amps),
        air_density=None if density is None else _on(clock, density)[:, 0],
    )


def _esc(topics, n_rotors) -> tuple[np.ndarray, np.ndarray]:
    """Shaft speeds (rad/s) and currents (A) in motor order, one row a message."""
    log = topics["esc_status"]
    rows = _field(topics, "esc_status", "timestamp").size
    entries = n_rotors
    if "esc_count" in log:
        entries = max(int(np.max(log["esc_count"])), n_rotors)
    speed = np.full((rows, n_rotors), np.nan)
    current = np.full((rows, n_rotors), np.nan)
    found = set()
    for i in range(entries):
        if f"esc[{i}].esc_rpm" not in log:
            continue
        # actuator_function 101 is Motor 1; without it the entries are in order.
        function = np.asarray(log.get(f"esc[{i}].actuator_function", [0]))
        used = function[function > 0]
        motor = int(used[0]) - 101 if used.size else i
        if not 0 <= motor < n_rotors:
            continue
        found.add(motor)
        speed[:, motor] = np.abs(_field(topics, "esc_status", f"esc[{i}].esc_rpm"))
        current[:, motor] = _field(topics, "esc_status", f"esc[{i}].esc_current")
    missing = sorted(set(range(n_rotors)) - found)
    if missing:
        raise CalibrationError(
            "px4_telemetry: topic 'esc_status' reports no motor "
            f"{', '.join(str(m + 1) for m in missing)}."
        )
    return speed * _RPM, current


def read_ulog(path) -> dict:
    """The topics of :data:`PX4_TOPICS` in a ULog file.

    Needs the optional ``pyulog`` package (``pip install jaxterity[ulog]``). Not
    tested against a log from a flight.

    Args
    ----
    path : str or path-like
        A ``.ulg`` file.

    Returns
    -------
    dict
        ``{topic: {field: array}}``, the first instance of each topic present.

    Raises
    ------
    CalibrationError
        If ``pyulog`` is not installed.

    Frame
    -----
    as logged.

    Units
    -----
    as logged.
    """
    try:
        from pyulog import ULog  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CalibrationError(
            "read_ulog needs the optional pyulog package. Fix: pip install "
            "'jaxterity[ulog]', or pass px4_telemetry the topics' arrays."
        ) from exc
    log = ULog(str(path), message_name_filter_list=list(PX4_TOPICS))
    return {data.name: dict(data.data) for data in log.data_list if data.multi_id == 0}


__all__ = ["PX4_TOPICS", "px4_telemetry", "read_ulog"]
