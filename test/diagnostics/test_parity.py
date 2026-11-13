# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""ParityReport — RMS/peak per quantity, suggested perturbations."""

from __future__ import annotations

import numpy as np
import pytest

from jaxterity.diagnostics import ParityReport, parity_report


def test_identical_trajectories_have_zero_residual():
    rng = np.random.default_rng(0)
    sim = {"q": rng.standard_normal((20, 3)), "qd": rng.standard_normal((20, 3))}
    real = {k: v.copy() for k, v in sim.items()}
    rep = parity_report(sim, real)
    assert rep.quantities == ("q", "qd")
    assert rep.n_samples == 20
    assert rep.rms["q"] == 0.0
    assert rep.peak["q"] == 0.0
    assert rep.ok(rms_threshold=1e-9)


def test_perturbed_trajectory_reports_nontrivial_rms():
    rng = np.random.default_rng(1)
    sim = {"q": np.zeros((50, 2))}
    real = {"q": 0.1 * rng.standard_normal((50, 2))}
    rep = parity_report(sim, real)
    assert rep.rms["q"] > 0.05
    assert rep.peak["q"] > 0.05
    assert not rep.ok(rms_threshold=1e-3)


def test_key_mismatch_raises():
    with pytest.raises(ValueError, match="share keys"):
        parity_report({"q": np.zeros(5)}, {"qd": np.zeros(5)})


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        parity_report({"q": np.zeros((5, 2))}, {"q": np.zeros((5, 3))})


def test_suggested_perturbations_from_sensitivity():
    """A scalar parameter with non-zero sensitivity gets a perturbation suggestion."""
    sim = {"q": np.zeros((10, 1))}
    real = {"q": np.ones((10, 1)) * 0.5}  # constant offset of 0.5
    # Sensitivity: dq/dp = 1 everywhere — to close the gap we need to push p by 0.5.
    sens = {"p": {"q": np.ones((10, 1))}}
    rep = parity_report(sim, real, sensitivities=sens)
    assert "p" in rep.suggested_perturbations
    assert rep.suggested_perturbations["p"] == pytest.approx(0.5, abs=1e-9)


def test_per_quantity_rms_threshold():
    rep = ParityReport(
        quantities=("q", "qd"),
        rms={"q": 0.001, "qd": 0.05},
        peak={"q": 0.002, "qd": 0.1},
        n_samples=10,
    )
    assert rep.ok({"q": 0.01, "qd": 0.1})
    assert not rep.ok({"q": 0.01, "qd": 0.01})


def test_summary_is_multi_line_and_includes_each_quantity():
    rep = ParityReport(
        quantities=("q", "qd"),
        rms={"q": 1.2e-3, "qd": 3.4e-4},
        peak={"q": 2.1e-3, "qd": 5.6e-4},
        n_samples=42,
    )
    text = rep.summary()
    assert "ParityReport over 42 samples" in text
    assert "q " in text and "qd " in text


# --- a log against a model: a band per signal and the time they part --------------


def _log_and_model():
    """A 10 s log at 100 Hz, and a model on its own (solver-like) time base that
    tracks it, then parts from it at t = 6 s with a ramp of 1 unit/s."""
    t_log = np.arange(0.0, 10.0, 0.01)
    q_log = np.sin(t_log)
    t_sim = np.sort(
        np.concatenate([[0.0, 10.0], np.random.default_rng(0).uniform(0, 10, 3000)])
    )
    q_sim = np.sin(t_sim) + np.clip(t_sim - 6.0, 0.0, None)
    v_log = np.cos(t_log)
    v_sim = np.cos(t_sim)
    return t_log, {"q": q_log, "qd": v_log}, t_sim, {"q": q_sim, "qd": v_sim}


def test_a_log_and_a_model_part_where_the_error_first_leaves_its_band():
    t_log, logged, t_sim, model = _log_and_model()
    rep = parity_report(
        model, logged, time=t_log, sim_time=t_sim, bands={"q": 0.505, "qd": 0.5}
    )
    # the model was resampled onto the log's time base, one error per signal
    assert rep.n_samples == t_log.size and rep.quantities == ("q", "qd")
    assert rep.bands == {"q": 0.505, "qd": 0.5}
    # |error| = t - 6 > 0.505 first at t = 6.51 s, on the log's own samples
    assert rep.first_exceedance["q"] == pytest.approx(6.51, abs=1e-9)
    assert rep.first_exceedance["qd"] is None
    assert rep.within_band() == {"q": rep.rms["q"] <= 0.505, "qd": True}
    assert rep.parted_at == ("q", rep.first_exceedance["q"])
    assert "6.51" in rep.summary()


def test_a_one_sample_spike_is_not_a_divergence_when_a_dwell_is_given():
    t = np.arange(0.0, 2.0, 0.01)
    logged = {"qd": np.zeros_like(t)}
    model = {"qd": np.zeros_like(t)}
    model["qd"][10] = 5.0  # a quantisation spike at t = 0.1 s
    model["qd"][150:] = 1.0  # a real departure at t = 1.5 s
    spike = parity_report(model, logged, time=t, bands={"qd": 0.5})
    held = parity_report(model, logged, time=t, bands={"qd": 0.5}, dwell=0.25)
    assert spike.first_exceedance["qd"] == pytest.approx(0.1)
    assert held.first_exceedance["qd"] == pytest.approx(1.5)
    assert held.dwell == 0.25


def test_a_band_needs_the_log_time_base():
    with pytest.raises(ValueError, match="time"):
        parity_report({"q": np.zeros(5)}, {"q": np.zeros(5)}, bands={"q": 1.0})
    with pytest.raises(ValueError, match="band"):
        parity_report(
            {"q": np.zeros(5)},
            {"q": np.zeros(5)},
            time=np.arange(5.0),
            bands={"x": 1.0},
        )


def test_the_capture_loader_keeps_the_servo_speed_channel():
    import json
    import pathlib

    from jaxterity import zoo
    from jaxterity.calibrate import load_commanded_capture

    data = pathlib.Path(__file__).parents[1] / "calibrate" / "data" / "lekiwi"
    path = data / "validation_shoulder_pan.json"
    raw = json.loads(path.read_text())
    robot = zoo.load("so100")
    cap = load_commanded_capture(
        path, robot, calibration=data / "calibration_final.json"
    )
    cal = raw["calibration"]
    expected = cal["sign"] * np.asarray(raw["speed_raw"], float) / cal["ticks_per_rad"]
    assert cap.qd_measured is not None
    np.testing.assert_array_equal(cap.qd_measured, expected)
    # it is the joint's velocity: it tracks the derivative of the logged position
    assert np.corrcoef(cap.qd_measured, np.gradient(cap.q, cap.t))[0, 1] > 0.8
    # a capture without the channel loads without it
    del raw["speed_raw"]
    assert load_commanded_capture(raw, robot).qd_measured is None
