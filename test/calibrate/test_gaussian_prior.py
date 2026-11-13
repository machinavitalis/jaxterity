# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A closed-loop fit with a Gaussian prior on the joint's damping and friction.

Simulation only. The prior is pooled here, with numpy, from the fits of six
simulated SO-100 units whose ``shoulder_lift`` damping and Coulomb friction are
drawn around the reference unit's (Latin-hypercube, ±15 %), each captured at a
tenth of the reference unit's measured torque noise (where the fit is
unbiased) and fitted with ``identify_closed_loop``.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaxterity import zoo
from jaxterity.calibrate import (
    GaussianPrior,
    identify_closed_loop,
    simulate_commanded_capture,
)
from jaxterity.checkup import REFERENCE_TORQUE_NOISE_NM
from jaxterity.errors import CalibrationError, JaxterityError
from jaxterity.twin.fleet import latin_hypercube

_JOINT = "shoulder_lift"
_KEYS = (f"{_JOINT}.damping", f"{_JOINT}.friction")
_POSE = {"shoulder_pan": 1.916, "shoulder_lift": -0.8311, "elbow_flex": -1.5417}
_UNITS = 6
_SPREAD = 0.15


def _capture(unit, seed, **kw):
    args = dict(
        amp_rad=0.3, pose_rad=_POSE, noise_nm=REFERENCE_TORQUE_NOISE_NM[_JOINT] / 10
    )
    args.update(kw)
    return simulate_commanded_capture(unit, _JOINT, seed=seed, **args)


@pytest.fixture(scope="module")
def pooled():
    """The reference unit, and a prior pooled from six simulated units' fits."""
    nominal = zoo.calibrated("so100")
    base = np.asarray(
        [float(getattr(nominal.joint_map[_JOINT], f)) for f in ("damping", "friction")]
    )
    factors = 1.0 + _SPREAD * (
        2.0 * latin_hypercube(_UNITS, 2, np.random.default_rng(0)) - 1.0
    )
    robot = zoo.load("so100")
    values = []
    for k in range(_UNITS):
        unit = nominal.with_parameters(dict(zip(_KEYS, base * factors[k], strict=True)))
        fit = identify_closed_loop(robot, _capture(unit, seed=k))
        values.append([float(fit.fitted[key]) for key in _KEYS])
    values = np.asarray(values)
    prior = GaussianPrior(_KEYS, values.mean(axis=0), np.cov(values, rowvar=False))
    return nominal, prior


def test_a_fit_takes_the_prior(pooled):
    nominal, prior = pooled
    robot = zoo.load("so100")
    # a short, noisy capture of a new unit: the data alone pins it loosely
    short = _capture(nominal, seed=7, duration_s=4.0, noise_nm=0.3)
    alone = identify_closed_loop(robot, short)
    with_prior = identify_closed_loop(robot, short, prior=prior)

    def distance(fit):
        """The fit's distance from the prior mean, in the prior's own metric."""
        x = np.asarray(
            [fit.residuals["viscous_damping"], fit.residuals["coulomb_friction"]]
        )
        d = x - prior.mean
        return float(d @ np.linalg.solve(prior.covariance, d))

    assert distance(with_prior) < distance(alone)  # pulled toward the prior
    for key in _KEYS:
        assert with_prior.covariance[key] < alone.covariance[key]  # pinned tighter
    # a prior that says nothing leaves the fit alone
    vague = GaussianPrior(prior.keys, prior.mean, prior.covariance * 1e12)
    loose = identify_closed_loop(robot, short, prior=vague)
    for key in _KEYS:
        assert float(loose.fitted[key]) == pytest.approx(
            float(alone.fitted[key]), rel=1e-6
        )


def test_a_prior_on_more_parameters_gives_the_same_fit(pooled):
    _nominal, prior = pooled
    robot = zoo.load("so100")
    short = _capture(zoo.calibrated("so100"), seed=7, duration_s=4.0, noise_nm=0.3)
    # extra keys are ignored: the fit takes the joint's marginal
    wider = GaussianPrior(
        (*prior.keys, "elbow_flex.damping"),
        [*prior.mean.tolist(), 0.5],
        np.block(
            [
                [prior.covariance, np.zeros((2, 1))],
                [np.zeros((1, 2)), np.ones((1, 1))],
            ]
        ),
    )
    a = identify_closed_loop(robot, short, prior=prior)
    b = identify_closed_loop(robot, short, prior=wider)
    for key in _KEYS:
        assert float(b.fitted[key]) == pytest.approx(float(a.fitted[key]), rel=1e-9)


def test_a_prior_without_the_joint_is_refused(pooled):
    _nominal, prior = pooled
    cap = simulate_commanded_capture(zoo.load("so100"), "elbow_flex", amp_rad=0.1)
    with pytest.raises(CalibrationError, match="elbow_flex"):
        identify_closed_loop(zoo.load("so100"), cap, prior=prior)


def test_marginal_takes_the_named_parameters_in_order():
    prior = GaussianPrior(
        ("a.damping", "a.friction", "b.damping"),
        np.array([1.0, 2.0, 3.0]),
        np.array([[4.0, 0.5, 0.1], [0.5, 9.0, 0.2], [0.1, 0.2, 16.0]]),
    )
    mean, cov = prior.marginal(["b.damping", "a.damping"])
    np.testing.assert_array_equal(mean, [3.0, 1.0])
    np.testing.assert_array_equal(cov, [[16.0, 0.1], [0.1, 4.0]])
    with pytest.raises(JaxterityError, match=r"c\.friction"):
        prior.marginal(["a.damping", "c.friction"])


@pytest.mark.parametrize(
    ("mean", "covariance", "match"),
    [
        ([1.0], np.eye(2), "mean must have shape"),
        ([[1.0, 2.0]], np.eye(2), "mean must have shape"),
        ([1.0, 2.0], np.eye(3), "covariance must have shape"),
        ([1.0, 2.0], np.ones(2), "covariance must have shape"),
        ([1.0, 2.0], np.array([[1.0, 0.3], [0.1, 1.0]]), "symmetric"),
    ],
)
def test_a_prior_of_the_wrong_shape_is_refused(mean, covariance, match):
    with pytest.raises(JaxterityError, match=match):
        GaussianPrior(("a.damping", "a.friction"), mean, covariance)


def test_repeated_keys_are_refused():
    with pytest.raises(JaxterityError, match="repeated"):
        GaussianPrior(("a.damping", "a.damping"), [1.0, 2.0], np.eye(2))
