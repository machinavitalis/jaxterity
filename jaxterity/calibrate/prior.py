# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A Gaussian prior on named plant parameters.

:class:`GaussianPrior` holds a mean and a covariance over parameters named in
the :meth:`Robot.with_parameters` convention (``"<joint>.damping"``,
``"<joint>.friction"``). ``identify_closed_loop(..., prior=)`` takes one and
returns the Gaussian posterior of the joint's damping and friction given the
capture, e.g. with a prior pooled from earlier fits of the same model.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np

from ..errors import JaxterityError


@dataclasses.dataclass(frozen=True)
class GaussianPrior:
    """A Gaussian prior on named parameters: their mean and covariance.

    Fields
    ------
    keys : tuple[str, ...]
        The parameters, ``"<joint>.damping"``-style, in vector order.
    mean : numpy.ndarray, shape ``(n,)``
        The prior mean, in each parameter's units.
    covariance : numpy.ndarray, shape ``(n, n)``
        The prior covariance (symmetric).

    Raises
    ------
    JaxterityError
        If the keys repeat, or the mean or covariance does not match them in
        shape, or the covariance is not symmetric.
    """

    keys: tuple[str, ...]
    mean: np.ndarray
    covariance: np.ndarray

    def __post_init__(self) -> None:
        keys = tuple(str(k) for k in self.keys)
        mean = np.asarray(self.mean, dtype=float)
        cov = np.asarray(self.covariance, dtype=float)
        n = len(keys)
        if len(set(keys)) != n:
            raise JaxterityError(f"GaussianPrior: repeated keys in {list(keys)}.")
        if mean.shape != (n,):
            raise JaxterityError(
                f"GaussianPrior: mean must have shape ({n},) for {n} keys, got "
                f"{mean.shape}."
            )
        if cov.shape != (n, n):
            raise JaxterityError(
                f"GaussianPrior: covariance must have shape ({n}, {n}) for {n} "
                f"keys, got {cov.shape}."
            )
        if not np.allclose(cov, cov.T, rtol=1e-10, atol=0.0):
            raise JaxterityError("GaussianPrior: covariance must be symmetric.")
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", cov)

    def marginal(self, keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """``(mean, covariance)`` of the named parameters.

        Raises
        ------
        JaxterityError
            If a key is not in the prior.
        """
        missing = [k for k in keys if k not in self.keys]
        if missing:
            raise JaxterityError(
                f"GaussianPrior.marginal: the prior holds no {missing}; it holds "
                f"{list(self.keys)}."
            )
        idx = [self.keys.index(k) for k in keys]
        return self.mean[idx], self.covariance[np.ix_(idx, idx)]


__all__ = ["GaussianPrior"]
