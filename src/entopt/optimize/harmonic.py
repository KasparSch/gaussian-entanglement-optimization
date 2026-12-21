"""Fourier basis for the frequency-domain (harmonic-balance) transcription.

The problem this project solves is a *periodic* one: every unknown -- the
covariance blocks, the modulation, the feedback gain -- is a function on the
circle, and Floquet theory says the closed loop's response to a periodic drive
is itself periodic, built from the drive's harmonics.  Shooting discretises that
circle into stages and *asks* for periodicity as a constraint.  The alternative
is to expand each unknown in the harmonics it is made of, which makes
periodicity structural: a truncated Fourier series is periodic whatever its
coefficients are, so there is no closing defect to satisfy and no orbit that
"almost" closes.

This module holds the basis and the three matrices a transcription needs; the
transcription itself is in :mod:`entopt.optimize.periodic`, selected with
``transcription="harmonic"``.

Convention
----------
A real periodic signal is written in phase ``theta = 2 pi t / T``::

    f(theta) = a_0 + sum_{m=1..M} [ a_m cos(m theta) + b_m sin(m theta) ]

and its coefficient vector is ordered ``[a_0, a_1, b_1, a_2, b_2, ...]``, of
length ``2M + 1``.  Working in phase rather than in time is what keeps a free
period easy: ``d/dt = (2 pi / T) d/dtheta``, so the period appears as one scalar
factor on an otherwise constant differentiation matrix, instead of running
through every basis function.

The three matrices
------------------
``synthesis`` (``N x (2M+1)``)
    coefficients -> samples on the uniform grid.  This is what the transcription
    puts wherever the shooting code had a stage variable, so every constraint,
    bound and penalty that was written per stage keeps working unchanged.
``analysis`` (``(2M+1) x N``)
    samples -> coefficients, the discrete projection.  Exact inverse of
    ``synthesis`` for band-limited signals; a least-squares fit otherwise.
``derivative`` (``(2M+1) x (2M+1)``)
    ``d/dtheta`` on coefficients, which is exact rather than approximate: that
    is the whole point of the basis.  Differentiating mixes each harmonic's two
    coefficients and leaves the mean alone.

Aliasing
--------
The residual is formed in time -- the Riccati right-hand side is quadratic in
the state, so its spectrum reaches further than the state's -- and projected
back onto the retained harmonics.  With ``n_samples = 2M + 1`` that projection
is collocation: the residual vanishes at the sample points and whatever it does
between them is not seen.  With more samples it is a Galerkin projection with
partial de-aliasing, which is why the default uses the horizon's full stage grid
rather than the minimum.  ``de_aliasing`` reports the ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FourierBasis"]


@dataclass(frozen=True)
class FourierBasis:
    """A real trigonometric basis, truncated at ``n_harmonics``.

    Parameters
    ----------
    n_harmonics
        ``M``: how many cosine/sine pairs above the mean.  This is the accuracy
        knob of the frequency-domain transcription, in place of the stage count
        -- and unlike a stage count it converges *spectrally* for a smooth
        orbit, so a few harmonics usually beat a hundred stages.
    n_samples
        ``N``: the uniform grid the residual is evaluated on.  Must be at least
        ``2M + 1``, or the coefficients are not determined by the samples.
    """

    n_harmonics: int
    n_samples: int

    def __post_init__(self) -> None:
        if self.n_harmonics < 0:
            raise ValueError(f"n_harmonics must be non-negative, got {self.n_harmonics}")
        if self.n_samples < self.size:
            raise ValueError(
                f"{self.n_samples} samples cannot determine {self.size} coefficients; "
                f"n_harmonics={self.n_harmonics} needs at least {self.size} samples"
            )

    # -- shape -------------------------------------------------------------- #
    @property
    def size(self) -> int:
        """Number of real coefficients, ``2M + 1``."""
        return 2 * self.n_harmonics + 1

    @property
    def de_aliasing(self) -> float:
        """Samples per coefficient.

        ``1.0`` is collocation -- the residual is zeroed at the sample points and
        unconstrained between them.  Above ``1.5`` the quadratic terms of the
        Riccati equation are projected rather than aliased onto the retained
        harmonics; the ``3/2`` rule is the classical choice and the default grid
        is usually far above it.
        """
        return self.n_samples / self.size

    @property
    def phases(self) -> np.ndarray:
        """The uniform sample grid in phase, ``theta_k = 2 pi k / N``."""
        return 2.0 * np.pi * np.arange(self.n_samples) / self.n_samples

    @property
    def orders(self) -> np.ndarray:
        """Harmonic order of each coefficient: ``[0, 1, 1, 2, 2, ...]``."""
        orders = np.zeros(self.size, dtype=int)
        for m in range(1, self.n_harmonics + 1):
            orders[2 * m - 1] = m
            orders[2 * m] = m
        return orders

    # -- the three matrices -------------------------------------------------- #
    def design(self, phases: np.ndarray) -> np.ndarray:
        """``(len(phases), 2M+1)``: the basis evaluated wherever you ask.

        The series is a function, not a table, so it can be read off between the
        samples -- which is what makes a frequency-domain protocol something a
        simulator can follow continuously rather than hold and step.
        """
        theta = np.asarray(phases, dtype=float)
        columns = [np.ones_like(theta)]
        for m in range(1, self.n_harmonics + 1):
            columns.append(np.cos(m * theta))
            columns.append(np.sin(m * theta))
        return np.stack(columns, axis=1)

    def synthesis(self) -> np.ndarray:
        """``(N, 2M+1)``: coefficients to samples."""
        return self.design(self.phases)

    def analysis(self) -> np.ndarray:
        """``(2M+1, N)``: samples to coefficients.

        The discrete projection, which for ``N >= 2M + 1`` inverts
        :meth:`synthesis` exactly on band-limited signals and least-squares fits
        anything else.  It is ``synthesis`` transposed with the orthogonality
        weights -- ``1/N`` for the mean, ``2/N`` for every other -- because the
        discrete trigonometric functions are orthogonal on a uniform grid as long
        as no two retained orders are aliases of one another, which is what
        ``n_samples >= 2M + 1`` guarantees.
        """
        weights = np.full(self.size, 2.0 / self.n_samples)
        weights[0] = 1.0 / self.n_samples
        return weights[:, None] * self.synthesis().T

    def derivative(self) -> np.ndarray:
        """``(2M+1, 2M+1)``: ``d/dtheta`` acting on coefficients.

        ``a_m cos(m theta) + b_m sin(m theta)`` differentiates to
        ``m b_m cos(m theta) - m a_m sin(m theta)``, so each harmonic's pair is
        swapped and scaled by its order, and the mean differentiates to zero.
        Exact, for any ``M``.
        """
        matrix = np.zeros((self.size, self.size))
        for m in range(1, self.n_harmonics + 1):
            cosine, sine = 2 * m - 1, 2 * m
            matrix[cosine, sine] = m
            matrix[sine, cosine] = -m
        return matrix

    # -- convenience --------------------------------------------------------- #
    def synthesise(self, coefficients: np.ndarray) -> np.ndarray:
        """Samples of a signal given as ``(..., 2M+1)`` coefficients."""
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape[-1] != self.size:
            raise ValueError(
                f"expected {self.size} coefficients in the last axis, got "
                f"{coefficients.shape[-1]}"
            )
        return coefficients @ self.synthesis().T

    def project(self, samples: np.ndarray) -> np.ndarray:
        """Coefficients of a signal given as ``(..., N)`` samples.

        A signal with more harmonics than the basis holds is *truncated*, not
        rejected: this is the least-squares fit, which is what makes an initial
        guess from a time-domain integration usable as a starting point.
        :meth:`truncation_error` says how much was dropped.
        """
        samples = np.asarray(samples, dtype=float)
        if samples.shape[-1] != self.n_samples:
            raise ValueError(
                f"expected {self.n_samples} samples in the last axis, got "
                f"{samples.shape[-1]}"
            )
        return samples @ self.analysis().T

    def truncation_error(self, samples: np.ndarray) -> float:
        """Relative norm of what this basis cannot represent.

        The honest convergence check for the transcription: project, synthesise,
        and see what is left.  Small here means the orbit is band-limited enough
        for this ``n_harmonics``; large means the answer will be wrong however
        well the solver converges.
        """
        samples = np.asarray(samples, dtype=float)
        residual = samples - self.synthesise(self.project(samples))
        scale = np.linalg.norm(samples)
        return float(np.linalg.norm(residual) / scale) if scale > 0 else 0.0

    def spectrum(self, samples: np.ndarray) -> np.ndarray:
        """Amplitude per harmonic order, ``(..., M+1)``.

        ``sqrt(a_m^2 + b_m^2)``, with the mean first -- the picture to look at
        when choosing ``n_harmonics``.
        """
        coefficients = self.project(samples)
        amplitudes = [np.abs(coefficients[..., 0])]
        for m in range(1, self.n_harmonics + 1):
            amplitudes.append(
                np.hypot(coefficients[..., 2 * m - 1], coefficients[..., 2 * m])
            )
        return np.stack(amplitudes, axis=-1)

    @classmethod
    def for_horizon(cls, horizon, n_harmonics: int | None = None) -> "FourierBasis":
        """A basis sampled on a horizon's own stage grid.

        ``n_harmonics=None`` takes the largest the grid supports, which is
        collocation at every stage and therefore no cheaper than shooting --
        useful as a reference, not as a default.
        """
        n_samples = int(horizon.n_steps)
        largest = (n_samples - 1) // 2
        if n_harmonics is None:
            n_harmonics = largest
        n_harmonics = int(n_harmonics)
        if n_harmonics > largest:
            raise ValueError(
                f"a {n_samples}-stage grid resolves at most {largest} harmonics, "
                f"got n_harmonics={n_harmonics}; use a finer horizon"
            )
        return cls(n_harmonics=n_harmonics, n_samples=n_samples)
