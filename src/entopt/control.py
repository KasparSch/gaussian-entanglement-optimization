"""Feedback-gain bookkeeping for the LQR value function."""

from __future__ import annotations

import numpy as np

from .linalg import unvech

__all__ = [
    "lqr_gain",
    "lqr_gain_series",
    "flatten_gain_series",
    "unflatten_gain_series",
    "closed_loop_monodromy",
    "floquet_multipliers",
    "floquet_spectral_radius",
]


def closed_loop_monodromy(
    model,
    gains: np.ndarray,
    modulation: np.ndarray,
    dt: float,
    *,
    physical: np.ndarray | None = None,
) -> np.ndarray:
    """State-transition matrix of ``dr/dt = (A - BK(t)) r`` over one period.

    Both the modulation and the gain are piecewise constant across a shooting
    interval, so each stage contributes exactly ``expm(F_k dt)`` and the
    monodromy is their ordered product -- no integration error at all.

    Parameters
    ----------
    gains
        ``(n_control, nx, n_steps)`` schedule over one period.
    modulation
        ``(n_modulation, n_steps)`` over the same period.
    dt
        Length of one shooting interval.
    """
    import scipy.linalg as sla

    gains = np.asarray(gains, dtype=float)
    modulation = np.asarray(modulation, dtype=float)
    n_steps = gains.shape[2]
    if modulation.shape[1] != n_steps:
        raise ValueError(
            f"gain schedule has {n_steps} stages but the modulation has "
            f"{modulation.shape[1]}"
        )

    transition = np.eye(model.nx)
    for k in range(n_steps):
        matrices = model.matrices(modulation[:, k], physical=physical)
        closed_loop = matrices["A"] - matrices["B"] @ gains[:, :, k]
        transition = sla.expm(closed_loop * dt) @ transition
    return transition


def floquet_multipliers(*args, **kwargs) -> np.ndarray:
    """Eigenvalues of the monodromy matrix, sorted by decreasing magnitude."""
    eigenvalues = np.linalg.eigvals(closed_loop_monodromy(*args, **kwargs))
    return eigenvalues[np.argsort(-np.abs(eigenvalues))]


def floquet_spectral_radius(*args, **kwargs) -> float:
    """Largest Floquet multiplier magnitude; ``< 1`` iff the closed loop is stable.

    This decides whether the optimised periodic orbit is *reachable*.  A periodic
    solution of the excess-noise equation exists whether or not the closed loop is
    stable -- but if it is unstable, that orbit repels, and switching the protocol
    on from any real starting state makes the trajectory run away instead of
    settling onto it.
    """
    return float(np.max(np.abs(floquet_multipliers(*args, **kwargs))))


def lqr_gain(V: np.ndarray, B: np.ndarray, N: np.ndarray) -> np.ndarray:
    """``K = N^-1 B^T V``, shape ``(n_control, nx)``."""
    return np.linalg.inv(np.asarray(N, float)) @ np.asarray(B, float).T @ np.asarray(V, float)


def lqr_gain_series(value_vectors: np.ndarray, B: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Time-varying gains from a packed value-function time series.

    Parameters
    ----------
    value_vectors
        ``(vech_length(nx), n_t)`` output of the backward LQR integration.

    Returns
    -------
    ``(n_control, nx, n_t)``
    """
    values = unvech(np.asarray(value_vectors, dtype=float))
    B = np.asarray(B, dtype=float)
    scale = np.linalg.inv(np.asarray(N, float)) @ B.T

    n_t = values.shape[2]
    gains = np.zeros((scale.shape[0], scale.shape[1], n_t))
    for t in range(n_t):
        gains[:, :, t] = scale @ values[:, :, t]
    return gains


def flatten_gain_series(gains: np.ndarray) -> np.ndarray:
    """``(n_control, nx, n_t) -> (n_control * nx, n_t)``, column-major per step.

    Column-major is not a stylistic choice: CasADi's ``reshape`` is column-major,
    so this is the layout the ODE's parameter vector expects.  Getting it wrong
    (as one of the original scripts did, by using NumPy's C-order default)
    permutes the gain matrix without any error being raised.
    """
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 3:
        raise ValueError(f"expected a 3-D gain series, got shape {gains.shape}")
    n_control, nx, n_t = gains.shape
    return np.stack(
        [gains[:, :, t].reshape(-1, order="F") for t in range(n_t)], axis=1
    )


def unflatten_gain_series(flat: np.ndarray, n_control: int, nx: int) -> np.ndarray:
    """Inverse of :func:`flatten_gain_series`."""
    flat = np.asarray(flat, dtype=float)
    if flat.shape[0] != n_control * nx:
        raise ValueError(
            f"expected {n_control * nx} rows for a ({n_control}, {nx}) gain, got {flat.shape[0]}"
        )
    n_t = flat.shape[1]
    gains = np.zeros((n_control, nx, n_t))
    for t in range(n_t):
        gains[:, :, t] = flat[:, t].reshape(n_control, nx, order="F")
    return gains
