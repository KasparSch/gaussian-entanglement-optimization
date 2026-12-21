"""Steady states of the Riccati and Lyapunov equations.

These give the initial conditions every simulation and every optimisation starts
from.  Solving them algebraically (rather than integrating until things settle)
is both faster and unambiguous.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .linalg import vech
from .models.base import GaussianModel

__all__ = [
    "conditional_steady_state",
    "conditional_backward_steady_state",
    "lqr_steady_state",
    "excess_noise_steady_state",
    "unconditional_steady_state",
]


def conditional_steady_state(
    model: GaussianModel,
    modulation=None,
    *,
    physical: np.ndarray | None = None,
    as_vector: bool = True,
) -> np.ndarray:
    """Stationary conditional covariance: the filtering ARE solution.

    Solves ``A Sigma + Sigma A^T + G G^T - Sigma C^T R^-1 C Sigma = 0``, which is
    SciPy's control ARE with ``(A^T, C^T, Q, R)``.
    """
    matrices = model.matrices(modulation, physical=physical)
    A, C, G, R = matrices["A"], matrices["C"], matrices["G"], matrices["R"]
    Sigma = sla.solve_continuous_are(A.T, C.T, G @ G.T, R)
    Sigma = 0.5 * (Sigma + Sigma.T)  # kill asymmetry from the numerical solve
    return vech(Sigma) if as_vector else Sigma


def conditional_backward_steady_state(
    model: GaussianModel,
    modulation=None,
    *,
    physical: np.ndarray | None = None,
    as_vector: bool = True,
) -> np.ndarray:
    """Stationary solution of the *backward* conditional Riccati equation.

    Same equation with the drift reversed, hence ``(-A^T, C^T, Q, R)``.
    """
    matrices = model.matrices(modulation, physical=physical)
    A, C, G, R = matrices["A"], matrices["C"], matrices["G"], matrices["R"]
    Sigma = sla.solve_continuous_are(-A.T, C.T, G @ G.T, R)
    Sigma = 0.5 * (Sigma + Sigma.T)
    return vech(Sigma) if as_vector else Sigma


def lqr_steady_state(
    model: GaussianModel,
    M: np.ndarray,
    N: np.ndarray,
    modulation=None,
    *,
    physical: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Infinite-horizon LQR value function and gain.

    Returns
    -------
    ``(V, K)``
        ``V`` solves ``A^T V + V A + M - V B N^-1 B^T V = 0`` and
        ``K = N^-1 B^T V`` has shape ``(n_control, nx)``.
    """
    matrices = model.matrices(modulation, physical=physical)
    A, B = matrices["A"], matrices["B"]
    V = sla.solve_continuous_are(A, B, np.asarray(M, float), np.asarray(N, float))
    V = 0.5 * (V + V.T)
    K = np.linalg.inv(np.asarray(N, float)) @ B.T @ V
    return V, K


def excess_noise_steady_state(
    model: GaussianModel,
    Sigma: np.ndarray,
    K: np.ndarray,
    modulation=None,
    *,
    physical: np.ndarray | None = None,
    as_vector: bool = True,
) -> np.ndarray:
    """Stationary excess-noise covariance ``Xi`` for a fixed gain and filter.

    Solves the Lyapunov equation

    ``(A - BK) Xi + Xi (A - BK)^T + Sigma C^T R^-1 C Sigma = 0``.

    The driving term is the *measurement* information rate, not the process
    noise: the excess spread comes from the conditional mean being kicked around
    by the measurement record.  (One of the original scripts passed ``G G^T``
    here, which solves a different equation.)
    """
    matrices = model.matrices(modulation, physical=physical)
    A, B, C, R = matrices["A"], matrices["B"], matrices["C"], matrices["R"]

    Sigma = np.asarray(Sigma, dtype=float)
    if Sigma.ndim == 1:
        from .linalg import unvech

        Sigma = unvech(Sigma)

    drive = Sigma @ C.T @ np.linalg.inv(R) @ C @ Sigma
    Xi = sla.solve_continuous_lyapunov(A - B @ np.asarray(K, float), -drive)
    Xi = 0.5 * (Xi + Xi.T)
    return vech(Xi) if as_vector else Xi


def unconditional_steady_state(
    model: GaussianModel,
    M: np.ndarray,
    N: np.ndarray,
    modulation=None,
    *,
    physical: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stacked ``[vech(Sigma); vech(Xi)]`` steady state plus the LQR gain.

    Returns
    -------
    ``(state, K)``
        ``state`` is the initial condition the unconditional ODE expects and
        ``K`` the constant gain it was computed for.
    """
    Sigma = conditional_steady_state(model, modulation, physical=physical, as_vector=False)
    _, K = lqr_steady_state(model, M, N, modulation, physical=physical)
    Xi = excess_noise_steady_state(
        model, Sigma, K, modulation, physical=physical, as_vector=False
    )
    return np.concatenate([vech(Sigma), vech(Xi)]), K
