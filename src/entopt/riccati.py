"""Symbolic Riccati equations for continuously measured Gaussian systems.

Every builder returns the triple ``(state, derivative, parameters)`` of CasADi
``SX`` expressions, ready to be handed to :mod:`entopt.integrate`.

The equations
-------------
**Conditional covariance** -- the filtered state of one measurement record:

.. math::

    \\dot\\Sigma = A\\Sigma + \\Sigma A^\\mathsf{T} + G G^\\mathsf{T}
                 - \\Sigma\\, C^\\mathsf{T} R^{-1} C\\, \\Sigma .

**Excess noise** -- the extra spread of the *un*-conditional state that comes
from the random walk of the conditional mean under feedback ``u = -K r``:

.. math::

    \\dot\\Xi = (A - BK)\\Xi + \\Xi (A - BK)^\\mathsf{T}
              + \\Sigma\\, C^\\mathsf{T} R^{-1} C\\, \\Sigma ,

so the unconditional covariance is ``Sigma + Xi``.  The unconditional ODE
integrates both blocks at once, stacked as ``[vech(Sigma); vech(Xi)]``.

**LQR value function** -- solved backwards in time:

.. math::

    -\\dot V = A^\\mathsf{T} V + V A + M - V B N^{-1} B^\\mathsf{T} V ,

whose gain is ``K = N^-1 B^T V``.

**Square-root form** -- propagate a lower-triangular factor ``L`` with
``Sigma = L L^T`` instead of ``Sigma`` itself, which keeps the covariance
positive semi-definite by construction:

.. math::

    \\dot L = L \\,\\mathrm{lt}(M), \\qquad
    M = L^{-1}AL + L^\\mathsf{T}A^\\mathsf{T}L^{-\\mathsf{T}}
        + L^{-1}GG^\\mathsf{T}L^{-\\mathsf{T}} - L^\\mathsf{T}C^\\mathsf{T}R^{-1}CL

where ``lt`` keeps the strictly lower triangle and halves the diagonal.

**Backward conditional form** -- the backward-time Riccati equation of a
two-filter smoother, in which only the drift term reverses sign:

.. math::

    \\dot\\Sigma = -A\\Sigma - \\Sigma A^\\mathsf{T} + G G^\\mathsf{T}
                 - \\Sigma\\, C^\\mathsf{T} R^{-1} C\\, \\Sigma .

This is *not* the plain time reversal of the forward equation (which would
negate every term); it pairs with ``solve_continuous_are(-A.T, C.T, Q, R)``.
"""

from __future__ import annotations

from enum import Enum

import casadi as cas
import numpy as np

from .linalg import (
    casadi_unvec_lower,
    casadi_unvech,
    casadi_vec_lower,
    casadi_vech,
    vech_length,
)
from .models.base import GaussianModel

__all__ = [
    "OdeType",
    "build_ode",
    "conditional_ode",
    "conditional_backward_ode",
    "conditional_sqrt_ode",
    "conditional_backward_sqrt_ode",
    "unconditional_ode",
    "lqr_backward_ode",
    "is_backward",
    "state_dimension",
    "sqrt_state_to_covariance",
    "covariance_to_sqrt_state",
]


class OdeType(str, Enum):
    """The Riccati variants this package can integrate."""

    CONDITIONAL = "conditional"
    CONDITIONAL_SQRT = "conditional_sqrt"
    CONDITIONAL_BACKWARD = "conditional_backward"
    CONDITIONAL_BACKWARD_SQRT = "conditional_backward_sqrt"
    UNCONDITIONAL = "unconditional"
    LQR_BACKWARD = "lqr_backward"

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.value


#: ODE types that are integrated from the end of the time grid towards its start.
_BACKWARD_TYPES = frozenset(
    {
        OdeType.CONDITIONAL_BACKWARD,
        OdeType.CONDITIONAL_BACKWARD_SQRT,
        OdeType.LQR_BACKWARD,
    }
)


def is_backward(ode_type: "OdeType | str") -> bool:
    """True if this ODE is integrated backwards in time."""
    return OdeType(ode_type) in _BACKWARD_TYPES


def state_dimension(model: GaussianModel, ode_type: "OdeType | str") -> int:
    """Length of the ODE state vector for a model and ODE type."""
    base = vech_length(model.nx)
    return 2 * base if OdeType(ode_type) is OdeType.UNCONDITIONAL else base


def uses_gain(ode_type: "OdeType | str") -> bool:
    """True if the ODE's parameter vector ends with a flattened feedback gain."""
    return OdeType(ode_type) is OdeType.UNCONDITIONAL


# --------------------------------------------------------------------------- #
# conditional covariance
# --------------------------------------------------------------------------- #
def _conditional_derivative(model: GaussianModel, Sigma, *, reverse_drift: bool):
    A, C, G, R = model.A_sym, model.C_sym, model.G_sym, model.R_sym
    drift = A @ Sigma + Sigma @ A.T
    if reverse_drift:
        drift = -drift
    return drift + G @ G.T - Sigma @ (C.T @ cas.inv(R) @ C) @ Sigma


def conditional_ode(model: GaussianModel):
    """Forward conditional Riccati equation on ``vech(Sigma)``."""
    n = model.nx
    state = cas.SX.sym("sig", vech_length(n), 1)
    Sigma = casadi_unvech(state, n)
    derivative = casadi_vech(_conditional_derivative(model, Sigma, reverse_drift=False), n)
    return state, cas.simplify(derivative), model.parameter_sym


def conditional_backward_ode(model: GaussianModel):
    """Backward-time conditional Riccati equation (two-filter smoother branch)."""
    n = model.nx
    state = cas.SX.sym("sig", vech_length(n), 1)
    Sigma = casadi_unvech(state, n)
    derivative = casadi_vech(_conditional_derivative(model, Sigma, reverse_drift=True), n)
    return state, cas.simplify(derivative), model.parameter_sym


# --------------------------------------------------------------------------- #
# square-root (Cholesky factor) form
# --------------------------------------------------------------------------- #
def _lower_triangular_half_diagonal(M, n: int):
    """``lt(M)``: strictly lower triangle of ``M`` with the diagonal halved."""
    result = cas.SX.zeros(n, n)
    for i in range(n):
        for j in range(n):
            if i == j:
                result[i, j] = M[i, j] / 2
            elif i > j:
                result[i, j] = M[i, j]
    return result


def _sqrt_derivative(model: GaussianModel, L, *, reverse_drift: bool):
    A, C, G, R = model.A_sym, model.C_sym, model.G_sym, model.R_sym
    L_inv = cas.inv(L)

    drift = L_inv @ A @ L + L.T @ A.T @ L_inv.T
    if reverse_drift:
        drift = -drift

    return (
        drift
        + L_inv @ (G @ G.T) @ L_inv.T
        - L.T @ (C.T @ cas.inv(R) @ C) @ L
    )


def _build_sqrt_ode(model: GaussianModel, *, reverse_drift: bool):
    n = model.nx
    state = cas.SX.sym("sig_sqrt", vech_length(n), 1)
    L = casadi_unvec_lower(state, n)
    M = _sqrt_derivative(model, L, reverse_drift=reverse_drift)
    # The factor stays lower triangular, so its derivative must be packed with
    # the *lower* packer.  Pairing the lower unpacker with the upper packer -- as
    # the original code did -- silently transposed L on every step.
    derivative = casadi_vec_lower(L @ _lower_triangular_half_diagonal(M, n), n)
    return state, cas.simplify(derivative), model.parameter_sym


def conditional_sqrt_ode(model: GaussianModel):
    """Forward conditional Riccati equation on the Cholesky factor ``L``."""
    return _build_sqrt_ode(model, reverse_drift=False)


def conditional_backward_sqrt_ode(model: GaussianModel):
    """Backward conditional Riccati equation on the Cholesky factor ``L``."""
    return _build_sqrt_ode(model, reverse_drift=True)


def sqrt_state_to_covariance(state: np.ndarray, n: int) -> np.ndarray:
    """Convert a packed square-root state (or time series) to ``vech(Sigma)``.

    The square-root state packs a lower-triangular ``L`` column-major; the
    covariance is ``L L^T``.
    """
    from .linalg import triu_index_pairs, vech

    state = np.asarray(state, dtype=float)
    single = state.ndim == 1
    columns = state[:, None] if single else state

    pairs = triu_index_pairs(n)
    result = np.zeros((vech_length(n), columns.shape[1]))
    for t in range(columns.shape[1]):
        L = np.zeros((n, n))
        for k, (i, j) in enumerate(pairs):
            L[j, i] = columns[k, t]
        result[:, t] = vech(L @ L.T)
    return result[:, 0] if single else result


def covariance_to_sqrt_state(sigma_vector: np.ndarray, n: int) -> np.ndarray:
    """Inverse of :func:`sqrt_state_to_covariance` via a Cholesky factorisation."""
    from .linalg import triu_index_pairs, unvech

    sigma_vector = np.asarray(sigma_vector, dtype=float)
    single = sigma_vector.ndim == 1
    columns = sigma_vector[:, None] if single else sigma_vector

    pairs = triu_index_pairs(n)
    result = np.zeros_like(columns)
    for t in range(columns.shape[1]):
        L = np.linalg.cholesky(unvech(columns[:, t]))
        for k, (i, j) in enumerate(pairs):
            result[k, t] = L[j, i]
    return result[:, 0] if single else result


# --------------------------------------------------------------------------- #
# unconditional covariance (conditional + excess noise)
# --------------------------------------------------------------------------- #
def unconditional_ode(model: GaussianModel):
    """Stacked ``[vech(Sigma); vech(Xi)]`` dynamics under feedback ``u = -K r``.

    The parameter vector gains the flattened gain matrix ``K`` (column-major,
    shape ``n_control x nx``) appended after the modulation inputs.
    """
    n = model.nx
    A, B, C, R = model.A_sym, model.B_sym, model.C_sym, model.R_sym

    conditional_state, conditional_derivative, _ = conditional_ode(model)
    Sigma = casadi_unvech(conditional_state, n)

    K = cas.SX.sym("K", model.n_control, n)

    excess_state = cas.SX.sym("sig_ex", vech_length(n), 1)
    Xi = casadi_unvech(excess_state, n)

    closed_loop = A - B @ K
    excess_derivative = (
        closed_loop @ Xi
        + Xi @ closed_loop.T
        + Sigma @ (C.T @ cas.inv(R) @ C) @ Sigma
    )

    parameters = cas.vertcat(model.parameter_sym, cas.reshape(K, (model.n_control * n, 1)))
    state = cas.vertcat(conditional_state, excess_state)
    derivative = cas.vertcat(
        conditional_derivative, cas.simplify(casadi_vech(excess_derivative, n))
    )
    return state, derivative, parameters


# --------------------------------------------------------------------------- #
# LQR value function
# --------------------------------------------------------------------------- #
def lqr_backward_ode(model: GaussianModel, M: np.ndarray, N: np.ndarray):
    """Backward LQR Riccati equation for the value function ``V``.

    ``M`` and ``N`` are the state and input weighting matrices.  The returned
    derivative is ``+(A^T V + V A + M - V B N^-1 B^T V)``; integrating it with a
    *positive* step while walking the time grid from its end to its start is the
    backward sweep (see :func:`entopt.integrate.integrate`).
    """
    n = model.nx
    A, B = model.A_sym, model.B_sym

    M = np.asarray(M, dtype=float)
    N = np.asarray(N, dtype=float)
    if M.shape != (n, n):
        raise ValueError(f"state weight M must be {n}x{n}, got {M.shape}")
    if N.shape != (model.n_control, model.n_control):
        raise ValueError(
            f"input weight N must be {model.n_control}x{model.n_control}, got {N.shape}"
        )
    if not np.allclose(M, M.T) or not np.allclose(N, N.T):
        raise ValueError("LQR weights M and N must be symmetric")
    if np.min(np.linalg.eigvalsh(N)) <= 0:
        raise ValueError("input weight N must be positive definite")
    if np.min(np.linalg.eigvalsh(M)) < -1e-12:
        raise ValueError("state weight M must be positive semi-definite")

    state = cas.SX.sym("v", vech_length(n), 1)
    V = casadi_unvech(state, n)

    gain = cas.SX(np.linalg.inv(N)) @ B.T @ V
    derivative = A.T @ V + V @ A + cas.SX(M) - gain.T @ cas.SX(N) @ gain
    return state, cas.simplify(casadi_vech(derivative, n)), model.parameter_sym


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
def build_ode(
    model: GaussianModel,
    ode_type: "OdeType | str" = OdeType.CONDITIONAL,
    *,
    M: np.ndarray | None = None,
    N: np.ndarray | None = None,
):
    """Build ``(state, derivative, parameters)`` for the requested ODE type."""
    ode_type = OdeType(ode_type)
    match ode_type:
        case OdeType.CONDITIONAL:
            return conditional_ode(model)
        case OdeType.CONDITIONAL_SQRT:
            return conditional_sqrt_ode(model)
        case OdeType.CONDITIONAL_BACKWARD:
            return conditional_backward_ode(model)
        case OdeType.CONDITIONAL_BACKWARD_SQRT:
            return conditional_backward_sqrt_ode(model)
        case OdeType.UNCONDITIONAL:
            return unconditional_ode(model)
        case OdeType.LQR_BACKWARD:
            if M is None or N is None:
                raise ValueError("the LQR ODE needs both weight matrices M and N")
            return lqr_backward_ode(model, M, N)
    raise ValueError(f"unhandled ODE type {ode_type!r}")  # pragma: no cover
