"""Time integration of the Riccati equations on a uniform grid.

Two families of integrator are available:

``rk1, rk2, rk3, rk4``
    Explicit fixed-step Runge-Kutta, exported as a CasADi ``Function`` so that
    the optimiser can embed a step into its constraints (multiple shooting).
``cvodes, idas``
    CasADi's adaptive SUNDIALS wrappers.  Accurate but not differentiable
    cheaply enough to sit inside the NLP; use them for simulation only.

Every routine here assumes a **uniform** time grid and says so loudly if it is
given anything else -- the original code silently reused a step size taken from
the first two grid points for the whole horizon.

The modulation is a **zero-order hold**: the value at ``t_i`` is used for the
whole interval ``[t_i, t_{i+1}]``, including the internal Runge-Kutta stages.
That is what makes a simulation agree exactly with the optimiser's
piecewise-constant transcription, and it is also why the *overall* accuracy of a
run with a time-varying modulation is first order regardless of which scheme is
chosen.  Refine the grid rather than the scheme when the input varies quickly.
"""

from __future__ import annotations

from typing import Sequence

import casadi as cas
import numpy as np

from .models.base import GaussianModel
from .linalg import casadi_unvech, casadi_vech, vech_length
from .riccati import (
    OdeType,
    build_ode,
    conditional_ode,
    is_backward,
    state_dimension,
    uses_gain,
)

__all__ = [
    "FIXED_STEP_METHODS",
    "CONE_PRESERVING_METHODS",
    "GENERAL_STEP_METHODS",
    "ADAPTIVE_METHODS",
    "uniform_step",
    "make_step_integrator",
    "make_derivative_function",
    "integrate",
]

FIXED_STEP_METHODS = ("rk1", "rk2", "rk3", "rk4", "congruence")

#: Methods that keep the excess noise inside the positive-semidefinite
#: cone by construction rather than by constraint.  With one of these, a
#: transcription only has to constrain the *first* stage: the defects then
#: carry it to every other one.  See docs/positive-definiteness.md.
CONE_PRESERVING_METHODS = ("congruence",)

#: Methods that work on *any* ODE type.  The cone-preserving ones exploit
#: structure specific to the excess-noise block, so they are not general.
GENERAL_STEP_METHODS = tuple(
    m for m in FIXED_STEP_METHODS if m not in CONE_PRESERVING_METHODS
)
ADAPTIVE_METHODS = ("cvodes", "idas")


def uniform_step(t_grid: np.ndarray, *, rtol: float = 1e-9) -> float:
    """Return the step size of a uniform grid, raising if it is not uniform."""
    t_grid = np.asarray(t_grid, dtype=float)
    if t_grid.ndim != 1 or t_grid.size < 2:
        raise ValueError(f"time grid must be 1-D with at least 2 points, got shape {t_grid.shape}")
    steps = np.diff(t_grid)
    if np.any(steps <= 0):
        raise ValueError("time grid must be strictly increasing")
    if np.ptp(steps) > rtol * np.abs(steps.mean()) + 1e-15:
        raise ValueError(
            "time grid is not uniform; the integrators here are built once for a "
            f"single step size (min {steps.min():g}, max {steps.max():g})"
        )
    return float(steps.mean())


# --------------------------------------------------------------------------- #
# symbolic integrator factories
# --------------------------------------------------------------------------- #
def make_derivative_function(
    model: GaussianModel,
    ode_type: "OdeType | str" = OdeType.CONDITIONAL,
    **ode_kwargs,
) -> cas.Function:
    """CasADi ``Function`` mapping ``(x, p) -> dx/dt``."""
    state, derivative, parameters = build_ode(model, ode_type, **ode_kwargs)
    return cas.Function("ode_rhs", [state, parameters], [derivative], ["x", "p"], ["dx"])


#: Two-point Gauss-Legendre nodes and weights on ``[0, 1]``.  The weights are
#: *positive*, which is what keeps the source term inside the cone; a quadrature
#: with a negative weight would give away the whole construction.
_GAUSS_NODES = (0.5 - 3.0 ** 0.5 / 6.0, 0.5 + 3.0 ** 0.5 / 6.0)
_GAUSS_WEIGHTS = (0.5, 0.5)


def _exponential_series(F, order: int = 4):
    """Powers ``F^k / k!`` for ``k = 0..order``.

    Computed once per step and reused for every propagator the step needs:
    ``exp(F s)`` for different ``s`` is then a *scalar*-weighted sum of the same
    matrices, not a fresh sequence of matrix products.  Three propagators per
    step would otherwise cost three times the matrix multiplications.
    """
    identity = cas.SX.eye(F.shape[0]) if isinstance(F, cas.SX) else cas.MX.eye(F.shape[0])
    terms = [identity]
    for k in range(1, order + 1):
        terms.append(terms[-1] @ F / k)
    return terms


def _propagator_from_series(terms, s):
    """``exp(F s)``, truncated, from the shared powers.

    The truncation sets the accuracy but *not* the structure: whatever this
    returns, ``Phi Xi Phi^T`` is a congruence and stays in the cone.
    """
    total = terms[0]
    weight = 1.0
    for term in terms[1:]:
        weight = weight * s
        total = total + term * weight
    return total


def _hermite(y0, y1, f0, f1, h, u):
    """Cubic Hermite interpolant of a step, evaluated at fraction ``u``.

    Used to get ``Sigma`` at the quadrature nodes from the *one* RK4 pass the
    step already makes, rather than re-integrating to each node.  Third-order
    accurate, which is enough: the interpolated value only enters the source
    term, and that term is multiplied by ``h``, so an ``O(h^3)`` error there is
    ``O(h^4)`` in the result -- the scheme's own order.
    """
    u2 = u * u
    u3 = u2 * u
    return (
        (2 * u3 - 3 * u2 + 1) * y0
        + (u3 - 2 * u2 + u) * h * f0
        + (-2 * u3 + 3 * u2) * y1
        + (u3 - u2) * h * f1
    )


def _make_congruence_step(model: GaussianModel, order: int = 4):
    """A cone-preserving step for the stacked unconditional state.

    ``Sigma`` follows its Riccati equation under RK4 as usual.  ``Xi`` obeys a
    *linear* Lyapunov equation, and over one stage its coefficient
    ``F = A - BK`` is constant -- the modulation and the gain are both held over
    a stage -- so the exact update is

        Xi+ = Phi Xi Phi^T + int_0^h Phi(s) S(t+h-s) Phi(s)^T ds ,

    a congruence plus an integral of positive semidefinite matrices.  Both parts
    are in the cone for *any* approximation of ``Phi`` and any quadrature with
    positive weights, so ``Xi`` cannot leave it however coarse the grid.

    The source ``S = Sigma C^T R^-1 C Sigma`` varies over the step through
    ``Sigma``; its value at the quadrature nodes comes from a cubic Hermite
    interpolant of the same RK4 pass that advances ``Sigma``, so the step costs
    one Riccati solve rather than three.
    """
    n = model.nx
    block = vech_length(n)

    conditional_state, conditional_derivative, model_parameters = conditional_ode(model)
    conditional_rhs = cas.Function(
        "cond_rhs", [conditional_state, model_parameters], [conditional_derivative]
    )
    # The measurement information rate is inverted *here*, in SX: an inv node
    # built on MX has no eval_sx, and the transcription expands to SX.
    information_sym = model.C_sym.T @ cas.inv(model.R_sym) @ model.C_sym
    plant = cas.Function(
        "plant", [model_parameters], [model.A_sym, model.B_sym, information_sym]
    )

    n_model = int(model_parameters.shape[0])
    x0 = cas.MX.sym("x0", 2 * block)
    p = cas.MX.sym("p", n_model + model.n_gain)
    dt = cas.MX.sym("dt")

    model_p = p[0:n_model]
    K = cas.reshape(p[n_model:], model.n_control, n)
    A, B, information = plant(model_p)
    F = A - B @ K

    conditional_0 = x0[0:block]
    Xi = casadi_unvech(x0[block:], n)

    # One RK4 pass for Sigma; its end derivative feeds the interpolant.
    k1 = conditional_rhs(conditional_0, model_p)
    k2 = conditional_rhs(conditional_0 + dt / 2 * k1, model_p)
    k3 = conditional_rhs(conditional_0 + dt / 2 * k2, model_p)
    k4 = conditional_rhs(conditional_0 + dt * k3, model_p)
    conditional_1 = conditional_0 + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    f1 = conditional_rhs(conditional_1, model_p)

    terms = _exponential_series(F * dt, order)
    full = _propagator_from_series(terms, 1.0)
    excess = full @ Xi @ full.T
    for node, weight in zip(_GAUSS_NODES, _GAUSS_WEIGHTS):
        Sigma_node = casadi_unvech(
            _hermite(conditional_0, conditional_1, k1, f1, dt, node), n
        )
        source = Sigma_node @ information @ Sigma_node
        propagated = _propagator_from_series(terms, 1.0 - node)
        excess = excess + weight * dt * (propagated @ source @ propagated.T)

    xf = cas.vertcat(conditional_1, casadi_vech(0.5 * (excess + excess.T), n))
    return cas.Function("ode_step", [x0, p, dt], [xf], ["x0", "p", "dt"], ["xf"])


def make_step_integrator(
    model: GaussianModel,
    ode_type: "OdeType | str" = OdeType.CONDITIONAL,
    method: str = "rk4",
    **ode_kwargs,
) -> tuple[cas.Function, cas.Function]:
    """Build a one-step fixed-step integrator ``(x0, p, dt) -> xf``.

    Returns
    -------
    ``(step, rhs)``
        ``step`` advances the state by ``dt``; ``rhs`` is the raw derivative,
        handy for residual checks.
    """
    if method not in FIXED_STEP_METHODS:
        raise ValueError(
            f"unknown fixed-step method {method!r}; choose from {FIXED_STEP_METHODS}"
        )

    state, derivative, parameters = build_ode(model, ode_type, **ode_kwargs)
    rhs = cas.Function("ode_rhs", [state, parameters], [derivative], ["x", "p"], ["dx"])

    if method == "congruence":
        if OdeType(ode_type) is not OdeType.UNCONDITIONAL:
            raise ValueError(
                "the congruence step is defined for the unconditional ODE only: it "
                "relies on the excess-noise block obeying a *linear* Lyapunov "
                f"equation, which {OdeType(ode_type).value!r} does not"
            )
        return _make_congruence_step(model), rhs

    x0 = cas.MX.sym("x0", state.shape[0])
    p = cas.MX.sym("p", parameters.shape[0])
    dt = cas.MX.sym("dt")

    match method:
        case "rk1":  # explicit Euler
            k1 = rhs(x0, p)
            xf = x0 + dt * k1
        case "rk2":  # Heun / explicit trapezoid
            k1 = rhs(x0, p)
            k2 = rhs(x0 + dt * k1, p)
            xf = x0 + dt / 2 * (k1 + k2)
        case "rk3":  # Kutta's third-order rule
            k1 = rhs(x0, p)
            k2 = rhs(x0 + dt / 2 * k1, p)
            k3 = rhs(x0 - dt * k1 + 2 * dt * k2, p)
            xf = x0 + dt / 6 * (k1 + 4 * k2 + k3)
        case "rk4":  # classical Runge-Kutta
            k1 = rhs(x0, p)
            k2 = rhs(x0 + dt / 2 * k1, p)
            k3 = rhs(x0 + dt / 2 * k2, p)
            k4 = rhs(x0 + dt * k3, p)
            xf = x0 + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    step = cas.Function("ode_step", [x0, p, dt], [xf], ["x0", "p", "dt"], ["xf"])
    return step, rhs


def _make_adaptive_integrator(model, ode_type, method, dt, **ode_kwargs) -> cas.Function:
    state, derivative, parameters = build_ode(model, ode_type, **ode_kwargs)
    dae = {"x": state, "p": parameters, "ode": derivative}
    return cas.integrator("ode_step", method, dae, 0.0, dt)


# --------------------------------------------------------------------------- #
# time marching
# --------------------------------------------------------------------------- #
def _modulation_columns(modulation, n_modulation: int, n_t: int) -> np.ndarray:
    """Normalise the modulation argument to an ``(n_modulation, n_t)`` array."""
    if modulation is None:
        return np.zeros((n_modulation, n_t))
    array = np.asarray(modulation, dtype=float)
    if array.ndim == 1:
        if n_modulation == 1:
            array = array[None, :]
        elif array.size == n_modulation:
            array = np.tile(array[:, None], (1, n_t))
        else:
            raise ValueError(
                f"1-D modulation of length {array.size} is ambiguous for "
                f"n_modulation={n_modulation}"
            )
    if array.shape[0] != n_modulation:
        raise ValueError(
            f"modulation must have {n_modulation} rows "
            f"({', '.join(map(str, range(n_modulation)))}), got shape {array.shape}"
        )
    if array.shape[1] != n_t:
        raise ValueError(
            f"modulation has {array.shape[1]} samples but the time grid has {n_t}"
        )
    return array


def _gain_slices(gain_schedule, model: GaussianModel, n_t: int):
    """Normalise a gain schedule to something indexable by time step."""
    if gain_schedule is None:
        return None
    gains = np.asarray(gain_schedule, dtype=float)
    if gains.ndim == 2:
        gains = np.repeat(gains[:, :, None], n_t, axis=2)
    if gains.shape[:2] != (model.n_control, model.nx):
        raise ValueError(
            f"gain schedule must have shape ({model.n_control}, {model.nx}, n_t), "
            f"got {gains.shape}"
        )
    if gains.shape[2] < n_t:
        raise ValueError(
            f"gain schedule covers {gains.shape[2]} steps but the grid has {n_t}"
        )
    return gains


def integrate(
    model: GaussianModel,
    t_grid: Sequence[float] | np.ndarray,
    x0: np.ndarray,
    *,
    modulation=None,
    ode_type: "OdeType | str" = OdeType.CONDITIONAL,
    method: str = "rk4",
    gain_schedule: np.ndarray | None = None,
    physical: np.ndarray | None = None,
    M: np.ndarray | None = None,
    N: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a Riccati equation over a uniform time grid.

    Parameters
    ----------
    x0
        Initial state for forward ODEs, *terminal* state for backward ones.
    modulation
        ``(n_modulation, n_t)`` schedule, a constant ``(n_modulation,)`` vector,
        or ``None`` for no modulation.
    gain_schedule
        ``(n_control, nx, n_t)`` feedback gains; required by the unconditional
        ODE, rejected by the others.
    physical
        Override the model's physical constants for this run.

    Returns
    -------
    ``(states, t_grid)``
        ``states`` has shape ``(state_dimension, n_t)`` with column ``i``
        belonging to ``t_grid[i]`` -- for backward ODEs too, so the result is
        always in forward time order.
    """
    ode_type = OdeType(ode_type)
    t_grid = np.asarray(t_grid, dtype=float)
    dt = uniform_step(t_grid)
    n_t = t_grid.size

    x0 = np.asarray(x0, dtype=float).ravel()
    expected = state_dimension(model, ode_type)
    if x0.size != expected:
        raise ValueError(
            f"initial state for the {ode_type} ODE must have {expected} entries, got {x0.size}"
        )

    modulation_columns = _modulation_columns(modulation, model.n_modulation, n_t)

    if uses_gain(ode_type):
        if gain_schedule is None:
            raise ValueError("the unconditional ODE requires a gain_schedule")
        gains = _gain_slices(gain_schedule, model, n_t)
    else:
        if gain_schedule is not None:
            raise ValueError(f"the {ode_type} ODE does not take a gain_schedule")
        gains = None

    ode_kwargs = {"M": M, "N": N} if ode_type is OdeType.LQR_BACKWARD else {}

    if method in FIXED_STEP_METHODS:
        step, _ = make_step_integrator(model, ode_type, method, **ode_kwargs)

        def advance(state, parameters):
            return step(x0=state, p=parameters, dt=dt)["xf"]
    elif method in ADAPTIVE_METHODS:
        integrator = _make_adaptive_integrator(model, ode_type, method, dt, **ode_kwargs)

        def advance(state, parameters):
            return integrator(x0=state, p=parameters)["xf"]
    else:
        raise ValueError(
            f"unknown integration method {method!r}; choose from "
            f"{FIXED_STEP_METHODS + ADAPTIVE_METHODS}"
        )

    # Step order: forward ODEs march 0 -> n_t-1, backward ones n_t-1 -> 0.
    indices = range(n_t - 1, 0, -1) if is_backward(ode_type) else range(n_t - 1)

    states = np.zeros((expected, n_t))
    current = x0
    states[:, n_t - 1 if is_backward(ode_type) else 0] = current

    for i in indices:
        parameters = model.parameter_values(
            modulation_columns[:, i],
            physical=physical,
            gain=None if gains is None else gains[:, :, i],
        )
        current = np.array(advance(current, parameters)).ravel()
        states[:, i - 1 if is_backward(ode_type) else i + 1] = current

    return states, t_grid


def integration_residual(
    model: GaussianModel,
    state: np.ndarray,
    modulation=None,
    *,
    ode_type: "OdeType | str" = OdeType.CONDITIONAL,
    gain: np.ndarray | None = None,
    physical: np.ndarray | None = None,
    M: np.ndarray | None = None,
    N: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate ``dx/dt`` at a single point -- zero at a genuine steady state."""
    ode_type = OdeType(ode_type)
    ode_kwargs = {"M": M, "N": N} if ode_type is OdeType.LQR_BACKWARD else {}
    rhs = make_derivative_function(model, ode_type, **ode_kwargs)
    parameters = model.parameter_values(modulation, physical=physical, gain=gain)
    return np.array(rhs(np.asarray(state, dtype=float).ravel(), parameters)).ravel()
