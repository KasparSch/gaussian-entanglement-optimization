"""Initial guesses for the periodic optimiser.

The recipe every script in this project uses: start from the algebraic steady
state, drive the system with a trial modulation for a few periods until the
transient has died out, and take the last period as the guess.  Doing it here
once -- instead of copy-pasting it into each script with slightly different
index arithmetic -- also makes the "did it actually settle?" question checkable.
"""

from __future__ import annotations

import warnings

import casadi as cas
import numpy as np

from .control import lqr_gain_series
from .integrate import CONE_PRESERVING_METHODS, integrate, make_step_integrator
from .linalg import vech_length
from .models.base import GaussianModel
from .optimize.config import InitialGuess, PeriodicHorizon
from .riccati import OdeType
from .steady_state import (
    conditional_steady_state,
    excess_noise_steady_state,
    lqr_steady_state,
)

__all__ = [
    "general_method",
    "sinusoidal_modulation",
    "conditional_initial_guess",
    "unconditional_initial_guess",
    "refine_periodic_orbit",
    "periodicity_defect",
]


def sinusoidal_modulation(
    times: np.ndarray,
    *,
    nu_amplitude=0.3,
    xi_amplitude: float = 0.0,
    nu_frequency: float = 2.0,
    xi_frequency: float | None = None,
    nu_phase=0.0,   # scalar, so it broadcasts to any number of traps
    xi_phase: float = np.pi / 2,
    n_modulation: int = 3,
    n_coupling: int = 1,
) -> np.ndarray:
    """A sinusoidal trial modulation.

    Parametric amplification of an oscillator at frequency ``Omega`` is driven at
    ``2 Omega``, which is why the default ``nu_frequency`` is ``2`` in units of
    the normalisation frequency.

    ``n_coupling`` is how many of the *trailing* inputs are coupling modulations;
    the rest are trap stiffnesses.  It has to be told rather than assumed: the
    three-oscillator model modulates three traps and no coupling, so taking the
    last input to be ``xi`` would drive a trap with the coupling amplitude.

    Returns
    -------
    ``(n_modulation, len(times))``
    """
    times = np.asarray(times, dtype=float)
    n_nu = n_modulation - n_coupling
    if n_nu < 0:
        raise ValueError(
            f"{n_modulation} modulation inputs cannot include {n_coupling} couplings"
        )

    amplitudes = np.atleast_1d(np.asarray(nu_amplitude, dtype=float))
    if amplitudes.size == 1:
        amplitudes = np.repeat(amplitudes, n_nu)
    if amplitudes.size != n_nu:
        raise ValueError(f"nu_amplitude must be a scalar or have {n_nu} entries")

    phases = np.atleast_1d(np.asarray(nu_phase, dtype=float))
    if phases.size == 1:
        phases = np.repeat(phases, n_nu)
    if phases.size != n_nu:
        raise ValueError(f"nu_phase must be a scalar or have {n_nu} entries")

    xi_frequency = nu_frequency if xi_frequency is None else xi_frequency

    rows = [
        amplitudes[i] * np.sin(nu_frequency * times + phases[i]) for i in range(n_nu)
    ]
    rows.extend(
        xi_amplitude * np.sin(xi_frequency * times + xi_phase)
        for _ in range(n_coupling)
    )
    return np.vstack(rows) if rows else np.zeros((0, times.size))


def general_method(method: str) -> str:
    """A method valid for *any* ODE, given what the caller asked for.

    The cone-preserving steps exploit structure the excess-noise block has and
    the Riccati and LQR-value blocks do not, so they cannot integrate those.  A
    caller that sets one integrator for the whole run should still get a working
    guess rather than an error about an ODE it never mentioned, so the general
    parts fall back while the unconditional relaxation keeps the benefit.
    """
    return "rk4" if method in CONE_PRESERVING_METHODS else method


def _tile_over_periods(one_period: np.ndarray, n_periods: int) -> np.ndarray:
    """Repeat a one-period signal, along the last axis."""
    reps = [1] * (one_period.ndim - 1) + [n_periods]
    return np.tile(one_period, reps)


def _require_bounded(series, model: GaussianModel, physical, what: str) -> None:
    """Fail with a physical explanation when a settling relaxation blows up.

    A diverged relaxation almost always means the operating point is
    unstabilisable: some mode of ``A`` is orthogonal to ``B``, and with damping
    this small it neither responds to feedback nor decays on its own, so no
    bounded periodic state exists to start from.  The bare "non-finite values"
    message would send the reader after the integrator instead.
    """
    if np.all(np.isfinite(series)):
        return
    margin = model.controllability_margin(physical=physical)
    raise ValueError(
        f"{what} diverged, so there is no bounded periodic state to start from.  "
        f"The distance to uncontrollability is {margin:.2e}; below roughly 7e-3, "
        "and with damping this small, some mode is unstabilisable and the "
        "unconditional problem has no solution at all.  This is a property of "
        "the actuation, not of the numerics -- more actuators, or an operating "
        "point where the modes are neither degenerate nor orthogonal to the "
        "force direction"
    )


def periodicity_defect(
    model: GaussianModel,
    horizon: PeriodicHorizon,
    guess: InitialGuess,
    *,
    ode_type: OdeType = OdeType.CONDITIONAL,
    method: str = "rk4",
    physical: np.ndarray | None = None,
) -> float:
    """Residual of the periodicity constraint, ``max |F(x_{N-1}) - x_0|``.

    Note this needs the *dynamics*: the constraint closes the loop by taking one
    more step from the last stage, so comparing the first and last columns of the
    trajectory measures something else entirely -- those are a step apart even on
    a perfect orbit.
    """
    step, _ = make_step_integrator(model, ode_type, method)
    last = guess.states[:, -1]
    parameters = model.parameter_values(
        guess.modulation[:, -1],
        physical=physical,
        gain=None if guess.gains is None else guess.gains[:, :, -1],
    )
    closed = np.array(step(x0=last, p=parameters, dt=horizon.dt)["xf"]).ravel()
    return float(np.max(np.abs(closed - guess.states[:, 0])))


def refine_periodic_orbit(
    model: GaussianModel,
    horizon: PeriodicHorizon,
    initial_state: np.ndarray,
    modulation: np.ndarray,
    *,
    ode_type: OdeType = OdeType.CONDITIONAL,
    method: str = "rk4",
    gains: np.ndarray | None = None,
    physical: np.ndarray | None = None,
    tolerance: float = 1e-12,
    max_iterations: int = 60,
) -> tuple[np.ndarray, dict]:
    """Solve for the exact fixed point of the one-period shooting map.

    Relaxation -- integrating for many periods and keeping the last one -- only
    *approaches* the limit cycle, geometrically at the closed loop's Floquet
    rate.  Where that rate is close to one the guess still carries a visible
    periodicity defect, and the optimiser then starts infeasible and has to
    repair the orbit while also optimising it.  Where the rate exceeds one,
    relaxation cannot find the orbit at all.

    Newton's method on

    .. math::

        G(x_0) = F^{(N)}(x_0) - x_0 = 0

    has neither problem: it converges quadratically and finds repelling fixed
    points just as readily as attracting ones.  Since ``F`` here is exactly the
    integrator the transcription uses, the resulting trajectory satisfies *every*
    shooting defect and the periodicity closure to machine precision -- the guess
    is feasible for the equality constraints by construction.

    Parameters
    ----------
    initial_state
        Starting point for the Newton iteration, e.g. from relaxation.
    modulation, gains
        The schedules over one period, held fixed.
    tolerance
        Target on ``max |G|``, relative to the magnitude of the state -- an
        absolute threshold would flag a converged orbit as a failure whenever the
        covariance happens to be large.

    Returns
    -------
    ``(states, info)``
        ``states`` is the ``(state_dimension, n_steps)`` orbit; ``info`` records
        ``converged``, ``iterations`` and the initial and final residuals.
    """
    n_steps, dt = horizon.n_steps, horizon.dt
    step, _ = make_step_integrator(model, ode_type, method)

    physical_values = model.physical_values() if physical is None else np.asarray(physical, float)
    n_state = initial_state.size

    # One symbolic sweep through the period gives both the residual and, through
    # CasADi, its exact Jacobian.
    x0 = cas.MX.sym("x0", n_state)
    state = x0
    for k in range(n_steps):
        parameters = cas.vertcat(cas.DM(physical_values), cas.DM(modulation[:, k]))
        if gains is not None:
            parameters = cas.vertcat(
                parameters, cas.DM(gains[:, :, k].reshape(-1, 1, order="F"))
            )
        state = step(x0=state, p=parameters, dt=dt)["xf"]

    residual = state - x0
    residual_function = cas.Function("G", [x0], [residual])
    jacobian_function = cas.Function("dG", [x0], [cas.jacobian(residual, x0)])

    def norm(vector) -> float:
        return float(np.max(np.abs(np.array(vector).ravel())))

    current = np.asarray(initial_state, dtype=float).ravel().copy()
    # Relative to the state's own magnitude: an absolute threshold flags a
    # perfectly converged orbit as a failure whenever the covariance is large.
    threshold = tolerance * max(1.0, norm(current))
    initial_residual = norm(residual_function(current))
    value = initial_residual
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        if value <= threshold:
            iterations -= 1
            break
        G = np.array(residual_function(current)).ravel()
        J = np.array(jacobian_function(current))
        try:
            direction = np.linalg.solve(J, -G)
        except np.linalg.LinAlgError:  # pragma: no cover - singular monodromy
            direction = -np.linalg.lstsq(J, G, rcond=None)[0]

        # Backtrack so a bad Newton step cannot make things worse.
        scale = 1.0
        for _ in range(30):
            candidate = current + scale * direction
            candidate_value = norm(residual_function(candidate))
            if candidate_value < value:
                break
            scale *= 0.5
        else:
            break
        current, value = candidate, candidate_value

    states, _ = integrate(
        model,
        horizon.stage_grid(),
        current,
        modulation=modulation,
        ode_type=ode_type,
        method=method,
        gain_schedule=gains,
        physical=physical_values,
    )
    return states, {
        "converged": value <= threshold,
        "iterations": iterations,
        "initial_residual": initial_residual,
        "residual": value,
    }


def conditional_initial_guess(
    model: GaussianModel,
    horizon: PeriodicHorizon,
    modulation: np.ndarray,
    *,
    n_settle: int = 20,
    method: str = "rk4",
    physical: np.ndarray | None = None,
    refine: bool = True,
) -> InitialGuess:
    """Relax the conditional covariance onto its periodic orbit.

    Parameters
    ----------
    modulation
        ``(n_modulation, n_steps)`` modulation over one period; it is tiled over
        ``n_settle`` periods.
    n_settle
        Number of periods to simulate before harvesting the last one.
    refine
        Follow the relaxation with a Newton solve for the exact fixed point of
        the shooting map (:func:`refine_periodic_orbit`), so the guess satisfies
        every dynamic constraint to machine precision instead of to whatever the
        relaxation happened to reach.  Cheap -- a handful of iterations on a
        10- or 20-dimensional system -- and it is what lets the optimiser start
        feasible.
    """
    modulation = np.asarray(modulation, dtype=float)
    expected = (model.n_modulation, horizon.n_steps)
    if modulation.shape != expected:
        raise ValueError(f"modulation must have shape {expected}, got {modulation.shape}")

    grid = horizon.settling_grid(n_settle)
    schedule = _tile_over_periods(modulation, n_settle)

    x0 = conditional_steady_state(model, physical=physical)
    states, _ = integrate(
        model,
        grid,
        x0,
        modulation=schedule,
        ode_type=OdeType.CONDITIONAL,
        method=general_method(method),
        physical=physical,
    )
    window = horizon.last_period_slice(n_settle)
    orbit = states[:, window]
    residual = None

    if refine:
        orbit, info = refine_periodic_orbit(
            model,
            horizon,
            orbit[:, 0],
            modulation,
            ode_type=OdeType.CONDITIONAL,
            method=general_method(method),
            physical=physical,
        )
        residual = info["residual"]
        if not info["converged"]:
            warnings.warn(
                "the periodic orbit did not converge to machine precision "
                f"(residual {info['residual']:.3g} after {info['iterations']} Newton "
                "steps); the optimiser will start slightly infeasible",
                RuntimeWarning,
                stacklevel=2,
            )
    return InitialGuess(
        states=orbit, modulation=modulation, residual=residual
    )


def unconditional_initial_guess(
    model: GaussianModel,
    horizon: PeriodicHorizon,
    modulation: np.ndarray,
    *,
    M: np.ndarray,
    N: np.ndarray,
    n_settle: int = 20,
    method: str = "rk4",
    physical: np.ndarray | None = None,
    refine: bool = True,
) -> InitialGuess:
    """Relax the stacked ``[Sigma; Xi]`` state onto its periodic orbit.

    The gain schedule comes from integrating the LQR Riccati equation backwards
    from its algebraic steady state.  The *first* period of that backward sweep
    is the converged, periodic part, so that is the one that becomes the guess --
    and the forward simulation then uses exactly that periodic gain, rather than
    mixing a first-period gain with a last-period state as the original scripts
    did.
    """
    modulation = np.asarray(modulation, dtype=float)
    expected = (model.n_modulation, horizon.n_steps)
    if modulation.shape != expected:
        raise ValueError(f"modulation must have shape {expected}, got {modulation.shape}")

    grid = horizon.settling_grid(n_settle)
    schedule = _tile_over_periods(modulation, n_settle)

    matrices = model.matrices(physical=physical)
    V_ss, K_ss = lqr_steady_state(model, M, N, physical=physical)

    value_series, _ = integrate(
        model,
        grid,
        np.asarray(_vech(V_ss)),
        modulation=schedule,
        ode_type=OdeType.LQR_BACKWARD,
        method=general_method(method),
        physical=physical,
        M=M,
        N=N,
    )
    # An unstabilisable mode makes the LQR value relaxation blow up first, before
    # the covariance one; catch it here so the NaNs never reach the gain series.
    _require_bounded(value_series, model, physical, "the LQR value relaxation")

    gains_full = lqr_gain_series(value_series, matrices["B"], N)
    gains_period = gains_full[:, :, : horizon.n_steps]

    Sigma_ss = conditional_steady_state(model, physical=physical, as_vector=False)
    Xi_ss = excess_noise_steady_state(
        model, Sigma_ss, K_ss, physical=physical, as_vector=False
    )
    x0 = np.concatenate([_vech(Sigma_ss), _vech(Xi_ss)])

    states, _ = integrate(
        model,
        grid,
        x0,
        modulation=schedule,
        ode_type=OdeType.UNCONDITIONAL,
        method=method,
        gain_schedule=_tile_over_periods(gains_period, n_settle),
        physical=physical,
    )
    _require_bounded(states, model, physical, "the excess-noise relaxation")

    window = horizon.last_period_slice(n_settle)
    orbit = states[:, window]
    residual = None

    if refine:
        orbit, info = refine_periodic_orbit(
            model,
            horizon,
            orbit[:, 0],
            modulation,
            ode_type=OdeType.UNCONDITIONAL,
            method=method,
            gains=gains_period,
            physical=physical,
        )
        residual = info["residual"]
        if not info["converged"]:
            warnings.warn(
                "the periodic orbit did not converge to machine precision "
                f"(residual {info['residual']:.3g} after {info['iterations']} Newton "
                "steps); the optimiser will start slightly infeasible",
                RuntimeWarning,
                stacklevel=2,
            )
    return InitialGuess(
        states=orbit, modulation=modulation, gains=gains_period, residual=residual
    )


def _vech(matrix):
    from .linalg import vech

    return vech(matrix)
