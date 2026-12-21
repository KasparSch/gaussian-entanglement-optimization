"""Periodic entanglement optimisation by direct multiple shooting.

One transcription covers every optimisation the project performs.  The decision
variables of a stage ``k = 0 .. N-1`` are, in this order:

===========  =======================================  ==========================
block        size                                     present when
===========  =======================================  ==========================
``x``        ``10`` (conditional) / ``20`` (uncond.)   always
``K``        ``n_control * nx``                        the gain is optimised
``u``        ``n_modulation``                          the modulation is optimised
``V``        ``nx * 2``                                witness placement is per-stage
===========  =======================================  ==========================

plus a single trailing ``V`` block when the witness is terminal.  Constraints are
the shooting defects ``F(x_k) - x_{k+1} = 0``, closed periodically with
``F(x_{N-1}) - x_0 = 0``, and the symplectic normalisation ``V^T J V = J_1``.

The objective is the variational form of the smallest symplectic eigenvalue of
the partially transposed state,

.. math::

    \\min_{V:\\;V^\\mathsf{T} J V = J_1}\\ \\operatorname{tr}
        \\left(V^\\mathsf{T}\\,\\Theta\\,\\Sigma\\,\\Theta\\, V\\right) = 2\\tilde\\nu_{\\min},

so the optimal objective equals ``2 nu_min`` and the logarithmic negativity is
``-log(objective / (2 * vacuum))``.  :meth:`PeriodicSolution.witness_consistency`
checks that identity against a direct eigenvalue computation -- if the witness
box bounds bind, the NLP objective is an upper bound rather than the true value,
and that check is what catches it.

Unlike the original scripts, nothing here decodes the solution with hand-counted
strides such as ``w_opt[0:-8:28]``: the layout is recorded while it is built.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import casadi as cas
import numpy as np

from ..control import flatten_gain_series, unflatten_gain_series
from ..gaussian import logarithmic_negativity, symplectic_eigenvalues
from ..integrate import CONE_PRESERVING_METHODS, make_step_integrator
from ..linalg import (
    casadi_unvec_lower,
    diagonal_positions,
    lower_diagonal_positions,
    symplectic_form,
    unvech,
    vec_lower,
    vech_length,
)
from ..models.base import GaussianModel
from ..riccati import OdeType, state_dimension
from .harmonic import FourierBasis
from .config import (
    ControlRateMode,
    PsdEncoding,
    CostWeights,
    EntanglementTarget,
    ExcessNoiseBounds,
    GainBounds,
    InitialGuess,
    ModulationBound,
    ModulationBounds,
    PeriodBounds,
    PeriodicHorizon,
    QuadraticCostWeights,
    SolverOptions,
    Transcription,
    WitnessPlacement,
    EntanglementCost,
)

__all__ = [
    "default_witness",
    "PeriodicEntanglementProblem",
    "PeriodicSolution",
    "attempt_solve",
    "scan_period",
    "PeriodScan",
    "solve_with_retries",
]

#: Default box half-width for the witness entries.  The original scripts used
#: ``1.0``, which can bind on a strongly squeezed state and then silently report
#: an objective larger than the true ``2 nu_min``.
DEFAULT_WITNESS_BOUND = 10.0

#: Relative size of the discarded ODE residual above which a frequency-domain
#: solution is not to be trusted: the harmonics it carries satisfy the equation
#: exactly, and this is what is left over in the ones it does not.
#:
#: A tenth of a percent, which the measurements put between the two regimes
#: rather than at a round number.  On a smooth optimum the residual falls by
#: about a factor ten per two harmonics and passes this by ``M = 6`` on its way
#: to ``1e-7``; where the drive is clipped by its box it stalls near ``7e-3``
#: and never gets there, which is exactly the case worth reporting.
HARMONIC_RESIDUAL_TOLERANCE = 1e-3

#: Lower bound on each witness term, as a multiple of ``2 * vacuum``, when the
#: cost takes its logarithm.  ``ln`` needs a strictly positive argument, and
#: IPOPT keeps inequality constraints feasible only up to its slacks, so the
#: bound sits a margin above zero rather than at it.  It excludes nothing
#: physical: a term this small would mean ``E_N > ln(1e6) = 13.8``.
LOG_COST_FLOOR = 1e-6

#: Below this PBH controllability margin an unconditional problem is reported as
#: physically ill-posed rather than left to fail as a numerical mystery.
#:
#: Calibrated against two independent sweeps and two different ways of losing
#: controllability, both measured with the gain regulariser in place:
#:
#: =========================  ==========  ==========
#: point                      margin      outcome
#: =========================  ==========  ==========
#: ``g/c = 0.30``             ``1.9e-2``  converged
#: ``m_2/m_1 = 1.45``         ``1.1e-2``  converged
#: ``m_2/m_1 = 1.0156``       ``9.0e-3``  converged
#: ``g/c = 0.1067``           ``7.3e-3``  converged
#: ``m_2/m_1 = 1.0619``       ``6.1e-3``  **failed**
#: ``m_2/m_1 = 1.1233``       ``2.7e-3``  **failed**
#: ``g/c = 0.01``             ``6.9e-4``  **failed**
#: ``m_2/m_1 = 1.1778``       ``1.1e-6``  uncontrollable
#: =========================  ==========  ==========
#:
#: The two groups are separated by only 18%, so this is not a bright line: read
#: it as "below here it is certainly hopeless", not as a guarantee that
#: everything above converges.
CONTROLLABILITY_WARNING_THRESHOLD = 7e-3


def default_witness(nx: int, n_modes: int) -> np.ndarray:
    """A witness that satisfies ``V^T J V = J_1`` exactly.

    Takes the first position quadrature and its conjugate momentum, i.e. columns
    ``0`` and ``n_modes`` of the identity.  Two of the original scripts started
    from ``[e_1, e_2]`` or ``[e_1, e_4]``, which are *not* conjugate pairs and so
    violate the equality constraint from iteration zero.
    """
    V = np.zeros((nx, 2))
    V[0, 0] = 1.0
    V[n_modes, 1] = 1.0
    return V


def _determinant(matrix, n: int):
    """Determinant by cofactor expansion.

    CasADi's own ``det`` builds a node that cannot be evaluated numerically in an
    ``MXFunction``, which makes it useless for the diagnostics that evaluate the
    constraint vector.  Laplace expansion produces plain arithmetic instead;
    ``n`` is at most the phase-space dimension, so the cost is irrelevant.
    """
    if n == 1:
        return matrix[0, 0]
    if n == 2:
        return matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]

    total = 0
    for column in range(n):
        rows = [r for r in range(1, n)]
        columns = [c for c in range(n) if c != column]
        minor = cas.horzcat(*[cas.vertcat(*[matrix[r, c] for r in rows]) for c in columns])
        sign = 1 if column % 2 == 0 else -1
        total = total + sign * matrix[0, column] * _determinant(minor, n - 1)
    return total


def _principal_minor_residuals(matrix, n: int, *, skip_diagonal: bool = True):
    """All principal minors of a symmetric matrix -- non-negative iff it is PSD.

    Note this is *every* principal minor, not just the leading ones: the leading
    minors characterise positive *definiteness*, and `diag(0, -1)` shows they say
    nothing about semidefiniteness.  For a 4x4 that is 11 determinants once the
    1x1 minors are skipped, those being the diagonal entries the box bounds
    already pin down.
    """
    from itertools import combinations

    residuals = []
    for size in range(2 if skip_diagonal else 1, n + 1):
        for indices in combinations(range(n), size):
            submatrix = cas.vertcat(
                *[cas.horzcat(*[matrix[i, j] for j in indices]) for i in indices]
            )
            residuals.append(_determinant(submatrix, size))
    return residuals


def _uncertainty_residuals(Sigma, vacuum: float):
    """Two expressions that are non-negative exactly when ``nu_min >= vacuum``.

    For a two-mode Gaussian state the symplectic eigenvalues satisfy

    ``nu_+^2 + nu_-^2 = Delta``   and   ``nu_+^2 nu_-^2 = det Sigma``

    with the *seralian* ``Delta = det A + det B + 2 det C`` taken from the
    mode-wise block form ``Sigma = [[A, C], [C^T, B]]``.  Both roots of
    ``x^2 - Delta x + det Sigma`` are therefore at least ``vacuum^2`` iff

    * ``Delta >= 2 vacuum^2``  (the vertex sits to the right of the bound), and
    * ``vacuum^4 - Delta vacuum^2 + det Sigma >= 0``  (the parabola is still
      non-negative there).

    Two polynomial rows per stage, and unlike positive-definiteness they pin the
    state down where it matters: without them the optimiser happily drives the
    covariance *singular*, which is positive-semidefinite yet reports infinite
    entanglement.
    """
    A = cas.vertcat(
        cas.horzcat(Sigma[0, 0], Sigma[0, 2]), cas.horzcat(Sigma[2, 0], Sigma[2, 2])
    )
    B = cas.vertcat(
        cas.horzcat(Sigma[1, 1], Sigma[1, 3]), cas.horzcat(Sigma[3, 1], Sigma[3, 3])
    )
    C = cas.vertcat(
        cas.horzcat(Sigma[0, 1], Sigma[0, 3]), cas.horzcat(Sigma[2, 1], Sigma[2, 3])
    )

    def det2(M):
        return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]

    delta = det2(A) + det2(B) + 2 * det2(C)
    determinant = _determinant(Sigma, 4)
    v2 = vacuum**2
    return [delta - 2 * v2, v2**2 - delta * v2 + determinant]


def _covariance_bounds(nx: int, *, diagonal_min: float, diagonal_max: float):
    """Box bounds for one packed covariance block."""
    length = vech_length(nx)
    lower = np.full(length, -cas.inf)
    upper = np.full(length, cas.inf)
    diagonal = diagonal_positions(nx)
    lower[diagonal] = diagonal_min
    upper[diagonal] = diagonal_max
    return lower, upper


# --------------------------------------------------------------------------- #
# problem
# --------------------------------------------------------------------------- #
class PeriodicEntanglementProblem:
    """Build and solve the periodic entanglement NLP.

    Parameters
    ----------
    model
        The Gaussian system.
    horizon
        Period and number of shooting intervals.
    ode_type
        :attr:`~entopt.riccati.OdeType.CONDITIONAL` optimises the filtered state
        only; :attr:`~entopt.riccati.OdeType.UNCONDITIONAL` also propagates the
        excess noise and therefore needs a feedback gain.
    optimise_modulation, optimise_gain
        Which blocks become decision variables.  Whatever is not optimised must
        be supplied through ``fixed_modulation`` / ``fixed_gains``.
    optimise_period
        Make the limit-cycle period a decision variable.  It enters as a
        dimensionless scale on ``horizon.period``, bounded by ``period_bounds``;
        read :class:`~entopt.optimize.config.PeriodBounds` before switching this
        on, and prefer :func:`scan_period` when the right period is not already
        approximately known.
    period_bounds
        Box (and optional anchoring penalty) on the period scale.
    target
        Which covariance the witness acts on -- ``Sigma`` or ``Sigma + Xi``; see
        :class:`~entopt.optimize.config.EntanglementTarget`.  Defaults to the
        state the ODE type is about, so leaving it unset reproduces the
        behaviour of the original scripts.  Both covariance blocks are decision
        variables either way.
    theta
        Partial-transpose matrix; defaults to transposing the last mode.
    cost
        What the objective maximises: ``"singular"`` (E_N at one instant),
        ``"integral"`` (the period average of ``nu_min``) or
        ``"integral-logneg"`` (the period average of E_N itself); see
        :class:`~entopt.optimize.config.EntanglementCost`.  Defaults to
        ``"singular"``.
    witness_placement
        The older way to choose between the first two: terminal or per-stage.
        Still accepted; it must agree with ``cost`` if both are given.
    witness_bound
        Box half-width on the witness entries.
    enforce_physical_cost
        Constrain each witness term to be non-negative.  One cheap row per
        witness; it stops the solver from chasing an unbounded objective through
        an indefinite "covariance", which only the diagonal bounds would
        otherwise permit.  Leave it on.
    enforce_uncertainty_relation
        Additionally impose ``nu_min >= vacuum`` on every stage, as two
        polynomial inequalities per covariance block (see
        :func:`_uncertainty_residuals`).  The exact Riccati flow preserves this
        automatically, so on a fine enough grid it is redundant; on a coarse one
        it is what stops the optimiser from "finding" entanglement in a state
        that is not a quantum state at all.  Off by default because the extra
        non-convex rows cost iterations.  Two modes only.
    transcription
        How the periodic problem becomes a finite set of unknowns:
        ``"shooting"`` (the default, and what every notebook uses) carries one
        state per stage and ties them with an integrator; ``"harmonic"`` carries
        Fourier coefficients and imposes the ODE in frequency.  See
        :class:`~entopt.optimize.config.Transcription`.
    n_harmonics
        For the harmonic transcription: how many cosine/sine pairs above the
        mean.  This is its accuracy knob, in place of the stage count, and it
        must be small enough for the horizon's grid to resolve
        (``<= (n_steps - 1) // 2``).  ``None`` takes the largest the grid allows,
        which is exact on that grid and no cheaper than shooting -- fine as a
        reference, wasteful as a working setting.  The grid itself stays: bounds,
        the PSD encoding and the witness are pointwise statements and are still
        imposed on every sample.

        Every periodic unknown is a trigonometric polynomial: the covariance
        blocks, the drive ``p(t)`` and the feedback gain ``K(t)``.  A single
        integer gives them all the same band; a mapping gives each its own::

            n_harmonics={"state": 12, "modulation": 3, "gain": 6}

        which is usually what you want.  The drive is the thing being designed
        and a handful of harmonics is often the point -- a drive with three is a
        protocol an experiment can actually generate -- while the state has to
        carry the *response*, and a quadratic right-hand side doubles the band
        before the projection sees it.  Unlisted entries follow ``"state"``.
    modulation_bound
        For the harmonic transcription: how ``max|p|`` is imposed on a drive that
        is now a function rather than a table -- as a power budget
        (``"energy"``, the default), as a guaranteed ceiling on the peak
        (``"amplitude"``), or pointwise on a fine grid (``"samples"``).  See
        :class:`~entopt.optimize.config.ModulationBound`; the three agree on a
        pure sinusoid and differ on everything else.
    box_oversampling
        For the harmonic transcription: how finely the *state* and gain boxes --
        and the modulation box under ``modulation_bound="samples"`` -- are
        imposed, as a multiple of the sample grid.  A bound on a trigonometric
        polynomial at its samples does not bound it *between* them -- a band of
        ``M`` on ``N`` samples can overshoot by about ``(M pi / N)^2 / 2``, which
        was 6.7% measured at ``M = 8`` on 48 samples.  Since the rows are linear
        in the coefficients they are cheap, so the default imposes them on a grid
        four times finer, taking that to well under a percent.  ``1`` restores
        bounds at the samples only.
    physical
        Override the model's physical constants for this problem, e.g. to sweep
        a mass ratio without rebuilding the model.
    """

    def __init__(
        self,
        model: GaussianModel,
        horizon: PeriodicHorizon,
        *,
        ode_type: "OdeType | str" = OdeType.CONDITIONAL,
        optimise_modulation: bool = True,
        optimise_gain: bool = False,
        target: "EntanglementTarget | str | None" = None,
        theta: np.ndarray | None = None,
        cost: "EntanglementCost | str | None" = None,
        witness_placement: "WitnessPlacement | str | None" = None,
        optimise_period: bool = False,
        period_bounds: PeriodBounds | None = None,
        modulation_bounds: ModulationBounds | None = None,
        gain_bounds: GainBounds | None = None,
        excess_bounds: ExcessNoiseBounds | None = None,
        weights: "CostWeights | QuadraticCostWeights | None" = None,
        integrator: str = "rk4",
        witness_bound: float = DEFAULT_WITNESS_BOUND,
        enforce_physical_cost: bool = True,
        enforce_excess_psd: bool = True,
        psd_encoding: PsdEncoding | str = PsdEncoding.CHOLESKY,
        psd_stages: str = "all",
        psd_floor: float = 1e-9,
        enforce_uncertainty_relation: bool = False,
        transcription: "Transcription | str" = Transcription.SHOOTING,
        n_harmonics: "int | Mapping[str, int] | None" = None,
        modulation_bound: "ModulationBound | str" = ModulationBound.ENERGY,
        box_oversampling: int = 4,
        physical: np.ndarray | None = None,
        fixed_modulation: np.ndarray | None = None,
        fixed_gains: np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.horizon = horizon
        self.ode_type = OdeType(ode_type)
        self.optimise_modulation = bool(optimise_modulation)
        self.optimise_gain = bool(optimise_gain)
        self.cost = self._resolve_cost(cost, witness_placement)
        self.witness_placement = self.cost.placement
        self.optimise_period = bool(optimise_period)
        self.period_bounds = period_bounds or PeriodBounds()
        self.modulation_bounds = modulation_bounds or ModulationBounds()
        self.gain_bounds = gain_bounds or GainBounds()
        self.excess_bounds = excess_bounds or ExcessNoiseBounds()
        self.weights = weights or CostWeights()
        self.integrator = integrator
        self.witness_bound = float(witness_bound)
        self.enforce_physical_cost = bool(enforce_physical_cost)
        if self.cost.logarithmic and not self.enforce_physical_cost:
            # Without the positivity row an iterate can hand ln a non-positive
            # trace, and the solve fails on NaN rather than on anything physical.
            raise ValueError(
                "cost='integral-logneg' takes the logarithm of every witness term, "
                "so it needs enforce_physical_cost=True to keep them positive"
            )
        self.enforce_excess_psd = bool(enforce_excess_psd)
        self.psd_encoding = PsdEncoding(psd_encoding)
        if psd_stages not in ("all", "objective", "first"):
            raise ValueError(
                f"psd_stages must be 'all', 'objective' or 'first', got {psd_stages!r}"
            )
        self.psd_stages = psd_stages
        self.psd_floor = float(psd_floor)
        self.enforce_uncertainty_relation = bool(enforce_uncertainty_relation)
        self.transcription = Transcription(transcription)
        self.n_harmonics = n_harmonics
        if n_harmonics is not None and self.transcription is Transcription.SHOOTING:
            raise ValueError(
                "n_harmonics belongs to the harmonic transcription; pass "
                "transcription='harmonic' to use it"
            )
        self.modulation_bound = ModulationBound(modulation_bound)
        self.box_oversampling = int(box_oversampling)
        if self.box_oversampling < 1:
            raise ValueError(
                f"box_oversampling must be at least 1, got {box_oversampling}"
            )
        # Built here rather than in build(), so an impossible harmonic count is
        # refused when the problem is described rather than when it is assembled.
        self.bases = (
            self._resolve_bases(horizon, n_harmonics)
            if self.transcription is Transcription.HARMONIC
            else {}
        )
        #: The state's basis, which is the one the ODE residual is projected onto
        #: and the one a solution is read back through.  ``None`` for shooting.
        self.basis = self.bases.get("state")
        if self.enforce_uncertainty_relation and model.n_modes != 2:
            raise NotImplementedError(
                "the closed-form uncertainty constraint is derived for two modes; "
                f"this model has {model.n_modes}"
            )
        self.physical = (
            model.physical_values() if physical is None else np.asarray(physical, dtype=float)
        )
        self.theta = model.partial_transpose() if theta is None else np.asarray(theta, float)

        self.is_unconditional = self.ode_type is OdeType.UNCONDITIONAL
        self.n_state = state_dimension(model, self.ode_type)

        if target is None:
            target = (
                EntanglementTarget.UNCONDITIONAL
                if self.is_unconditional
                else EntanglementTarget.CONDITIONAL
            )
        self.target = EntanglementTarget(target)
        if self.target.needs_excess_noise and not self.is_unconditional:
            raise ValueError(
                f"target {self.target.value!r} needs the excess-noise block; "
                "build the problem with ode_type='unconditional'"
            )

        if self.is_unconditional:
            if not self.optimise_gain and fixed_gains is None:
                raise ValueError(
                    "the unconditional problem needs a gain: set optimise_gain=True "
                    "or pass fixed_gains"
                )
        else:
            if self.optimise_gain or fixed_gains is not None:
                raise ValueError("the conditional problem has no feedback gain")

        if not self.optimise_modulation and fixed_modulation is None:
            raise ValueError(
                "modulation is not being optimised, so fixed_modulation is required"
            )

        self.fixed_modulation = self._check_fixed_modulation(fixed_modulation)
        self.fixed_gains = self._check_fixed_gains(fixed_gains)

        if self.witness_bound <= 0:
            raise ValueError(f"witness_bound must be positive, got {self.witness_bound}")

        self._plant_function = None
        self._built = False

    # -- input checking ----------------------------------------------------- #
    @staticmethod
    def _resolve_bases(horizon, n_harmonics) -> dict:
        """One Fourier basis per kind of unknown, on the horizon's own grid.

        They share the sample grid -- everything is evaluated together, and the
        residual is projected onto the *state's* band -- but not the band, so a
        three-harmonic drive can shape a twelve-harmonic response.
        """
        series = ("state", "modulation", "gain")
        if n_harmonics is None or isinstance(n_harmonics, (int, np.integer)):
            counts = {name: n_harmonics for name in series}
        else:
            unknown = set(n_harmonics) - set(series)
            if unknown:
                raise ValueError(
                    f"n_harmonics knows {series}, not {sorted(unknown)}"
                )
            state = n_harmonics.get("state")
            counts = {name: n_harmonics.get(name, state) for name in series}
        return {
            name: FourierBasis.for_horizon(horizon, count)
            for name, count in counts.items()
        }

    def _check_fixed_modulation(self, modulation):
        if modulation is None:
            return None
        array = np.asarray(modulation, dtype=float)
        expected = (self.model.n_modulation, self.horizon.n_steps)
        if array.shape != expected:
            raise ValueError(f"fixed_modulation must have shape {expected}, got {array.shape}")
        return array

    def _check_fixed_gains(self, gains):
        if gains is None:
            return None
        array = np.asarray(gains, dtype=float)
        expected = (self.model.n_control, self.model.nx, self.horizon.n_steps)
        if array.shape != expected:
            raise ValueError(f"fixed_gains must have shape {expected}, got {array.shape}")
        return array

    # -- state block helpers ------------------------------------------------ #
    def _state_bounds(self):
        nx = self.model.nx
        lower, upper = _covariance_bounds(nx, diagonal_min=0.0, diagonal_max=cas.inf)
        if not self.is_unconditional:
            return lower, upper
        excess_lower, excess_upper = _covariance_bounds(
            nx,
            diagonal_min=self.excess_bounds.diagonal_min,
            diagonal_max=self.excess_bounds.diagonal_max,
        )
        return np.concatenate([lower, excess_lower]), np.concatenate([upper, excess_upper])

    def _covariance(self, name: str, state_symbol):
        """A named covariance combination as a symbolic matrix.

        ``conditional``    ``Sigma``
        ``excess``         ``Xi``
        ``unconditional``  ``Sigma + Xi``
        """
        from ..linalg import casadi_unvech

        nx = self.model.nx
        block = vech_length(nx)
        conditional = casadi_unvech(state_symbol[0:block], nx)
        if name == "conditional":
            return conditional
        if not self.is_unconditional:
            raise ValueError(f"the {name!r} covariance needs the unconditional ODE")

        excess = casadi_unvech(state_symbol[block : 2 * block], nx)
        match name:
            case "excess":
                return excess
            case "unconditional":
                return conditional + excess
        raise ValueError(f"unknown covariance {name!r}")  # pragma: no cover

    @staticmethod
    def _resolve_cost(cost, witness_placement) -> EntanglementCost:
        """One cost from the two ways of asking for it.

        ``witness_placement`` predates the logarithmic cost and can only name the
        first two, so it maps onto ``cost`` rather than the other way round.
        Asking for both is fine as long as they agree; a disagreement is a bug in
        the caller and is reported instead of resolved by precedence.
        """
        if cost is None:
            if witness_placement is None:
                return EntanglementCost.SINGULAR
            placement = WitnessPlacement(witness_placement)
            return (
                EntanglementCost.SINGULAR
                if placement is WitnessPlacement.TERMINAL
                else EntanglementCost.INTEGRAL
            )
        try:
            resolved = EntanglementCost(cost)
        except ValueError:
            options = ", ".join(repr(member.value) for member in EntanglementCost)
            raise ValueError(f"cost must be one of {options}; got {cost!r}") from None
        if (
            witness_placement is not None
            and WitnessPlacement(witness_placement) is not resolved.placement
        ):
            raise ValueError(
                f"cost={resolved.value!r} needs witness_placement="
                f"{resolved.placement.value!r}, got {WitnessPlacement(witness_placement).value!r}"
            )
        return resolved

    @property
    def objective_covariance_name(self) -> str:
        """The covariance the witness acts on: ``Sigma`` or ``Sigma + Xi``."""
        return self.target.value

    @property
    def reported_covariance_name(self) -> str:
        """The state whose logarithmic negativity is quoted in the results."""
        return "unconditional" if self.is_unconditional else "conditional"

    @property
    def physical_covariance_names(self) -> tuple[str, ...]:
        """Covariances that must obey the uncertainty relation in their own right."""
        return ("conditional", "unconditional") if self.is_unconditional else ("conditional",)

    # -- regularisation ----------------------------------------------------- #
    def _gain_matrix(self, flat):
        """The ``n_control x nx`` gain from its column-major flattening."""
        return cas.reshape(flat, self.model.n_control, self.model.nx)

    def _plant_matrices(self, physical, modulation):
        """Symbolic ``A`` and ``B`` at one stage, as MX in the NLP's variables.

        The model holds them as SX functions of ``(physical, modulation)``;
        wrapping them in a ``Function`` lets them be evaluated on the MX
        expressions the transcription is built from.
        """
        if self._plant_function is None:
            model = self.model
            self._plant_function = cas.Function(
                "plant", [model.parameter_sym], [model.A_sym, model.B_sym], ["p"], ["A", "B"]
            )
        result = self._plant_function(p=cas.vertcat(physical, modulation))
        return result["A"], result["B"]

    def _control_rate_matrix(self, gain_symbols, k, dt, physical, modulation):
        """``M`` in ``E[u_dot^T S_c u_dot] = tr(M^T S_c M Xi)``.

        Differentiating ``u = -K r_hat`` gives
        ``u_dot = -[dK/dt + K(A - BK)] r_hat`` once the filter's zero-mean
        innovation is dropped, so the rate of the control *signal* is not the
        rate of the gain: a constant ``K`` still moves ``u`` whenever the state
        moves.  ``ControlRateMode.GAIN`` keeps only ``dK/dt``.
        """
        # k = 0 wraps to the last stage, closing the period
        gain = self._gain_matrix(gain_symbols[k])
        rate = (gain - self._gain_matrix(gain_symbols[k - 1])) / dt
        if self.weights.control_rate_mode is ControlRateMode.GAIN:
            return rate
        A, B = self._plant_matrices(physical, modulation)
        return rate + gain @ (A - B @ gain)

    def _regularisation(
        self, state_symbols, gain_symbols, modulation_symbols, dt, n_steps, physical=None
    ):
        """The penalty terms, in whichever scheme ``self.weights`` selects.

        Two schemes, chosen by the type of the ``weights`` object:

        :class:`~entopt.optimize.config.CostWeights`
            Scalar weights on ``tr(Xi)``, ``||K||_F^2`` and ``||dK/dt||_F^2``.
        :class:`~entopt.optimize.config.QuadraticCostWeights`
            The LQG forms ``tr(Q_c Xi)``, ``tr(K^T R_c K Xi)`` and
            ``tr(M^T S_c M Xi)`` with ``M = dK/dt + K(A - BK)``: the expected
            quadratic costs of the state, of the control ``u = -K r`` and of its
            rate, given ``Xi = E[r r^T]``.  Plus a scalar ``||K||_F^2`` Tikhonov
            term, which the LQG forms need because they leave the gain
            unpenalised along any null direction of ``Xi``.

        Every term is a *mean*, not a sum, in two senses.

        **Per unit time.**  Each penalty is divided by the period, so it is
        ``(1/T) int_0^T ... dt`` rather than the integral itself.  Without that,
        a free period buys a cheaper regulariser simply by being shorter -- the
        entanglement term is already an average (or a single instant), so the two
        halves of the objective would trade against each other through ``T``.
        Since ``dt = T / n_steps``, dividing by ``T`` is dividing by
        ``n_steps``; the weights therefore stay independent of the grid as well.

        **Per quadrature or channel.**  Each penalty is divided by the dimension
        it traces over: ``nx`` for the state terms, ``n_control`` for the control
        ones, the number of gain entries for the Tikhonov term, ``n_modulation``
        for the drive.  An isotropic weight then means the same thing at any
        system size, instead of growing with it while the entanglement term --
        one bipartition's ``nu_min`` -- does not.

        **Per cycle, for the rate terms.**  A derivative with respect to real
        time is not scale-free: halving the period doubles ``dK/dt``, so
        ``(1/T) int |dK/dt|^2 dt`` would still fall like ``1/T^2`` and a free
        period would drift to whichever bound made the gain schedule laziest.
        The rate is therefore measured against the *phase* ``t/T`` -- multiply
        by ``T`` -- so the penalty asks how much the gain moves over a cycle,
        which is what the regulariser is for.  Nothing in ``L`` then depends on
        the period at all.

        The cost of that choice is worth knowing: the penalty no longer
        represents an actuator's slew rate, so a protocol that needs its cycle
        in a millisecond is charged exactly what one needing a second is.  If
        that bandwidth is the constraint, bound the period instead.
        """
        weights = self.weights
        total = 0

        per_period = 1.0 / n_steps          # (1/T) * dt, with dt = T / n_steps
        period = dt * n_steps               # symbolic: follows a free period
        nx = self.model.nx
        n_control = max(1, self.model.n_control)
        n_gain = n_control * nx
        n_modulation = max(1, self.model.n_modulation)

        if isinstance(weights, QuadraticCostWeights):
            weights.validate_for(self.model)
            if not self.is_unconditional and (
                weights.state is not None
                or weights.control is not None
                or weights.control_rate is not None
            ):
                raise ValueError(
                    "the quadratic penalties are expectations over Xi and so need "
                    "the unconditional ODE"
                )

            for k in range(n_steps):
                excess = self._covariance("excess", state_symbols[k]) if self.is_unconditional else None

                if weights.state is not None:
                    total = total + cas.trace(
                        cas.DM(weights.state) @ excess
                    ) * (per_period / nx)

                if weights.control is not None and gain_symbols:
                    K = self._gain_matrix(gain_symbols[k])
                    total = total + cas.trace(
                        K.T @ cas.DM(weights.control) @ K @ excess
                    ) * (per_period / n_control)

                if weights.control_rate is not None and self.optimise_gain:
                    # per cycle rather than per second: d/d(t/T) = T d/dt
                    rate = period * self._control_rate_matrix(
                        gain_symbols, k, dt, physical, modulation_symbols[k]
                    )
                    total = total + cas.trace(
                        rate.T @ cas.DM(weights.control_rate) @ rate @ excess
                    ) * (per_period / n_control)

            if weights.gain_magnitude > 0 and self.optimise_gain:
                # Tikhonov, not LQG: tr(K^T R_c K Xi) leaves the gain
                # unpenalised along any null direction of Xi, and the optimiser
                # drifts along it without ever converging.  ||K||_F^2 has no null
                # space and picks the minimum-norm gain among the degenerate
                # optima.
                total = total + weights.gain_magnitude * (per_period / n_gain) * sum(
                    cas.sumsqr(K) for K in gain_symbols
                )
        else:
            if weights.excess_energy > 0:
                if not self.is_unconditional:
                    raise ValueError("the excess-energy penalty needs the unconditional ODE")
                total = total + weights.excess_energy * (per_period / nx) * sum(
                    cas.trace(self._covariance("excess", x)) for x in state_symbols
                )

            if weights.gain_magnitude > 0 and self.optimise_gain:
                total = total + weights.gain_magnitude * (per_period / n_gain) * sum(
                    cas.sumsqr(K) for K in gain_symbols
                )

            if weights.gain_rate > 0 and self.optimise_gain:
                # |dK/d(t/T)|^2 averaged: dK per stage is dK / (1/n_steps), so
                # per_period * n_steps**2 = n_steps -- free of both T and dt.
                total = total + weights.gain_rate * (n_steps / n_gain) * sum(
                    cas.sumsqr(gain_symbols[k] - gain_symbols[k - 1]) for k in range(n_steps)
                )

        if weights.modulation > 0 and self.optimise_modulation:
            total = total + weights.modulation * (per_period / n_modulation) * sum(
                cas.sumsqr(u) for u in modulation_symbols
            )
        return total

    # -- construction ------------------------------------------------------- #
    def _psd_stages(self, n_steps: int):
        """Which stages carry the ``Xi >= 0`` constraint.

        ``all``
            Every stage.  The only choice that needs no argument at all.
        ``objective``
            Just the stages the objective actually reads -- one for a terminal
            witness, all of them for a per-stage one.  The wager is that the
            *flow* keeps the rest inside the cone: it does so exactly, and an
            explicit step inherits that to within its truncation error.  Cheap,
            and it needs checking on the grid you actually use rather than
            assuming.
        ``first``
            Stage 0 alone.  Sound when the integrator preserves the cone, since
            the shooting defects then carry ``Xi_0 >= 0`` to every other stage at
            any feasible point.  With an explicit step it is a bet on the same
            truncation argument over a whole period rather than one stage.

        A cone-preserving integrator collapses to ``first`` whatever is asked
        for: constraining more stages would be redundant rows, not more safety.
        """
        if self.integrator in CONE_PRESERVING_METHODS:
            return [0]
        if self.psd_stages == "first":
            return [0]
        if self.psd_stages == "objective":
            # A terminal witness reads Sigma + Xi at stage 0 only; a per-stage
            # one reads every stage, so there is nothing to save.
            if self.witness_placement is WitnessPlacement.TERMINAL:
                return [0]
            return range(n_steps)
        return range(n_steps)

    def _factor_guess(self, state_vector: np.ndarray) -> np.ndarray:
        """A starting Cholesky factor for one stage's excess noise.

        The guess is usually a relaxed orbit whose ``Xi`` is positive definite,
        but not always: the relaxation can hand over ``Xi = 0`` exactly, and a
        discretised orbit can sit a round-off below the cone.  Neither has a
        Cholesky factor, so the block is lifted by the smallest shift that does.

        A guess that is *substantially* indefinite is refused instead.  Shifting
        it would work numerically and produce a starting point with no relation
        to the state that was asked for, which is worse than failing.
        """
        block = vech_length(self.model.nx)
        excess = unvech(np.asarray(state_vector, float)[block:])
        scale = max(float(np.max(np.abs(excess))), 1.0)
        smallest = float(np.linalg.eigvalsh(excess).min())

        if smallest < -1e-8 * scale:
            raise ValueError(
                f"the excess-noise guess has a minimum eigenvalue of {smallest:.3e} "
                f"against a scale of {scale:.3e}, so it is not a state and no "
                "shift small enough to be meaningful will factor it"
            )

        floor = max(self.psd_floor**2, 1e-14 * scale)
        shifted = excess + (max(0.0, -smallest) + floor) * np.eye(excess.shape[0])
        return vec_lower(np.linalg.cholesky(shifted))

    def build(self, guess: InitialGuess) -> "PeriodicEntanglementProblem":
        """Assemble the NLP for a given initial guess."""
        model, horizon = self.model, self.horizon
        n_steps, dt = horizon.n_steps, horizon.dt
        nx = model.nx

        guess.validate(n_state=self.n_state, n_steps=n_steps)

        if self.optimise_modulation and guess.modulation is None:
            raise ValueError("optimise_modulation=True requires InitialGuess.modulation")
        if self.optimise_gain and guess.gains is None:
            raise ValueError("optimise_gain=True requires InitialGuess.gains")

        if self.is_unconditional:
            margin = model.controllability_margin(physical=self.physical)
            if margin < CONTROLLABILITY_WARNING_THRESHOLD:
                warnings.warn(
                    f"the distance to uncontrollability is only {margin:.2e}; with "
                    "this little damping some mode is effectively unstabilisable, so "
                    "the excess-noise equation may have no bounded periodic solution "
                    "and the solve can fail for reasons that are physical rather "
                    "than numerical.  Either a mode has turned orthogonal to the "
                    "actuator or two modes have become degenerate; more actuators, "
                    "or a different operating point, is the fix -- not more "
                    "iterations",
                    RuntimeWarning,
                    stacklevel=3,
                )

        # The step advances shooting; the raw right-hand side is what the
        # harmonic residual is built from.  The integrator choice therefore only
        # bites in the time domain -- in frequency the ODE is imposed exactly on
        # the retained harmonics, and no stepping scheme is involved.
        step, rhs = make_step_integrator(model, self.ode_type, self.integrator)
        basis = self.basis
        harmonic = basis is not None
        if harmonic:
            analysis = cas.DM(basis.analysis())
            spectral = cas.DM(basis.derivative())
            # The grid the boxes are imposed on: finer than the samples, because
            # a bound at the samples is not a bound on the signal.
            fine_phases = (
                2.0 * np.pi
                * np.arange(n_steps * self.box_oversampling)
                / (n_steps * self.box_oversampling)
            )

        state_lower, state_upper = self._state_bounds()
        modulation_upper = self.modulation_bounds.upper(
            model.n_modulation, model.n_coupling_modulation
        )

        witness_guess = self._witness_guess(guess)

        # The physical constants and the nominal period enter as NLP
        # *parameters*, not baked-in constants: one solver then serves a whole
        # sweep or period scan, and building the solver is ~95% of the cost of a
        # single point.
        n_physical = self.physical.size
        parameters_symbol = cas.MX.sym("p", n_physical + 1)
        physical = parameters_symbol[0:n_physical]
        nominal_period = parameters_symbol[n_physical]

        # A free period enters only through the step size: the integrator
        # already takes dt as an argument, so no time-rescaling of the ODE is
        # needed.  The variable is the dimensionless scale, not T itself.
        period_symbol = None
        dt_expression = nominal_period / n_steps
        if self.optimise_period:
            period_symbol = cas.MX.sym("T_scale")
            dt_expression = dt_expression * period_symbol

        Jn = cas.DM(symplectic_form(model.n_modes))
        Jk = cas.DM(symplectic_form(1))
        Theta = cas.DM(self.theta)

        variables: list[cas.MX] = []
        lower_bounds: list[float] = []
        upper_bounds: list[float] = []
        initial_values: list[float] = []
        constraints: list[cas.MX] = []
        constraint_lower: list[float] = []
        constraint_upper: list[float] = []
        layout: list[tuple[str, int, int, int]] = []
        cursor = 0

        def add_block(name: str, stage: int, symbol, lower, upper, guess_values):
            nonlocal cursor
            size = int(symbol.shape[0] * symbol.shape[1])
            variables.append(cas.reshape(symbol, size, 1))
            lower_bounds.extend(np.broadcast_to(np.asarray(lower, float), (size,)).tolist())
            upper_bounds.extend(np.broadcast_to(np.asarray(upper, float), (size,)).tolist())
            values = np.asarray(guess_values, dtype=float).reshape(-1, order="F")
            if values.size != size:
                raise ValueError(f"guess for block {name!r} has {values.size} entries, need {size}")
            initial_values.extend(values.tolist())
            layout.append((name, stage, cursor, size))
            cursor += size

        def add_equality(residual, count: int):
            constraints.append(cas.reshape(residual, count, 1))
            constraint_lower.extend([0.0] * count)
            constraint_upper.extend([0.0] * count)

        def add_inequality(expression, lower: float, upper: float):
            constraints.append(cas.reshape(expression, 1, 1))
            constraint_lower.append(lower)
            constraint_upper.append(upper)

        def add_witness(stage: int, symbol):
            add_block(
                "V",
                stage,
                symbol,
                -self.witness_bound,
                self.witness_bound,
                witness_guess,
            )
            # V^T J V - J_1 is antisymmetric, so only its (0,1) entry is an
            # independent equation.  Imposing all four -- as the original did --
            # adds two trivial rows and one duplicate, leaving the constraint
            # Jacobian rank deficient.
            residual = symbol.T @ Jn @ symbol - Jk
            add_equality(residual[0, 1], 1)

        if period_symbol is not None:
            add_block(
                "T_scale",
                0,
                period_symbol,
                self.period_bounds.minimum,
                self.period_bounds.maximum,
                [self._initial_period_scale(guess)],
            )

        # ---- stage variables --------------------------------------------- #
        state_symbols: list = []
        gain_symbols: list = []
        modulation_symbols: list = []
        witness_symbols: list[cas.MX] = []
        coefficients: dict[str, cas.MX] = {}
        coefficient_starts: dict[str, list[int]] = {}
        bases: dict[str, FourierBasis] = {}
        modulation_rows: list[tuple[int, int]] = []
        modulation_coefficients: list[tuple[int, int]] = []

        def add_box_rows(name, lower, upper):
            """A box on a signal, in the frequency domain.

            A bound on a Fourier coefficient is not a bound on the signal it
            builds, so the boxes that shooting puts in ``lbx``/``ubx`` move into
            ``g`` -- the same numbers, imposed where they mean something, one row
            per sample.  Entries bounded on neither side cost nothing.

            A component *pinned* to a single value is the exception, and it has
            to be: ``N`` equalities on ``2M+1`` coefficients is consistent but
            rank deficient, and a solver answers that with "not enough degrees of
            freedom" rather than with the obvious solution.  The only
            band-limited signal that equals a constant at every sample is that
            constant, so such a component is fixed on its coefficients instead --
            mean pinned, harmonics zero.  Its sample rows are still created, with
            infinite bounds, so that changing the box later can switch them on
            without rebuilding the problem.
            """
            series = coefficients[name]
            width = int(series.shape[0])
            # Evaluated between the samples as well: this is the only place the
            # transcription can say anything about the signal's *amplitude*.
            fine = series @ cas.DM(bases[name].design(fine_phases)).T
            stages = [fine[:, k] for k in range(fine.shape[1])]
            lower = np.broadcast_to(np.asarray(lower, dtype=float), (width,)).copy()
            upper = np.broadcast_to(np.asarray(upper, dtype=float), (width,)).copy()
            bounded = np.isfinite(lower) | np.isfinite(upper)
            pinned = np.isfinite(lower) & np.isfinite(upper) & (lower >= upper)

            for index in np.flatnonzero(pinned):
                for order, start in enumerate(coefficient_starts[name]):
                    value = float(lower[index]) if order == 0 else 0.0
                    lower_bounds[start + int(index)] = value
                    upper_bounds[start + int(index)] = value

            rows = []
            for stage in stages:
                for index in np.flatnonzero(bounded):
                    rows.append((len(constraint_lower), int(index)))
                    add_inequality(
                        stage[int(index)],
                        -cas.inf if pinned[index] else float(lower[index]),
                        cas.inf if pinned[index] else float(upper[index]),
                    )
            return rows

        if harmonic:
            def add_series(name: str, key: str, rows: int, samples):
                """One block per Fourier coefficient, and the stages it builds.

                The returned per-stage expressions stand exactly where shooting
                puts its per-stage *variables*, so every constraint, bound and
                penalty below is written once and serves both transcriptions.
                The guess is projected rather than required to be band-limited:
                a relaxation from the time domain is the natural starting point,
                and what the basis cannot hold is dropped.
                """
                series_basis = self.bases[key]
                bases[name] = series_basis
                projected = series_basis.project(np.asarray(samples, dtype=float))
                columns = []
                starts = []
                for j in range(series_basis.size):
                    symbol = cas.MX.sym(f"{name}hat_{j}", rows)
                    starts.append(cursor)
                    add_block(f"{name}_hat", j, symbol, -cas.inf, cas.inf, projected[:, j])
                    columns.append(symbol)
                coefficient_starts[name] = starts
                matrix = cas.horzcat(*columns)
                coefficients[name] = matrix
                sampled = matrix @ cas.DM(series_basis.synthesis()).T
                return [sampled[:, k] for k in range(n_steps)]

            state_symbols = add_series("x", "state", self.n_state, guess.states)
            add_box_rows("x", state_lower, state_upper)

            if self.optimise_gain:
                gain_symbols = add_series(
                    "K", "gain", model.n_gain, flatten_gain_series(guess.gains)
                )
                add_box_rows(
                    "K", self.gain_bounds.minimum, self.gain_bounds.maximum
                )
            elif self.is_unconditional:
                gain_symbols = [
                    cas.DM(self.fixed_gains[:, :, k].reshape(-1, 1, order="F"))
                    for k in range(n_steps)
                ]

            if self.optimise_modulation:
                modulation_symbols = add_series(
                    "u", "modulation", model.n_modulation, guess.modulation
                )
                # Remembered, because a sweep changes this bound between solves
                # and must not rebuild: in frequency that means rewriting rows of
                # lbg/ubg rather than of lbx/ubx.
                modulation_coefficients = [
                    (start + component, component)
                    for start in coefficient_starts["u"]
                    for component in range(model.n_modulation)
                ]
                if self.modulation_bound is ModulationBound.SAMPLES:
                    modulation_rows = add_box_rows(
                        "u", -modulation_upper, modulation_upper
                    )
                else:
                    # One row per channel on its coefficients, rather than many
                    # on its samples.  A channel with no budget is pinned
                    # instead, exactly as the box path pins it: the row would
                    # otherwise force a sum of squares to be zero, which is true
                    # but tells the solver nothing it can use.
                    series = coefficients["u"]
                    projected_guess = self.bases["modulation"].project(
                        np.asarray(guess.modulation, dtype=float)
                    )
                    basis_guess = np.column_stack([
                        np.abs(projected_guess[:, 0]),
                        *[
                            np.hypot(projected_guess[:, 2 * order - 1],
                                     projected_guess[:, 2 * order])
                            for order in range(1, self.bases["modulation"].n_harmonics + 1)
                        ],
                    ])
                    for index, component in modulation_coefficients:
                        # Implied by either norm -- every coefficient is bounded
                        # by the norm of the vector it belongs to -- so this
                        # changes nothing at the solution.  It changes a great
                        # deal on the way there: a solver keeps its iterates
                        # inside *variable* bounds at every step, while a single
                        # nonlinear row it need only satisfy at convergence lets
                        # the drive wander to |nu| > 1, where the model's
                        # sqrt(1 + nu) is not a number at all.
                        limit = float(modulation_upper[component])
                        lower_bounds[index] = -limit
                        upper_bounds[index] = limit
                    for component in range(model.n_modulation):
                        harmonics = series[component, :]
                        if self.modulation_bound is ModulationBound.ENERGY:
                            # Parseval: this is the drive's power, and it is what
                            # a pure sinusoid of amplitude A saturates exactly.
                            measure = cas.sumsqr(harmonics)
                            limit = float(modulation_upper[component]) ** 2
                        else:
                            # Sum of the harmonics' magnitudes: by the triangle
                            # inequality that bounds max|p| everywhere, not just
                            # where it is sampled.
                            #
                            # Written as an epigraph rather than as a sum of
                            # square roots.  A root has unbounded curvature where
                            # its harmonic vanishes, and smoothing it enough to
                            # survive that costs conservatism and still made the
                            # solver wander to |nu| > 1, where the model's
                            # sqrt(1 + nu) is not a number.  With a magnitude
                            # variable per harmonic the same set is described by
                            # polynomials -- and the row that actually binds,
                            # sum(t) <= A, is *linear*, which is what a solver
                            # keeps satisfied step by step rather than only at
                            # the end.
                            orders = self.bases["modulation"].n_harmonics
                            magnitudes = cas.MX.sym(f"t_u_{component}", orders + 1)
                            add_block(
                                "t_u", component, magnitudes, 0.0,
                                float(modulation_upper[component]),
                                np.abs(basis_guess[component]),
                            )
                            add_inequality(
                                magnitudes[0] ** 2 - harmonics[0] ** 2, 0.0, cas.inf
                            )
                            for order in range(1, orders + 1):
                                add_inequality(
                                    magnitudes[order] ** 2
                                    - harmonics[2 * order - 1] ** 2
                                    - harmonics[2 * order] ** 2,
                                    0.0, cas.inf,
                                )
                            measure = cas.sum1(magnitudes)
                            limit = float(modulation_upper[component])
                        modulation_rows.append((len(constraint_lower), component))
                        add_inequality(measure, 0.0, limit)
            else:
                modulation_symbols = [
                    cas.DM(self.fixed_modulation[:, k]) for k in range(n_steps)
                ]

        for k in range(n_steps):
            if not harmonic:
                x_k = cas.MX.sym(f"x_{k}", self.n_state)
                add_block("x", k, x_k, state_lower, state_upper, guess.states[:, k])
                state_symbols.append(x_k)

                if self.optimise_gain:
                    K_k = cas.MX.sym(f"K_{k}", model.n_gain)
                    add_block(
                        "K",
                        k,
                        K_k,
                        self.gain_bounds.minimum,
                        self.gain_bounds.maximum,
                        guess.gains[:, :, k].reshape(-1, order="F"),
                    )
                    gain_symbols.append(K_k)
                elif self.is_unconditional:
                    gain_symbols.append(
                        cas.DM(self.fixed_gains[:, :, k].reshape(-1, 1, order="F"))
                    )

                if self.optimise_modulation:
                    u_k = cas.MX.sym(f"u_{k}", model.n_modulation)
                    add_block(
                        "u", k, u_k, -modulation_upper, modulation_upper,
                        guess.modulation[:, k],
                    )
                    modulation_symbols.append(u_k)
                else:
                    modulation_symbols.append(cas.DM(self.fixed_modulation[:, k]))

            if self.witness_placement is WitnessPlacement.PER_STAGE:
                V_k = cas.MX.sym(f"V_{k}", nx, 2)
                add_witness(k, V_k)
                witness_symbols.append(V_k)

        if self.witness_placement is WitnessPlacement.TERMINAL:
            V = cas.MX.sym("V", nx, 2)
            add_witness(n_steps, V)
            witness_symbols.append(V)

        # ---- the dynamics ------------------------------------------------- #
        def stage_parameters(k):
            parameters = cas.vertcat(physical, modulation_symbols[k])
            if self.is_unconditional:
                parameters = cas.vertcat(parameters, gain_symbols[k])
            return parameters

        if harmonic:
            # Harmonic balance: evaluate the right-hand side on the sample grid,
            # project it onto the retained harmonics, and match it there against
            # the exact derivative of the series.  Periodicity needs no equation
            # of its own -- a truncated Fourier series has it by construction --
            # so this replaces the closing defect as well as the stage defects.
            #
            # Written multiplied through by T rather than dividing the derivative
            # by it: a free period then enters bilinearly instead of sitting in a
            # denominator, which is both better conditioned and exactly
            # differentiable at every point the solver can reach.
            sampled = cas.horzcat(
                *[rhs(x=state_symbols[k], p=stage_parameters(k))["dx"]
                  for k in range(n_steps)]
            )
            residual = (
                2.0 * np.pi * (coefficients["x"] @ spectral.T)
                - (dt_expression * n_steps) * (sampled @ analysis.T)
            )
            add_equality(residual, self.n_state * basis.size)
        else:
            # Shooting defects, closed periodically.
            for k in range(n_steps):
                propagated = step(
                    x0=state_symbols[k], p=stage_parameters(k), dt=dt_expression
                )["xf"]
                successor = state_symbols[(k + 1) % n_steps]
                add_equality(propagated - successor, self.n_state)

        # ---- objective ---------------------------------------------------- #
        # Each witness term equals 2 nu_min of a genuine covariance and is
        # therefore strictly positive.  Only the *diagonal* of the packed state
        # is bounded below, so nothing else stops the solver from wandering into
        # an indefinite "covariance" where the trace is unboundedly negative --
        # which is exactly what a coarse shooting grid lets it do.  One
        # inequality per witness rules that out at negligible cost.
        covariance_name = self.objective_covariance_name
        witness_terms: list = []
        if self.witness_placement is WitnessPlacement.TERMINAL:
            V = witness_symbols[0]
            Sigma = self._covariance(covariance_name, state_symbols[0])
            witness_terms.append(cas.trace(V.T @ Theta @ Sigma @ Theta @ V))
            entanglement_cost = witness_terms[0]
        else:
            entanglement_cost = 0
            twice_vacuum = 2.0 * model.vacuum_level
            for k in range(n_steps):
                Sigma = self._covariance(covariance_name, state_symbols[k])
                V_k = witness_symbols[k]
                term = cas.trace(V_k.T @ Theta @ Sigma @ Theta @ V_k)
                witness_terms.append(term)
                if self.cost.logarithmic:
                    # At the inner optimum term = 2 nu_min, so this stage
                    # contributes ln(nu_min / vacuum) = -E_N(t_k), and the sum
                    # is minus the period-averaged log-negativity.  Applying ln
                    # per stage keeps the witness lift exact, because ln is
                    # increasing and each witness belongs to one stage only.
                    term = cas.log(term / twice_vacuum)
                entanglement_cost = entanglement_cost + term * (dt / horizon.period)

        if self.enforce_physical_cost:
            # Non-negative is enough for a linear cost; the logarithm needs a
            # margin above zero -- see LOG_COST_FLOOR.
            floor = (
                2.0 * model.vacuum_level * LOG_COST_FLOOR if self.cost.logarithmic else 0.0
            )
            for term in witness_terms:
                add_inequality(term, floor, cas.inf)

        if self.enforce_excess_psd and self.is_unconditional:
            # Xi is the covariance of the extra spread feedback injects, so
            # Xi >= 0 is definitional -- and it is exactly what forces
            # E_N(Sigma + Xi) <= E_N(Sigma), since symplectic eigenvalues are
            # monotone in the Loewner order.  Only its *diagonal* is bounded by
            # the box constraints, and a discretised periodic orbit is perfectly
            # happy to make the off-diagonals large enough to turn Xi indefinite:
            # the optimiser then "buys" unconditional entanglement with negative
            # noise, and both Sigma and Sigma + Xi still look like valid states.
            stages = self._psd_stages(n_steps)

            if self.psd_encoding is PsdEncoding.MINORS:
                for k in stages:
                    excess = self._covariance("excess", state_symbols[k])
                    for residual in _principal_minor_residuals(excess, nx):
                        add_inequality(residual, 0.0, cas.inf)
            else:
                # Carry the factor instead of testing the matrix: with
                # Xi = L L^T the cone membership is structural, and the rows are
                # n(n+1)/2 quadratics rather than 2**n - n - 1 determinants of
                # degree up to n.  The saving is asymptotic, not constant: 154
                # expression nodes against 5205 for three modes.
                factor_lower = np.full(vech_length(nx), -cas.inf)
                factor_lower[lower_diagonal_positions(nx)] = self.psd_floor
                for k in stages:
                    excess = self._covariance("excess", state_symbols[k])
                    L_k = cas.MX.sym(f"L_{k}", vech_length(nx))
                    add_block(
                        "L", k, L_k, factor_lower, cas.inf,
                        self._factor_guess(guess.states[:, k]),
                    )
                    factor = casadi_unvec_lower(L_k, nx)
                    residual = excess - factor @ factor.T
                    # Only the lower triangle is independent: the residual of a
                    # symmetric difference is symmetric, so imposing all n**2
                    # entries would duplicate rows and leave the constraint
                    # Jacobian rank deficient.
                    add_equality(
                        cas.vertcat(*[residual[i, j] for j in range(nx) for i in range(j, nx)]),
                        vech_length(nx),
                    )

        if self.enforce_uncertainty_relation:
            # Applied to both physical states, whichever one the objective
            # happens to act on: an unphysical conditional block would poison the
            # unconditional one it feeds.
            vacuum = model.vacuum_level
            for k in range(n_steps):
                for covariance_name in self.physical_covariance_names:
                    block = self._covariance(covariance_name, state_symbols[k])
                    for residual in _uncertainty_residuals(block, vacuum):
                        add_inequality(residual, 0.0, cas.inf)

        objective = entanglement_cost + self._regularisation(
            state_symbols, gain_symbols, modulation_symbols, dt_expression, n_steps,
            physical=physical,
        )
        if period_symbol is not None and self.period_bounds.penalty > 0:
            objective = objective + self.period_bounds.penalty * (period_symbol - 1.0) ** 2

        self._nlp = {
            "f": objective,
            "x": cas.vertcat(*variables),
            "g": cas.vertcat(*constraints),
            "p": parameters_symbol,
        }
        self._entanglement_cost_expr = entanglement_cost
        self._has_free_period = period_symbol is not None
        self._bounds = (np.array(lower_bounds), np.array(upper_bounds))
        self._constraint_bounds = (np.array(constraint_lower), np.array(constraint_upper))
        self._initial_values = np.array(initial_values)
        self._layout = layout
        self._modulation_rows = modulation_rows
        self._modulation_coefficients = modulation_coefficients
        self._solver = None
        self._solver_options = None
        self._built = True
        return self

    # -- inspection --------------------------------------------------------- #
    @property
    def n_variables(self) -> int:
        self._require_built()
        return self._initial_values.size

    @property
    def n_constraints(self) -> int:
        self._require_built()
        return self._constraint_bounds[0].size

    @property
    def is_built(self) -> bool:
        """True once :meth:`build` has transcribed the NLP."""
        return self._built

    def _require_built(self) -> None:
        if not self._built:
            raise RuntimeError("call build(initial_guess) before using the problem")

    def initial_objective(self) -> float:
        """Objective value at the initial guess -- a cheap sanity check."""
        self._require_built()
        evaluate = cas.Function("f0", [self._nlp["x"], self._nlp["p"]], [self._nlp["f"]])
        return float(evaluate(cas.DM(self._initial_values), cas.DM(self.parameter_values())))

    def initial_constraint_violation(self) -> float:
        """Largest constraint violation at the initial guess.

        Measured against the actual bounds, so the one-sided physicality rows do
        not masquerade as violations just because their value is non-zero.
        """
        self._require_built()
        evaluate = cas.Function("g0", [self._nlp["x"], self._nlp["p"]], [self._nlp["g"]])
        values = np.array(
            evaluate(cas.DM(self._initial_values), cas.DM(self.parameter_values()))
        ).ravel()
        lower, upper = self._constraint_bounds
        return float(np.max(np.maximum(np.maximum(lower - values, values - upper), 0.0)))

    # -- solving ------------------------------------------------------------ #
    # -- reuse ------------------------------------------------------------- #
    def set_initial_guess(self, guess: InitialGuess) -> None:
        """Replace the starting point without rebuilding the NLP."""
        self._require_built()
        n_steps = self.horizon.n_steps
        guess.validate(n_state=self.n_state, n_steps=n_steps)

        # In frequency the guess is projected first; ``stage`` then indexes a
        # harmonic rather than a time, which is why the block names differ.
        series = {}
        if self.basis is not None:
            series["x_hat"] = self.bases["state"].project(guess.states)
            if guess.modulation is not None:
                series["u_hat"] = self.bases["modulation"].project(guess.modulation)
            if guess.gains is not None:
                series["K_hat"] = self.bases["gain"].project(
                    flatten_gain_series(guess.gains)
                )

        values = self._initial_values.copy()
        for name, stage, start, size in self._layout:
            if name in series:
                block = series[name][:, stage]
            elif name == "x":
                block = guess.states[:, stage]
            elif name == "u" and guess.modulation is not None:
                block = guess.modulation[:, stage]
            elif name == "K" and guess.gains is not None:
                block = guess.gains[:, :, stage].reshape(-1, order="F")
            elif name == "T_scale":
                # Always reset: a guess without a period starts at the nominal
                # one, not wherever the previous guess left it.
                block = [self._initial_period_scale(guess)]
            elif name == "L":
                # The factor of Xi = L L^T is derived from the guess, exactly as
                # build() derives it.  Left alone it would still factor the
                # *previous* guess's Xi, and the solver would start with those
                # equality rows violated by O(|Xi|) -- enough to make a reused
                # problem fail where a freshly built one converges.
                block = self._factor_guess(guess.states[:, stage])
            elif name == "V":
                # Likewise reset, so a reused problem starts from the same
                # witness a fresh build would.
                block = self._witness_guess(guess).reshape(-1, order="F")
            else:
                continue
            values[start : start + size] = block
        self._initial_values = values

    def _witness_guess(self, guess: InitialGuess) -> np.ndarray:
        """The guess's witness, or the default one when it carries none."""
        nx = self.model.nx
        witness = (
            default_witness(nx, self.model.n_modes)
            if guess.witness is None
            else np.asarray(guess.witness, float)
        )
        if witness.shape != (nx, 2):
            raise ValueError(f"witness guess must have shape ({nx}, 2), got {witness.shape}")
        return witness

    def _initial_period_scale(self, guess: InitialGuess) -> float:
        """The guess's period scale, clipped into the period window."""
        if guess.period_scale is None:
            return 1.0
        return float(
            np.clip(guess.period_scale, self.period_bounds.minimum, self.period_bounds.maximum)
        )

    def set_modulation_bounds(self, bounds: ModulationBounds) -> None:
        """Change the modulation box without rebuilding the NLP.

        The box lives in ``lbx``/``ubx``, which are arguments to the solver call
        rather than part of its structure -- so a modulation-depth sweep needs
        exactly one ``nlpsol``.

        Safe to call before :meth:`build`, in which case it simply becomes the
        box the problem is built with.
        """
        self.modulation_bounds = bounds
        if not self._built:
            return
        upper = bounds.upper(self.model.n_modulation, self.model.n_coupling_modulation)

        if self._modulation_rows:
            # The harmonic transcription bounds the *signal*, not the
            # coefficients, so the box lives in lbg/ubg -- still an argument to
            # the solver call, so a sweep still needs exactly one nlpsol.  A
            # channel whose budget is zero is the exception, pinned on its
            # coefficients instead (see add_box_rows), and both directions of
            # that switch have to work: a sweep crosses zero.
            constraint_lower, constraint_upper = self._constraint_bounds
            constraint_lower, constraint_upper = (
                constraint_lower.copy(), constraint_upper.copy()
            )
            lower_bounds, upper_bounds = self._bounds
            lower_bounds, upper_bounds = lower_bounds.copy(), upper_bounds.copy()

            squared = self.modulation_bound is ModulationBound.ENERGY
            pointwise = self.modulation_bound is ModulationBound.SAMPLES
            for row, component in self._modulation_rows:
                pinned = upper[component] <= 0.0
                limit = upper[component] ** 2 if squared else upper[component]
                if pointwise:
                    constraint_lower[row] = -np.inf if pinned else -upper[component]
                    constraint_upper[row] = np.inf if pinned else upper[component]
                else:
                    # a one-sided row on a non-negative measure
                    constraint_lower[row] = 0.0
                    constraint_upper[row] = np.inf if pinned else limit
            for index, component in self._modulation_coefficients:
                pinned = upper[component] <= 0.0
                lower_bounds[index] = 0.0 if pinned else -np.inf
                upper_bounds[index] = 0.0 if pinned else np.inf

            self._constraint_bounds = (constraint_lower, constraint_upper)
            self._bounds = (lower_bounds, upper_bounds)
            return

        lower_bounds, upper_bounds = self._bounds
        lower_bounds, upper_bounds = lower_bounds.copy(), upper_bounds.copy()
        for name, _stage, start, size in self._layout:
            if name != "u":
                continue
            lower_bounds[start : start + size] = -upper
            upper_bounds[start : start + size] = upper
        self._bounds = (lower_bounds, upper_bounds)

    def parameter_values(
        self, physical: np.ndarray | None = None, period: float | None = None
    ) -> np.ndarray:
        """The NLP parameter vector: physical constants, then the nominal period.

        Both are parameters rather than baked-in constants, which is what lets a
        mass sweep and a period scan share a single compiled solver.
        """
        values = self.physical if physical is None else np.asarray(physical, dtype=float)
        if values.shape != self.physical.shape:
            raise ValueError(
                f"physical override must have shape {self.physical.shape}, got {values.shape}"
            )
        period = self.horizon.period if period is None else float(period)
        if period <= 0:
            raise ValueError(f"period must be positive, got {period}")
        return np.concatenate([values, [period]])

    def _get_solver(self, options: SolverOptions):
        """The cached ``nlpsol``, rebuilt only when the options really change."""
        key = options.cache_key()
        if self._solver is None or self._solver_options != key:
            self._solver = cas.nlpsol("solver", "ipopt", self._nlp, options.to_casadi())
            self._solver_options = key
        return self._solver

    def solve(
        self,
        options: SolverOptions | None = None,
        *,
        physical: np.ndarray | None = None,
        period: float | None = None,
        warm_start_from: "PeriodicSolution | None" = None,
    ) -> "PeriodicSolution":
        """Hand the NLP to IPOPT and decode the result.

        The CasADi solver object is built once and cached on the problem, so
        re-solving with different physical constants, different bounds or a
        different starting point costs only the solve.

        Parameters
        ----------
        physical
            Override the model's physical constants for this solve.  They are an
            NLP parameter, so no rebuild is needed -- this is what lets a mass
            sweep reuse one solver.
        period
            Override the nominal period, likewise a parameter -- this is what
            lets a period scan reuse one solver.  With ``optimise_period`` on it
            is the centre of the search window rather than the final period.
        warm_start_from
            A previous solution whose primal *and* dual variables seed this one.
            Requires ``SolverOptions(warm_start=True)`` to have any effect.
        """
        self._require_built()
        options = options or SolverOptions()
        physical_values = self.physical if physical is None else np.asarray(physical, float)
        nominal_period = self.horizon.period if period is None else float(period)
        parameters = self.parameter_values(physical_values, nominal_period)

        solver = self._get_solver(options)
        arguments = dict(
            x0=cas.DM(self._initial_values),
            p=cas.DM(parameters),
            lbx=self._bounds[0],
            ubx=self._bounds[1],
            lbg=self._constraint_bounds[0],
            ubg=self._constraint_bounds[1],
        )
        if warm_start_from is not None and warm_start_from.raw_solution is not None:
            arguments["x0"] = cas.DM(warm_start_from.raw_solution)
            if warm_start_from.dual_x is not None:
                arguments["lam_x0"] = cas.DM(warm_start_from.dual_x)
            if warm_start_from.dual_g is not None:
                arguments["lam_g0"] = cas.DM(warm_start_from.dual_g)

        raw = solver(**arguments)
        w_opt = np.array(raw["x"].full()).ravel()
        stats = solver.stats()

        blocks = self.stage_blocks(self.decode(w_opt))
        entanglement = cas.Function(
            "f_ent", [self._nlp["x"], self._nlp["p"]], [self._entanglement_cost_expr]
        )

        return PeriodicSolution(
            problem=self,
            states=blocks["x"],
            modulation=blocks.get("u", self.fixed_modulation),
            gains=(
                unflatten_gain_series(blocks["K"], self.model.n_control, self.model.nx)
                if "K" in blocks
                else self.fixed_gains
            ),
            witness=blocks["V"],
            period_scale=float(blocks["T_scale"][0, 0]) if "T_scale" in blocks else 1.0,
            objective=float(raw["f"]),
            entanglement_objective=float(entanglement(cas.DM(w_opt), cas.DM(parameters))),
            physical=np.asarray(physical_values, dtype=float),
            nominal_period=nominal_period,
            dual_x=np.array(raw["lam_x"].full()).ravel(),
            dual_g=np.array(raw["lam_g"].full()).ravel(),
            success=bool(stats.get("success", False)),
            return_status=str(stats.get("return_status", "unknown")),
            iterations=int(stats.get("iter_count", -1)),
            raw_solution=w_opt,
        )

    def stage_blocks(self, blocks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Add the time-domain series a harmonic solution implies.

        The frequency-domain transcription's variables are coefficients, but
        everything downstream -- the solution object, the verification, every
        plot -- speaks in stages.  Synthesising here is what makes the
        transcription an implementation detail rather than a fork in the API:
        the two produce the same ``PeriodicSolution``.

        A no-op for shooting, whose blocks are already stage series.
        """
        if self.basis is None:
            return blocks
        for name, key in (("x", "state"), ("u", "modulation"), ("K", "gain")):
            coefficients = blocks.get(f"{name}_hat")
            if coefficients is not None:
                blocks[name] = self.bases[key].synthesise(coefficients)
        return blocks

    def decode(self, w: np.ndarray) -> dict[str, np.ndarray]:
        """Split a flat solution vector into named ``(size, n_stages)`` blocks.

        The layout is recorded during :meth:`build`, so this stays correct when
        blocks are added or removed -- no stride arithmetic to keep in sync.
        """
        self._require_built()
        w = np.asarray(w, dtype=float).ravel()
        if w.size != self.n_variables:
            raise ValueError(f"expected {self.n_variables} variables, got {w.size}")

        collected: dict[str, list[np.ndarray]] = {}
        for name, _stage, start, size in self._layout:
            collected.setdefault(name, []).append(w[start : start + size])

        blocks = {name: np.stack(columns, axis=1) for name, columns in collected.items()}
        # The witness is stored flat but is really an nx-by-2 matrix; a terminal
        # witness collapses the trailing stage axis.
        if "V" in blocks:
            if blocks["V"].shape[1] == 1:
                blocks["V"] = blocks["V"][:, 0].reshape(self.model.nx, 2, order="F")
            else:
                blocks["V"] = blocks["V"].reshape(self.model.nx, 2, -1, order="F")
        return blocks


# --------------------------------------------------------------------------- #
# solution
# --------------------------------------------------------------------------- #
@dataclass
class PeriodicSolution:
    """Decoded result of a :class:`PeriodicEntanglementProblem`."""

    problem: PeriodicEntanglementProblem
    states: np.ndarray
    modulation: np.ndarray | None
    gains: np.ndarray | None
    witness: np.ndarray
    #: Optimised period as a multiple of the nominal one; ``1.0`` when fixed.
    period_scale: float
    objective: float
    entanglement_objective: float
    success: bool
    return_status: str
    iterations: int
    raw_solution: np.ndarray = field(repr=False, default=None)
    #: Physical constants this solve actually used (may override the model's).
    physical: np.ndarray = field(repr=False, default=None)
    #: Nominal period this solve used, before any free-period scaling.
    nominal_period: float = None
    dual_x: np.ndarray = field(repr=False, default=None)
    dual_g: np.ndarray = field(repr=False, default=None)

    # -- derived trajectories ---------------------------------------------- #
    @property
    def model(self) -> GaussianModel:
        return self.problem.model

    @property
    def period(self) -> float:
        """The optimised limit-cycle period."""
        nominal = (
            self.problem.horizon.period
            if self.nominal_period is None
            else self.nominal_period
        )
        return nominal * self.period_scale

    @property
    def dt(self) -> float:
        """Optimised shooting-interval length."""
        return self.period / self.problem.horizon.n_steps

    @property
    def time(self) -> np.ndarray:
        """Stage times over one period, using the *optimised* period."""
        return np.arange(self.problem.horizon.n_steps) * self.dt

    @property
    def conditional_covariance(self) -> np.ndarray:
        """Packed conditional covariance ``(vech_length(nx), n_steps)``."""
        return self.states[: vech_length(self.model.nx), :]

    @property
    def excess_covariance(self) -> np.ndarray:
        """Packed excess-noise covariance; zeros for a conditional problem."""
        block = vech_length(self.model.nx)
        if not self.problem.is_unconditional:
            return np.zeros_like(self.conditional_covariance)
        return self.states[block : 2 * block, :]

    @property
    def unconditional_covariance(self) -> np.ndarray:
        """Packed ``Sigma + Xi``."""
        return self.conditional_covariance + self.excess_covariance

    @property
    def target_covariance(self) -> np.ndarray:
        """The state entanglement is reported from.

        ``Sigma`` for a conditional problem, ``Sigma + Xi`` otherwise.
        """
        return self.covariance(self.problem.reported_covariance_name)

    def covariance(self, name: str) -> np.ndarray:
        """A named packed covariance over the period.

        One of ``conditional`` (``Sigma``), ``excess`` (``Xi``) or
        ``unconditional`` (``Sigma + Xi``).
        """
        match name:
            case "conditional":
                return self.conditional_covariance
            case "excess":
                return self.excess_covariance
            case "unconditional":
                return self.unconditional_covariance
        raise ValueError(f"unknown covariance {name!r}")

    def symplectic_eigenvalues(self, name: str | None = None) -> np.ndarray:
        """Partially transposed symplectic eigenvalues over the period."""
        return symplectic_eigenvalues(
            self.covariance(name or self.problem.reported_covariance_name),
            self.problem.theta,
        )

    def log_negativity(self, name: str | None = None, *, clip: bool = False) -> np.ndarray:
        """Logarithmic negativity over the period, in the model's vacuum units.

        ``name`` selects which state to report; it defaults to the physical state
        the problem is about.  Pass ``"conditional"`` alongside the default to
        compare the filtered and unfiltered states of one run.
        """
        return np.atleast_1d(
            logarithmic_negativity(
                self.covariance(name or self.problem.reported_covariance_name),
                self.problem.theta,
                vacuum=self.model.vacuum_level,
                clip=clip,
            )
        )

    @property
    def min_log_negativity(self) -> float:
        """Worst-case entanglement over the period."""
        return float(np.min(self.log_negativity()))

    @property
    def max_log_negativity(self) -> float:
        """Best entanglement reached within the period."""
        return float(np.max(self.log_negativity()))

    @property
    def mean_log_negativity(self) -> float:
        """Entanglement averaged over the period's stages."""
        return float(np.mean(self.log_negativity()))

    @property
    def optimised_log_negativity(self) -> float:
        """The entanglement figure this solution's cost was optimising.

        The peak for the singular cost, the period average for both integral
        costs.  A sweep or scan that ranks or stores solutions should use this
        rather than picking one statistic: ranking an integral-cost run by its
        peak rewards exactly the spiky orbit the integral cost was chosen to
        avoid.
        """
        if self.problem.cost is EntanglementCost.SINGULAR:
            return self.max_log_negativity
        return self.mean_log_negativity


    @property
    def excess_energy(self) -> np.ndarray:
        """``tr(Xi)`` over the period -- the control-energy proxy."""
        return np.array(
            [np.trace(unvech(self.excess_covariance[:, k])) for k in range(self.states.shape[1])]
        )

    # -- diagnostics -------------------------------------------------------- #
    def is_valid_state(self) -> bool:
        """True if every stage really is a symmetric covariance matrix.

        Only the diagonal of the packed state is bounded in the NLP, so a coarse
        shooting grid can in principle land on an indefinite matrix.  When that
        happens the symplectic spectrum stops being real and every entanglement
        number computed from it is meaningless.
        """
        try:
            for name in self.problem.physical_covariance_names:
                symplectic_eigenvalues(self.covariance(name), self.problem.theta)
                symplectic_eigenvalues(self.covariance(name))
        except ValueError:
            return False
        return True

    def expected_entanglement_objective(self) -> float:
        """What the objective *should* be, from a direct eigenvalue computation.

        ``2 nu_min`` of the state the witness acts on -- at stage zero for a
        terminal witness, averaged over the period for a per-stage one, and for
        the logarithmic cost the period average of ``ln(nu_min / vacuum)``,
        which is ``-mean E_N``.
        """
        nu = symplectic_eigenvalues(
            self.covariance(self.problem.objective_covariance_name), self.problem.theta
        )
        if self.problem.witness_placement is WitnessPlacement.TERMINAL:
            return 2.0 * nu[0, 0]
        if self.problem.cost.logarithmic:
            return float(np.mean(np.log(nu[0, :] / self.model.vacuum_level)))
        return float(np.mean(2.0 * nu[0, :]))

    def witness_consistency(self) -> float:
        """Relative gap between the NLP objective and a direct eigenvalue solve.

        The witness term must equal ``2 nu_min`` of the state it acts on.  A
        non-zero gap means the witness could not reach its optimum -- almost
        always because its box bounds are binding.  Every stage's term can only
        exceed its eigenvalue, so a zero gap in the average certifies every
        stage, not just the sum.

        For the logarithmic cost the gap is returned as it stands: it is already
        a difference of logarithms, ``ln(term) - ln(2 nu_min)``, which *is* a
        relative gap -- and dividing it by the reference would blow up wherever
        the mean log-negativity happens to pass through zero.
        """
        reference = self.expected_entanglement_objective()
        gap = abs(self.entanglement_objective - reference)
        if self.problem.cost.logarithmic:
            return gap
        return gap / max(abs(reference), 1e-30)

    def period_bound_active(self, *, rtol: float = 1e-4) -> bool:
        """True if the optimised period sits on its box bound.

        A binding bound means the objective still wanted to move the period, so
        the answer is the best inside the window rather than a stationary point.
        Widening the window is usually the wrong response -- see
        :func:`scan_period`.
        """
        if not self.problem.optimise_period:
            return False
        bounds = self.problem.period_bounds
        return bool(
            self.period_scale <= bounds.minimum * (1 + rtol)
            or self.period_scale >= bounds.maximum * (1 - rtol)
        )

    def witness_bound_active(self, *, rtol: float = 1e-6) -> bool:
        """True if any witness entry sits on its box bound."""
        bound = self.problem.witness_bound
        return bool(np.any(np.abs(self.witness) >= bound * (1 - rtol)))

    def floquet_spectral_radius(self) -> float:
        """Largest Floquet multiplier of the closed loop over one period.

        ``< 1`` means the optimised orbit attracts, so switching the protocol on
        from a real starting state converges to it.  ``>= 1`` means the orbit
        exists but repels: it satisfies every constraint and is unreachable.
        Returns ``0.0`` for a conditional problem, which has no feedback loop.
        """
        if not self.problem.is_unconditional or self.gains is None:
            return 0.0
        from ..control import floquet_spectral_radius

        return floquet_spectral_radius(
            self.model,
            self.gains,
            self.modulation,
            self.dt,
            physical=self.physical,
        )

    def harmonic_residual(self) -> float:
        """Relative size of the ODE residual outside the retained harmonics.

        The honest convergence measure of the frequency-domain transcription,
        and the one number to look at before believing its answer.  It solves
        its own equations exactly -- the residual's projection onto the
        harmonics it carries is zero to machine precision, whatever the
        truncation -- so that projection says nothing about accuracy.  What is
        left is everything the basis could not represent, measured here against
        the norm of the right-hand side itself.

        Small means the orbit satisfies the differential equation, not merely
        its projection.  Large means the solver converged to a smoothed orbit
        the system would not follow, and the answer is wrong however clean the
        solve looked: raise ``n_harmonics``.

        It is *not* a bound on the objective's error, and it cannot be: it
        measures the equation, not the cost.  In practice they fall together.

        Raises for a shooting solution, whose error is the integrator's and is
        measured by :func:`~entopt.verification.verify_limit_cycle` instead.
        """
        basis = self.problem.basis
        if basis is None:
            raise ValueError(
                "harmonic_residual belongs to the frequency-domain transcription; "
                "this solution came from shooting, where the equivalent question "
                "is verify_limit_cycle(..., substeps>1)"
            )
        from ..integrate import make_derivative_function

        rhs = make_derivative_function(self.model, self.problem.ode_type)
        states = np.asarray(self.states, dtype=float)
        modulation = np.asarray(self.modulation, dtype=float)

        # d/dt of the series, exactly: the coefficients differentiate, and the
        # period is the only thing that scales them.
        coefficients = basis.project(states)
        derivative = (2.0 * np.pi / self.period) * basis.synthesise(
            coefficients @ basis.derivative().T
        )

        columns = []
        for k in range(states.shape[1]):
            parameters = np.concatenate([self.physical, modulation[:, k]])
            if self.problem.is_unconditional:
                parameters = np.concatenate(
                    [parameters, self.gains[:, :, k].reshape(-1, order="F")]
                )
            columns.append(
                np.asarray(rhs(x=states[:, k], p=parameters)["dx"]).reshape(-1)
            )
        right_hand_side = np.column_stack(columns)

        residual = derivative - right_hand_side
        discarded = residual - basis.synthesise(basis.project(residual))
        scale = max(float(np.linalg.norm(right_hand_side)), 1e-30)
        return float(np.linalg.norm(discarded) / scale)

    def excess_noise_eigenvalues(self) -> np.ndarray:
        """Eigenvalues of ``Xi`` at every stage, shape ``(n_steps, nx)``."""
        return np.linalg.eigvalsh(unvech(self.excess_covariance).transpose(2, 0, 1))

    def entanglement_monotonicity_violation(self) -> float:
        """Largest amount by which ``E_N(Sigma_unc)`` exceeds ``E_N(Sigma_con)``.

        Discarding the measurement record cannot create entanglement:
        ``Sigma_unc = Sigma_con + Xi`` with ``Xi >= 0``, and symplectic
        eigenvalues are monotone in the Loewner order, so
        ``nu(Sigma_unc) >= nu(Sigma_con)`` and hence
        ``E_N(Sigma_unc) <= E_N(Sigma_con)`` at every instant.

        A positive value here means the solution is unphysical, whatever else
        looks fine.  Returns ``0.0`` for a conditional problem.
        """
        if not self.problem.is_unconditional:
            return 0.0
        gap = self.log_negativity("unconditional") - self.log_negativity("conditional")
        return float(np.max(gap))

    def check(self, *, tolerance: float = 1e-4) -> list[str]:
        """Collect anything suspicious about this solution.

        Returns an empty list when the solve looks trustworthy.  Call it before
        believing a number -- the original scripts had no equivalent and happily
        wrote failed solves to disk.
        """
        problems: list[str] = []
        if not self.success:
            problems.append(f"solver did not converge: {self.return_status}")
        if self.witness_bound_active():
            problems.append(
                f"witness hit its box bound of +-{self.problem.witness_bound}; "
                "raise witness_bound"
            )
        if self.period_bound_active():
            bounds = self.problem.period_bounds
            problems.append(
                f"the period ran into its bound (scale {self.period_scale:.6g}, "
                f"allowed [{bounds.minimum}, {bounds.maximum}]); this is the best "
                "period inside the window, not a stationary one -- scan the period "
                "instead of widening the box"
            )

        if not self.is_valid_state():
            problems.append(
                "the optimised trajectory is not a valid covariance (indefinite "
                "matrix); refine the shooting grid, improve the initial guess, or "
                "rebuild with enforce_uncertainty_relation=True"
            )
            return problems

        if self.problem.basis is not None:
            # The one failure mode that belongs to the frequency domain: the
            # retained harmonics satisfy the equation exactly however few they
            # are, so nothing above notices an orbit that is simply too smooth
            # to be a solution.
            discarded = self.harmonic_residual()
            if discarded > HARMONIC_RESIDUAL_TOLERANCE:
                problems.append(
                    f"{discarded:.1%} of the ODE residual falls outside the "
                    f"{self.problem.basis.n_harmonics} retained harmonics; this orbit "
                    "solves the projected equation but not the differential one -- "
                    "raise n_harmonics until it stops moving"
                )

        gap = self.witness_consistency()
        if gap > tolerance:
            problems.append(
                f"objective disagrees with the direct symplectic eigenvalue by {gap:.2e} "
                "(relative); the witness did not reach the optimum"
            )
        for name in self.problem.physical_covariance_names:
            nu = symplectic_eigenvalues(self.covariance(name))
            if np.any(nu[0, :] < self.model.vacuum_level * (1 - 1e-6)):
                problems.append(
                    f"{name} state violates the uncertainty relation "
                    f"(min nu = {nu[0].min():.6g} < vacuum {self.model.vacuum_level:.6g})"
                )

        if self.problem.is_unconditional:
            # Sigma and Sigma + Xi can both be perfectly good states while their
            # difference is not, so neither of the checks above sees this one.
            smallest = float(self.excess_noise_eigenvalues().min())
            if smallest < -abs(tolerance):
                problems.append(
                    f"the excess noise Xi is not positive semidefinite "
                    f"(min eigenvalue {smallest:.6g}); the feedback is being credited "
                    "with removing noise it cannot remove"
                )
            gap = self.entanglement_monotonicity_violation()
            if gap > tolerance:
                problems.append(
                    f"E_N(unconditional) exceeds E_N(conditional) by up to {gap:.6g}; "
                    "discarding the measurement record cannot create entanglement"
                )
            radius = self.floquet_spectral_radius()
            if radius >= 1.0:
                problems.append(
                    f"the closed loop is unstable (Floquet spectral radius {radius:.4g} "
                    ">= 1); the orbit satisfies every constraint but repels, so the "
                    "protocol cannot be reached from any real starting state"
                )
        return problems

    def summary(self) -> str:
        """One-paragraph human-readable report."""
        lines = [
            f"status            : {self.return_status} ({self.iterations} iterations)",
            f"target            : {self.problem.target.value}",
            f"cost              : {self.problem.cost.value}",
            f"objective         : {self.objective:.6g}",
            f"entanglement term : {self.entanglement_objective:.6g}",
        ]
        if self.problem.optimise_period:
            lines.append(
                f"period            : {self.period:.6g} "
                f"(scale {self.period_scale:.6g} of nominal)"
            )
        if self.is_valid_state():
            for name in self.problem.physical_covariance_names:
                values = self.log_negativity(name)
                lines.append(
                    f"E_N ({name:<13}): min {values.min():.6g}, max {values.max():.6g}"
                )
        else:
            lines.append("log-negativity    : undefined (state is not a covariance)")
        if self.problem.is_unconditional:
            lines.append(f"max tr(Xi)        : {self.excess_energy.max():.6g}")
            lines.append(
                f"Floquet radius    : {self.floquet_spectral_radius():.6g}"
                "  (< 1 == the orbit is reachable)"
            )
        issues = self.check()
        lines.append("checks            : " + ("ok" if not issues else "; ".join(issues)))
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# drivers
# --------------------------------------------------------------------------- #
def attempt_solve(
    problem: PeriodicEntanglementProblem,
    guess: InitialGuess | None = None,
    options: SolverOptions | None = None,
    *,
    physical: np.ndarray | None = None,
    period: float | None = None,
    warm_start_from: PeriodicSolution | None = None,
) -> tuple[PeriodicSolution | None, list[str]]:
    """Solve one problem without ever raising.

    Meant for sweeps, where a single bad point must not abort the run.  Returns
    ``(solution, issues)``; ``solution`` is ``None`` when the build or the solve
    itself blew up, and ``issues`` is non-empty whenever the result should not be
    believed -- so ``if issues: record NaN`` is the whole error-handling story a
    caller needs.

    The problem is transcribed on the first call and only *updated* afterwards,
    so passing the same problem object through a sweep reuses its compiled
    solver -- which is where nearly all of a sweep's time would otherwise go.
    """
    try:
        if guess is not None:
            if problem.is_built:
                problem.set_initial_guess(guess)
            else:
                problem.build(guess)
        solution = problem.solve(
            options or SolverOptions.quiet(),
            physical=physical,
            period=period,
            warm_start_from=warm_start_from,
        )
    except (ValueError, RuntimeError) as error:
        return None, [f"{type(error).__name__}: {error}"]
    return solution, solution.check()


@dataclass
class PeriodScan:
    """Entanglement as a function of the limit-cycle period.

    ``log_negativity`` holds each solution's
    :attr:`PeriodicSolution.optimised_log_negativity` -- the peak for a singular
    cost, the period average for an integral one -- so the best period is the
    best by the measure that was optimised.

    The landscape, not just its maximum -- because how *sharp* the optimum is
    decides whether a free-period solve is meaningful and how tightly the period
    would have to be held in an experiment.
    """

    periods: np.ndarray
    log_negativity: np.ndarray
    objective: np.ndarray
    solutions: list
    issues: list[list[str]]

    @property
    def best_index(self) -> int:
        if not np.any(np.isfinite(self.log_negativity)):
            raise ValueError("no period in the scan produced a usable solution")
        return int(np.nanargmax(self.log_negativity))

    @property
    def best_period(self) -> float:
        return float(self.periods[self.best_index])

    @property
    def best(self):
        """The best :class:`PeriodSolution` in the scan."""
        return self.solutions[self.best_index]

    @property
    def n_failures(self) -> int:
        return int(np.count_nonzero(~np.isfinite(self.log_negativity)))

    def resonance_width(self, drop: float = 0.5) -> float:
        """Width of the peak, as the period range holding at least ``drop`` of
        the best entanglement.

        A narrow width is the warning sign: it means the objective is a sharp
        function of the period, a free-period solve will be ill-conditioned, and
        the experiment would have to hold the period to that precision.
        """
        values = np.asarray(self.log_negativity, dtype=float)
        best_index = self.best_index
        best = values[best_index]
        if not np.isfinite(best) or best <= 0:
            return float("nan")

        # Walk outwards from the peak, so a second lobe elsewhere in the scan is
        # not counted as part of this one -- the landscape is multi-modal.
        threshold = drop * best
        low = best_index
        while low > 0 and np.isfinite(values[low - 1]) and values[low - 1] >= threshold:
            low -= 1
        high = best_index
        last = values.size - 1
        while high < last and np.isfinite(values[high + 1]) and values[high + 1] >= threshold:
            high += 1
        return float(self.periods[high] - self.periods[low])

    def local_optima(self, *, minimum: float = 0.0) -> np.ndarray:
        """Indices of local maxima above ``minimum`` -- the resonance lobes.

        More than one means a free-period solve will land in whichever lobe it
        started in.
        """
        values = np.asarray(self.log_negativity, dtype=float)
        peaks = []
        for index in range(values.size):
            value = values[index]
            if not np.isfinite(value) or value <= minimum:
                continue
            left = values[index - 1] if index > 0 else -np.inf
            right = values[index + 1] if index + 1 < values.size else -np.inf
            if value >= np.nan_to_num(left, nan=-np.inf) and value >= np.nan_to_num(
                right, nan=-np.inf
            ):
                peaks.append(index)
        return np.array(peaks, dtype=int)

    def summary(self) -> str:
        lines = [
            f"periods scanned : {self.periods.size}"
            + (f"  ({self.n_failures} failed)" if self.n_failures else ""),
            f"range           : {self.periods.min():.6g} .. {self.periods.max():.6g}",
        ]
        if np.any(np.isfinite(self.log_negativity)):
            lines.append(
                f"best period     : {self.best_period:.6g}  "
                f"(E_N = {self.log_negativity[self.best_index]:+.6g})"
            )
            width = self.resonance_width()
            if np.isfinite(width):
                lines.append(
                    f"peak half-width : {width:.4g} "
                    f"({100 * width / self.best_period:.1f}% of the period)"
                )
        return "\n".join(lines)


def scan_period(
    build_problem: Callable[[PeriodicHorizon], tuple[PeriodicEntanglementProblem, InitialGuess]],
    periods: Sequence[float],
    n_steps: int,
    *,
    options: SolverOptions | None = None,
    verbose: bool = True,
) -> PeriodScan:
    """Solve the problem at a range of fixed periods and report the landscape.

    This is the recommended way to choose the limit-cycle period.  The
    entanglement is resonant in the period, so the objective has sharp, closely
    spaced local optima; a gradient solver handed a free period finds whichever
    lobe it started in.  Scanning shows all of them, costs one independent solve
    per point, and gives an initial period for a subsequent free-period refinement
    that is then genuinely local.

    Parameters
    ----------
    build_problem
        Called with a :class:`~entopt.optimize.config.PeriodicHorizon` for each
        period; returns the problem and its initial guess.
    periods
        Periods to try.
    n_steps
        Shooting intervals per period, held fixed across the scan so the points
        are comparable.

    Returns
    -------
    :class:`PeriodScan`
    """
    periods = np.asarray(periods, dtype=float)
    values = np.full(periods.size, np.nan)
    objectives = np.full(periods.size, np.nan)
    solutions: list = []
    issues: list[list[str]] = []

    # The period is an NLP parameter, so every point in the scan can share one
    # compiled solver; only the initial guess and that parameter change.
    shared: PeriodicEntanglementProblem | None = None

    for index, period in enumerate(periods):
        horizon = PeriodicHorizon(period=float(period), n_steps=n_steps)
        problem, guess = build_problem(horizon)
        if shared is None:
            shared = problem
        solution, problem_issues = attempt_solve(
            shared, guess, options, period=float(period)
        )
        solutions.append(solution)
        issues.append(problem_issues)
        if not problem_issues:
            # Rank by what the cost optimises: the peak for a singular cost,
            # the period average for an integral one.
            values[index] = solution.optimised_log_negativity
            objectives[index] = solution.objective
        if verbose:
            flag = "" if not problem_issues else f"   FAILED: {problem_issues[0]}"
            print(f"T = {period:.6g}  ->  E_N = {values[index]:+.6f}{flag}")

    return PeriodScan(
        periods=periods,
        log_negativity=values,
        objective=objectives,
        solutions=solutions,
        issues=issues,
    )


def solve_with_retries(
    build_problem: Callable[[dict], tuple[PeriodicEntanglementProblem, InitialGuess]],
    attempts: Sequence[dict],
    *,
    options_from: Callable[[dict], SolverOptions] | None = None,
    verbose: bool = True,
) -> PeriodicSolution | None:
    """Run several optimiser configurations and keep the most entangled result.

    Replaces the original ``get_uncd_opt_job_dict_list`` loop, which built a list
    of job dictionaries by mutating and re-appending the *same* dict -- so every
    entry ended up identical to the last one.

    Parameters
    ----------
    build_problem
        Called once per attempt with that attempt's dictionary; returns the
        problem and its initial guess.
    attempts
        One dictionary per configuration to try.
    options_from
        Maps an attempt dictionary to :class:`SolverOptions`.

    Returns
    -------
    The best solution that passed :meth:`PeriodicSolution.check`, or the best
    converged one if none passed, or ``None`` if every attempt failed.
    """
    best: PeriodicSolution | None = None
    best_clean: PeriodicSolution | None = None

    for index, attempt in enumerate(attempts):
        problem, guess = build_problem(attempt)
        problem.build(guess)
        options = options_from(attempt) if options_from else SolverOptions()
        try:
            solution = problem.solve(options)
        except RuntimeError as error:  # pragma: no cover - solver-dependent
            if verbose:
                print(f"[attempt {index}] solver raised: {error}")
            continue

        issues = solution.check()
        if verbose:
            print(
                f"[attempt {index}] E_N = {solution.min_log_negativity:.6g}, "
                f"status = {solution.return_status}"
                + ("" if not issues else f", issues: {'; '.join(issues)}")
            )

        if best is None or solution.min_log_negativity > best.min_log_negativity:
            best = solution
        if not issues and (
            best_clean is None or solution.min_log_negativity > best_clean.min_log_negativity
        ):
            best_clean = solution

    return best_clean or best
