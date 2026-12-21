"""Does the optimised protocol actually reach the orbit it was designed for?

The optimiser returns a periodic orbit: a trajectory that closes on itself under
the shooting map.  That says nothing about whether the orbit is *attracting*.  An
experiment does not get to start on the limit cycle -- it starts wherever the
system already is, typically the steady state reached with no modulation and no
feedback modulation applied, and then the protocol is switched on.

:func:`verify_limit_cycle` does exactly that: it starts from the algebraic steady
state, applies the optimised modulation and gain schedule period after period,
and measures how fast the trajectory approaches the optimised orbit.  A protocol
whose orbit is unstable is useless however good its objective value looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gaussian import logarithmic_negativity, symplectic_eigenvalues
from .integrate import integrate
from .linalg import unvech, vech
from .riccati import OdeType
from .steady_state import conditional_steady_state, excess_noise_steady_state

__all__ = [
    "LimitCycleReport",
    "verify_limit_cycle",
    "NormalisationReport",
    "check_normalisation",
    "DimensionlessParameters",
    "dimensionless_parameters",
]


@dataclass
class LimitCycleReport:
    """Result of driving the optimised protocol from the steady state."""

    time: np.ndarray
    states: np.ndarray
    #: Relative distance of each simulated period to the optimised orbit.
    period_distance: np.ndarray
    #: Where the simulation started.
    initial_state: np.ndarray
    #: The orbit it was compared against.
    optimised_states: np.ndarray
    tolerance: float
    substeps: int
    vacuum: float
    theta: np.ndarray = field(repr=False, default=None)
    is_unconditional: bool = False
    floquet_radius: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def n_periods(self) -> int:
        return int(self.period_distance.size)

    @property
    def final_distance(self) -> float:
        """Relative distance of the last simulated period to the optimised orbit."""
        return float(self.period_distance[-1])

    @property
    def diverged(self) -> bool:
        """True if the run left the orbit rather than approaching it.

        Growth to 1e170 is still "finite", so a plain isfinite test is not
        enough -- moving *away* from the target is the real symptom.
        """
        if not np.all(np.isfinite(self.states)):
            return True
        # Starting already on the orbit leaves only round-off to "grow", so a
        # run that stays inside the tolerance never counts as having run away.
        if self.final_distance <= self.tolerance:
            return False
        return bool(self.final_distance > self.period_distance[0])

    @property
    def converged(self) -> bool:
        """True if the trajectory settled onto the optimised orbit."""
        return bool(
            not self.diverged
            and np.isfinite(self.final_distance)
            and self.final_distance <= self.tolerance
        )

    @property
    def contraction_ratio(self) -> float:
        """Factor by which the distance shrinks per period, late in the run.

        Below 1 means the orbit is attracting.  Estimated from the last third of
        the simulation, where the transient has stopped dominating.
        """
        tail = self.period_distance[max(1, 2 * self.n_periods // 3) :]
        tail = tail[np.isfinite(tail) & (tail > 0)]
        if tail.size < 2:
            return float("nan")
        return float(np.exp(np.diff(np.log(tail)).mean()))

    def final_period(self) -> np.ndarray:
        """The last simulated period, aligned with the optimised orbit's stages."""
        n_steps = self.optimised_states.shape[1]
        return self.states[:, -n_steps:]

    def covariance(self, name: str = "target") -> np.ndarray:
        """A named packed covariance of the *simulated* trajectory."""
        block = self.states.shape[0] // 2 if self.is_unconditional else self.states.shape[0]
        conditional = self.states[:block, :]
        if name == "target":
            name = "unconditional" if self.is_unconditional else "conditional"
        if name == "conditional":
            return conditional
        if not self.is_unconditional:
            raise ValueError(f"a conditional run has no {name!r} covariance")
        excess = self.states[block:, :]
        if name == "excess":
            return excess
        if name == "unconditional":
            return conditional + excess
        raise ValueError(f"unknown covariance {name!r}")

    def log_negativity(self, name: str = "target", *, strict: bool = False) -> np.ndarray:
        """Entanglement of the *simulated* trajectory over the whole run.

        Stages where the integrator has briefly left the covariance cone -- which
        an explicit Runge-Kutta step can do during a violent transient, even
        though the exact flow cannot -- come back as ``NaN`` rather than raising:
        the entanglement is genuinely undefined there.  Pass ``strict=True`` to
        get the exception instead.
        """
        covariance = self.covariance(name)
        if strict:
            return np.atleast_1d(
                logarithmic_negativity(covariance, self.theta, vacuum=self.vacuum)
            )

        values = np.full(covariance.shape[1], np.nan)
        for k in range(covariance.shape[1]):
            try:
                values[k] = logarithmic_negativity(
                    covariance[:, k], self.theta, vacuum=self.vacuum
                )
            except ValueError:
                continue
        return values

    def undefined_stages(self, name: str = "target") -> int:
        """How many simulated stages are not valid covariance matrices."""
        return int(np.count_nonzero(~np.isfinite(self.log_negativity(name))))

    @property
    def discretisation_error(self) -> float:
        """Relative gap between the optimiser's orbit and the continuous one.

        Only meaningful with ``substeps > 1``: the residual distance then is not
        a transient, it is how far the shooting map's fixed point sits from the
        true limit cycle.  With ``substeps == 1`` the two are the same object by
        construction and this is a transient measure instead.
        """
        return self.final_distance if self.substeps > 1 else float("nan")

    def check(self) -> list[str]:
        """Anything that makes the optimised protocol unusable in practice.

        Informational :attr:`notes` -- such as having had to start from
        ``Xi = 0`` -- are not failures and are reported by :meth:`summary`
        instead.
        """
        problems: list[str] = []
        if self.diverged:
            if self.is_unconditional and self.floquet_radius >= 1.0:
                problems.append(
                    f"the closed loop is unstable (Floquet spectral radius "
                    f"{self.floquet_radius:.4g} >= 1): the optimised orbit repels and "
                    "cannot be reached from any real starting state"
                )
            else:
                problems.append(
                    "the trajectory ran away from the optimised orbit even though the "
                    f"continuous closed loop is stable (Floquet radius "
                    f"{self.floquet_radius:.4g}); the integrator is outside its "
                    f"stability region at dt = period/{self.optimised_states.shape[1] * self.substeps}. "
                    "Raise substeps to integrate accurately -- and note that the "
                    "optimiser transcribed the problem with substeps = 1, so its "
                    "orbit is a fixed point of a map that does not contract"
                )
            return problems
        if not self.converged:
            if self.substeps > 1:
                problems.append(
                    f"the trajectory settled {self.final_distance:.3g} away from the "
                    f"optimised orbit (tolerance {self.tolerance:g}).  Integrated with "
                    f"{self.substeps} substeps this is not a transient: it is the "
                    "transcription error, i.e. how far the shooting map's fixed point "
                    "is from the true limit cycle.  Increase n_steps"
                )
            else:
                problems.append(
                    f"the trajectory did not settle onto the optimised orbit "
                    f"(relative distance {self.final_distance:.3g} after "
                    f"{self.n_periods} periods, tolerance {self.tolerance:g}); the "
                    "limit cycle is not attracting, or more periods are needed"
                )
        ratio = self.contraction_ratio
        if np.isfinite(ratio) and ratio >= 1.0:
            problems.append(
                f"the distance to the orbit is not shrinking (ratio {ratio:.4g} per period)"
            )
        return problems

    def summary(self) -> str:
        lines = [
            f"periods simulated : {self.n_periods}",
            f"start -> orbit    : {self.period_distance[0]:.3g} -> {self.final_distance:.3g}"
            " (relative)",
            f"contraction/period: {self.contraction_ratio:.4g}",
            f"integration       : {self.substeps} step(s) per shooting interval",
        ]
        if self.is_unconditional:
            lines.append(f"Floquet radius    : {self.floquet_radius:.6g}")
        if not self.diverged:
            final = self.log_negativity()
            if np.any(np.isfinite(final)):
                lines.append(
                    f"E_N on the orbit  : min {np.nanmin(final):+.6g}, "
                    f"max {np.nanmax(final):+.6g}"
                )
            undefined = self.undefined_stages()
            if undefined:
                lines.append(
                    f"note              : {undefined} transient stage(s) left the "
                    "covariance cone (integration error); raise substeps to remove them"
                )
        issues = self.check()
        lines.append("verdict           : " + ("reaches the orbit" if not issues else "; ".join(issues)))
        return "\n".join(lines)


def verify_limit_cycle(
    solution,
    *,
    n_periods: int = 20,
    method: str = "rk4",
    tolerance: float = 1e-3,
    substeps: int = 1,
    start_from_steady_state: bool = True,
    interpolate_protocol: bool = False,
) -> LimitCycleReport:
    """Drive the optimised protocol from the steady state and watch it converge.

    Parameters
    ----------
    solution
        A :class:`~entopt.optimize.periodic.PeriodicSolution`.
    n_periods
        How many periods to simulate.
    method
        Integration scheme; use the same one the problem was transcribed with, so
        that the optimised orbit really is a fixed point of the map being iterated.
    tolerance
        Relative distance below which the trajectory counts as having arrived.
    substeps
        Integration steps per shooting interval.  ``1`` (default) iterates
        exactly the map the optimiser transcribed, and so answers "is the
        optimiser's own fixed point attracting?".  Larger values integrate the
        *continuous* dynamics accurately, and answer "does the real system reach
        the designed orbit?".  When the two disagree, the transcription grid is
        too coarse -- the map's fixed point is not the continuous limit cycle.
    start_from_steady_state
        ``True`` starts from the algebraic steady state with no modulation --
        where an experiment actually is before the protocol is switched on.
        ``False`` starts from the optimised orbit itself, which only checks that
        the orbit is invariant, not that it is reachable.
    interpolate_protocol
        How the drive and the gain are read between stages.  ``False`` (default)
        *holds* each stage's value, which is the protocol a shooting
        transcription actually designed -- a staircase -- so its orbit is a fixed
        point of exactly this map.  ``True`` reads them from the band-limited
        interpolant of the same samples instead, a continuous protocol.

        This matters when checking a frequency-domain solution.  There the
        protocol *is* a trigonometric polynomial, and holding it turns it into a
        staircase that differs from what was optimised by ``O(1/N)``: the orbit
        then looks wrong by a percent or so, at every harmonic count, for a
        reason that has nothing to do with the truncation.  Measured on the
        two-mode pair: ``6.5e-2`` at 48 stages and ``3.2e-2`` at 96 -- halving
        with the grid, as a hold does -- against ``4e-4`` once the protocol is
        interpolated.  Only meaningful with ``substeps > 1``: with one step per
        stage there is nothing between the samples to read.

    Returns
    -------
    :class:`LimitCycleReport`
    """
    problem = solution.problem
    model, horizon = problem.model, problem.horizon
    if solution.physical is None:
        raise ValueError('the solution carries no physical constants')
    notes: list[str] = []

    if method != problem.integrator:
        notes.append(
            f"verifying with {method!r} but the problem was transcribed with "
            f"{problem.integrator!r}; a small residual distance is expected"
        )

    # -- where the experiment starts ---------------------------------------- #
    if start_from_steady_state:
        Sigma = conditional_steady_state(
            model, physical=solution.physical, as_vector=False
        )
        if problem.is_unconditional:
            gain = solution.gains[:, :, 0]
            try:
                Xi = excess_noise_steady_state(
                    model, Sigma, gain, physical=solution.physical, as_vector=False
                )
                if np.min(np.linalg.eigvalsh(Xi)) < -1e-9:
                    raise ValueError("indefinite")
            except Exception:
                Xi = np.zeros_like(Sigma)
                notes.append(
                    "the Lyapunov steady state for K(0) is not positive semi-definite "
                    "(the frozen gain is not stabilising); started from Xi = 0 instead"
                )
            initial_state = np.concatenate([vech(Sigma), vech(Xi)])
        else:
            initial_state = vech(Sigma)
    else:
        initial_state = solution.states[:, 0].copy()

    # -- run the protocol ---------------------------------------------------- #
    if substeps < 1:
        raise ValueError(f"substeps must be at least 1, got {substeps}")

    n_steps = horizon.n_steps
    grid = np.arange(n_periods * n_steps * substeps) * (solution.dt / substeps)

    if interpolate_protocol and substeps > 1:
        from .control import flatten_gain_series, unflatten_gain_series
        from .optimize.harmonic import FourierBasis

        # The finest band-limited interpolant the stage grid supports; for a
        # solution that came from the harmonic transcription this reproduces its
        # own protocol exactly, because that protocol already lives in this basis.
        basis = FourierBasis(n_harmonics=(n_steps - 1) // 2, n_samples=n_steps)
        fine = 2.0 * np.pi * np.arange(n_steps * substeps) / (n_steps * substeps)
        design = basis.design(fine)

        one_period = basis.project(np.asarray(solution.modulation, float)) @ design.T
        modulation = np.tile(one_period, n_periods)
        gains = None
        if problem.is_unconditional:
            flat = basis.project(flatten_gain_series(solution.gains)) @ design.T
            gains = np.tile(
                unflatten_gain_series(flat, model.n_control, model.nx), (1, 1, n_periods)
            )
    else:
        if interpolate_protocol:
            notes.append(
                "interpolate_protocol needs substeps > 1 to have anything to read "
                "between the stages; the protocol was held"
            )
        modulation = np.repeat(np.tile(solution.modulation, n_periods), substeps, axis=1)
        gains = (
            np.repeat(np.tile(solution.gains, (1, 1, n_periods)), substeps, axis=2)
            if problem.is_unconditional
            else None
        )

    with np.errstate(over="ignore", invalid="ignore"):
        states, _ = integrate(
            model,
            grid,
            initial_state,
            modulation=modulation,
            ode_type=OdeType.UNCONDITIONAL if problem.is_unconditional else OdeType.CONDITIONAL,
            method=method,
            gain_schedule=gains,
            physical=solution.physical,
        )

    # -- distance to the optimised orbit, period by period ------------------- #
    # Sample the simulation at the shooting stages, where the optimised orbit is
    # defined.
    sampled = states[:, ::substeps]
    reference = solution.states
    scale = max(np.linalg.norm(reference), 1e-30)
    distances = np.array(
        [
            np.linalg.norm(sampled[:, p * n_steps : (p + 1) * n_steps] - reference) / scale
            for p in range(n_periods)
        ]
    )

    return LimitCycleReport(
        time=grid,
        states=states,
        period_distance=distances,
        initial_state=initial_state,
        optimised_states=reference,
        tolerance=tolerance,
        substeps=substeps,
        vacuum=model.vacuum_level,
        theta=problem.theta,
        is_unconditional=problem.is_unconditional,
        floquet_radius=solution.floquet_spectral_radius(),
        notes=notes,
    )


# --------------------------------------------------------------------------- #
# is the normalised model a valid quantum model?
# --------------------------------------------------------------------------- #
@dataclass
class NormalisationReport:
    """Whether the model preserves symplectic geometry in the ideal limit."""

    #: Quantum efficiency of the *original* detector, per oscillator.
    efficiency: np.ndarray
    #: Largest ``|nu - vacuum| / vacuum`` over the trajectory, per oscillator.
    #: Relative, so the same tolerance means the same thing whether the vacuum is
    #: ``1/2`` or ``hbar/2``.
    mode_error: np.ndarray
    #: The same for the symplectic eigenvalues of the joint state.
    joint_error: float
    #: The vacuum level the model claims, in its own coordinates.
    vacuum_level: float
    #: How far the covariance travelled, relative to the vacuum -- see
    #: :attr:`is_meaningful`.
    excursion: float
    #: Period the check was run over, in the model's own time units.
    period: float
    tolerance: float
    n_steps: int
    method: str
    #: Was the spring coupling switched off?  If not, the oscillators may
    #: legitimately be entangled and only the *joint* state has to stay pure.
    decoupled: bool = True

    @property
    def is_meaningful(self) -> bool:
        """Did the state move at all?

        A covariance sitting at a fixed point would pass the purity test without
        exercising anything.  The check is only evidence if the modulation
        actually drove the state somewhere.
        """
        return self.excursion > 0.01

    @property
    def ok(self) -> bool:
        if not self.is_meaningful or self.joint_error > self.tolerance:
            return False
        # With the coupling left in, the oscillators entangle and their reduced
        # states are *supposed* to be mixed; only the joint state is constrained.
        return self.decoupled is False or float(np.max(self.mode_error)) <= self.tolerance

    def describe(self) -> str:
        coupling = "no coupling" if self.decoupled else "coupling retained"
        lines = [
            f"Normalisation check -- ideal limit (unit efficiency, no damping, "
            f"no thermal noise, {coupling})",
            f"  detector efficiency (as configured)     : "
            f"{np.array2string(np.atleast_1d(self.efficiency), precision=4)}",
            f"  vacuum symplectic eigenvalue           : {self.vacuum_level:.6g}",
            f"  max relative |nu_k - vacuum|, per mode  : "
            f"{np.array2string(self.mode_error, precision=3)}",
            f"  max relative |nu - vacuum|, joint state : {self.joint_error:.3e}",
            f"  relative covariance excursion           : {self.excursion:.3g}",
            f"  tolerance ({self.method}, {self.n_steps} steps, T = "
            f"{self.period:.4g}){'':<3}: {self.tolerance:.1e}",
        ]
        if not self.is_meaningful:
            lines.append(
                "  INCONCLUSIVE: the state barely moved, so purity was never "
                "actually tested -- raise the modulation amplitude"
            )
        elif self.ok:
            lines.append(
                "  PASS: "
                + (
                    "every oscillator stays exactly at the vacuum"
                    if self.decoupled
                    else "the joint state stays exactly at the vacuum (the modes "
                    "are entangled, so their reduced states are mixed, as they "
                    "should be)"
                )
                + ", so the scaling and the symplectic structure are consistent"
            )
        else:
            lines.append(
                "  FAIL: purity is not preserved in a limit where it must be.  "
                "The normalisation, the noise scaling or the measurement "
                "back-action balance is wrong -- not a solver problem"
            )
        return "\n".join(lines)


def check_normalisation(
    model,
    *,
    decouple: bool = True,
    modulation: np.ndarray | None = None,
    period: float | None = None,
    n_steps: int = 400,
    method: str = "rk4",
    tolerance: float = 1e-6,
    nu_amplitude: float = 0.3,
    xi_amplitude: float = 0.1,
) -> NormalisationReport:
    """Check that the model is a valid *quantum* model, not merely a valid ODE.

    Take the system to its ideal limit -- quantum-limited detectors, no damping,
    no thermal noise, no coupling -- and drive it with an arbitrary modulation.
    Hamiltonian evolution is symplectic and an efficient measurement extracts
    exactly the information its back-action injects, so a state that starts at
    the vacuum must *stay* at the vacuum: every symplectic eigenvalue pinned to
    ``vacuum_level`` at every instant, however hard the springs are driven.

    Note that this is not the statement that the covariance is constant.  The
    measurement squeezes the state and the drive rotates it, so ``Sigma`` moves a
    great deal; what cannot move is its symplectic spectrum.  The check reports
    the excursion so a trivially static run cannot masquerade as a pass.

    The eigenvalues are taken **without** the partial transpose: this is purity,
    not entanglement.  Each oscillator is checked separately, on its own
    ``(x_k, p_k)`` block, which is why the coupling has to go -- an entangling
    interaction legitimately makes the reduced states mixed.

    A failure means the scaling is wrong.  Every quantity in the optimisation --
    the vacuum level the objective is measured against, the noise strengths, the
    uncertainty-relation constraint -- rests on the normalisation being exact, so
    this is worth a second at the top of a run.
    """
    parameters = getattr(model, "parameters", None)
    if parameters is None or not hasattr(parameters, "ideal_limit"):
        raise TypeError(
            f"{type(model).__name__} has no parameter set with an ideal_limit(); "
            "the check needs one to switch off the non-unitary channels"
        )

    try:
        ideal_parameters = parameters.ideal_limit(decouple=decouple)
    except TypeError:
        ideal_parameters = parameters.ideal_limit()   # nothing to decouple
    ideal = model.with_parameters(ideal_parameters)
    if period is None:
        # one period of the slowest mode, in whatever time units the model uses:
        # 2*pi for a normalised model, ~1e-14 s for an unnormalised one
        period = float(2 * np.pi / np.min(ideal.mode_frequencies()))
    period = float(period)
    grid = np.linspace(0.0, period, n_steps + 1)[:-1]

    if modulation is None:
        # imported here rather than at module scope: initial_guess pulls in
        # the steady-state solvers, and importing it eagerly reorders the
        # package's module initialisation
        from .initial_guess import sinusoidal_modulation

        # Built to the model's own shape: a star modulates n traps and no
        # coupling, so slicing a three-row default would be the wrong drive.
        modulation = sinusoidal_modulation(
            grid,
            nu_amplitude=nu_amplitude,
            xi_amplitude=xi_amplitude,
            nu_frequency=2.0,
            n_modulation=ideal.n_modulation,
            n_coupling=ideal.n_coupling_modulation,
        )

    vacuum = ideal.vacuum_level
    start = vacuum * np.eye(ideal.nx)
    states, _ = integrate(
        ideal,
        grid,
        vech(start),
        modulation=modulation,
        ode_type=OdeType.CONDITIONAL,
        method=method,
    )

    if not np.all(np.isfinite(states)):
        matrix = ideal.matrices()["A"]
        spread = float(
            np.linalg.norm(matrix) / max(np.abs(np.linalg.eigvals(matrix)).max(), 1e-300)
        )
        if not getattr(ideal, "normalise", True):
            hint = (
                "the model is unnormalised, so A is badly scaled -- its norm "
                f"exceeds its largest eigenvalue by a factor {spread:.1e}, and an "
                "explicit Runge-Kutta step is unstable at any grid an oscillation "
                "period allows.  Rebuild with normalise=True: making that scaling "
                "well behaved is precisely what the normalisation does, and what "
                "this check exists to validate"
            )
        else:
            hint = "try a finer grid (n_steps) or another integrator (method)"
        raise ValueError(
            f"the ideal-limit trajectory diverged, so purity could not be "
            f"measured; {hint}"
        )

    mode_error = np.zeros(ideal.n_modes)
    joint_error = 0.0
    excursion = 0.0
    for column in range(states.shape[1]):
        covariance = unvech(states[:, column])
        excursion = max(excursion, float(np.max(np.abs(covariance - start))) / vacuum)
        joint_error = max(
            joint_error,
            float(np.max(np.abs(symplectic_eigenvalues(covariance) - vacuum))) / vacuum,
        )
        for mode in range(ideal.n_modes):
            index = [mode, mode + ideal.n_modes]
            block = covariance[np.ix_(index, index)]
            # a 2x2 block's symplectic eigenvalue is just sqrt(det)
            eigenvalue = np.sqrt(max(float(np.linalg.det(block)), 0.0))
            mode_error[mode] = max(mode_error[mode], abs(eigenvalue - vacuum) / vacuum)

    return NormalisationReport(
        efficiency=np.atleast_1d(np.asarray(parameters.measurement_efficiency, float)),
        mode_error=mode_error,
        joint_error=joint_error,
        vacuum_level=vacuum,
        excursion=excursion,
        decoupled=decouple,
        period=period,
        tolerance=tolerance,
        n_steps=n_steps,
        method=method,
    )


@dataclass
class DimensionlessParameters:
    """The dimensionless numbers a normalised model is actually made of.

    After normalisation the matrices *are* the parameters: every rate a paper
    quotes "in units of the trap frequency" is an entry of ``A``, ``G G^T`` or
    ``C^T R^-1 C``.  Reading them off is the reliable way to compare two
    parameter frames, because it needs no dictionary -- two parameter sets
    describe the same physics exactly when these agree.

    Only *combinations* appear here.  ``C`` and ``R`` separately carry the
    arbitrary measurement-unit scale that the normalisation divides out (see
    ``CoupledOscillatorPair._normalise``), and it cancels in ``C^T R^-1 C``;
    likewise ``G`` is defined only up to a right orthogonal factor, and
    ``G G^T`` is not.
    """

    #: ``-A[p, q]``: the stiffness matrix in units of the reference frequency
    #: squared.  For one oscillator against a reference frequency equal to its
    #: own, the diagonal is ``1 + g/c`` and the off-diagonal ``-g/c``.
    stiffness: np.ndarray
    #: ``-diag(A[p, p])``: the damping rate of each oscillator.
    damping: np.ndarray
    #: ``diag(G G^T)`` on the momentum rows: the momentum diffusion rate, i.e.
    #: back-action plus thermal drive.
    noise: np.ndarray
    #: ``diag(C^T R^-1 C)`` on the position rows: the rate at which the
    #: measurement extracts information.
    information: np.ndarray
    #: The frequency the model normalised time by, in the original units.
    reference_frequency: float

    @property
    def coupling(self) -> np.ndarray:
        """Off-diagonal stiffness, as a positive number: ``g/c`` for a pair."""
        off = -(self.stiffness - np.diag(np.diag(self.stiffness)))
        return off[np.triu_indices_from(off, k=1)]

    def describe(self) -> str:
        """One line per invariant, for printing beside a paper's numbers."""
        rows = [
            ("stiffness (diagonal)", np.diag(self.stiffness)),
            ("coupling (off-diagonal)", self.coupling),
            ("damping", self.damping),
            ("noise", self.noise),
            ("information", self.information),
        ]
        width = max(len(name) for name, _ in rows)
        return "\n".join(
            f"{name:<{width}} : {np.array2string(np.atleast_1d(value), precision=6)}"
            for name, value in rows
        )


def dimensionless_parameters(model, modulation=None, **kwargs):
    """Read a normalised model's dimensionless parameters off its matrices.

    ``modulation`` freezes the drive at one sample, as elsewhere; the default is
    the undriven system, which is the state a published parameter table
    describes.

    Raises for an un-normalised model: its matrices carry SI units, so the
    entries are not the dimensionless numbers this returns.
    """
    if not getattr(model, "normalise", True):
        raise ValueError(
            "dimensionless_parameters needs a normalised model; build it with "
            "normalise=True, or the entries carry physical units"
        )
    matrices = model.matrices(modulation, **kwargs)
    A, G, C, R = matrices["A"], matrices["G"], matrices["C"], matrices["R"]
    n = model.n_modes
    return DimensionlessParameters(
        stiffness=-A[n:, :n],
        damping=-np.diag(A[n:, n:]).copy(),
        noise=np.diag(G @ G.T)[n:].copy(),
        information=np.diag(C.T @ np.linalg.inv(R) @ C)[:n].copy(),
        reference_frequency=float(getattr(model.parameters, "Ome_0", 1.0)),
    )
