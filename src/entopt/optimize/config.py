"""Configuration objects for the periodic entanglement optimiser.

Every knob that used to be a bare literal buried in a script lives here, with a
name, a default, a docstring and validation.  Nothing in
:mod:`entopt.optimize.periodic` contains a magic number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import casadi as cas
import numpy as np

__all__ = [
    "ModulationBound",
    "Transcription",
    "PsdEncoding",
    "PeriodicHorizon",
    "ModulationBounds",
    "GainBounds",
    "PeriodBounds",
    "ExcessNoiseBounds",
    "CostWeights",
    "QuadraticCostWeights",
    "SolverOptions",
    "InitialGuess",
    "WitnessPlacement",
    "EntanglementCost",
    "ControlRateMode",
    "EntanglementTarget",
]


class EntanglementTarget(str, Enum):
    """Which covariance the objective measures the entanglement of.

    Writing ``Sigma`` for the conditional (filtered) covariance and ``Xi`` for the
    excess noise the feedback loop injects, the unconditional covariance *is*
    ``Sigma_unc = Sigma + Xi`` -- a definition, not a sum of two separate states.

    ``CONDITIONAL``
        ``tr(V^T Theta Sigma Theta V) = 2 nu_min(Sigma)`` -- entangle the filtered
        state, which is all an experiment with a live measurement record sees.
    ``UNCONDITIONAL``
        ``tr(V^T Theta (Sigma + Xi) Theta V) = 2 nu_min(Sigma_unc)`` -- entangle
        the state left once the record is discarded.  Needs the unconditional
        ODE, since without ``Xi`` it is the same as ``CONDITIONAL``.

    Both blocks are decision variables in either case; the target only chooses
    which combination the witness acts on.
    """

    CONDITIONAL = "conditional"
    UNCONDITIONAL = "unconditional"

    @property
    def needs_excess_noise(self) -> bool:
        return self is EntanglementTarget.UNCONDITIONAL


class PsdEncoding(str, Enum):
    """How ``Xi >= 0`` is written down for the solver.

    ``MINORS``
        Every principal minor of ``Xi`` is constrained non-negative, which is
        necessary and sufficient for positive semidefiniteness.  Exact, and
        exponential: ``2**n - n - 1`` rows, each a determinant of degree up to
        ``n``.  For a two-mode state that is 11 cheap rows; for three modes it is
        57 rows and 5205 expression nodes; for four it is 247 rows and 297409.

    ``CHOLESKY``
        Carry a lower-triangular factor ``L`` as extra decision variables and
        impose ``Xi = L L^T``.  Positive semidefiniteness becomes *structural*
        rather than something the solver is talked into: ``n(n+1)/2`` equality
        rows of degree **2**, growing cubically instead of exponentially -- 154
        nodes at three modes against 5205, and 312 against 297409 at four.

        The factorisation is unique only when the diagonal of ``L`` is pinned
        positive, so a small floor is applied to it.  That floor's job is to
        remove the sign degeneracy (``L`` and ``-L`` give the same ``Xi``), not
        to impose a physical margin, so it should be left tiny.

    ``CHOLESKY`` is the default, on measurements rather than taste.  Against
    ``MINORS`` on the same problems it built 5x faster for two modes and 114x
    for three, solved 1.4x and 2.1x faster overall, took fewer iterations, and
    agreed on the objective to ``2.5e-4`` and ``1.7e-3``.

    It also ends a class of failure that ``MINORS`` cannot.  Testing a matrix
    leaves the solver free to violate the test by up to its own constraint
    tolerance, and on these problems that slack corresponds to a *genuinely*
    negative eigenvalue: measured ``min eig(Xi)`` was ``-4.0e-5`` for two modes
    and ``-4.3e-4`` for three, the latter large enough to fail the post-solve
    check.  Carrying the factor makes it ``+5e-12`` and ``+2e-12`` -- the cone is
    not tested, it is inhabited.
    """

    MINORS = "minors"
    CHOLESKY = "cholesky"


class Transcription(str, Enum):
    """How the periodic problem is turned into a finite set of unknowns.

    ``SHOOTING``
        The classical transcription and the default: the period is cut into
        stages, each stage's state is a decision variable, consecutive stages
        are tied by an integrator, and the last is tied back to the first.
        Periodicity is a *constraint*, accuracy is set by the stage count, and
        the error is the integrator's -- first order in ``dt`` for a zero-order
        hold, whatever the stage scheme.

    ``HARMONIC``
        The frequency-domain transcription.  Every periodic unknown -- the
        covariance blocks, the modulation, the gain -- is carried as the
        coefficients of a truncated Fourier series, and the ODE is imposed by
        projecting its residual onto those same harmonics.  This is harmonic
        balance, the standard way to compute the periodic steady state of a
        periodically driven system, and it is the natural transcription for a
        problem Floquet theory already says has a periodic response built from
        the drive's harmonics.

        Three things change, and they are the reason to use it:

        * **Periodicity is structural.**  A truncated Fourier series is periodic
          for any coefficients, so there is no closing defect: no shooting
          residual to drive to zero and no orbit that "almost" closes.
        * **Convergence is spectral.**  For a smooth orbit the error falls
          faster than any power of ``1/M``, so a handful of harmonics can beat a
          hundred stages -- and the drive's own harmonic content says how many
          are needed, which a stage count never does.
        * **The period is one scalar.**  Differentiation is exact and carries
          the period as a single factor, rather than entering through every
          step of an integrator.

        What does not change: the bounds, the positive-semidefiniteness
        encoding, the witness and the regularisation are all still imposed on a
        time grid, because they are pointwise statements that a coefficient
        vector cannot express.  So the sample grid does not disappear; it stops
        carrying the unknowns.

        The cost is that a truncation is a modelling choice.  Too few harmonics
        and the orbit is smoothed into one the system cannot actually follow --
        the solve converges and the answer is wrong.
        :meth:`~entopt.optimize.harmonic.FourierBasis.truncation_error` on a
        time-domain solution is the check, and it is worth running once per new
        operating point.

    See :class:`~entopt.optimize.harmonic.FourierBasis` for the basis itself.
    """

    SHOOTING = "shooting"
    HARMONIC = "harmonic"


class ModulationBound(str, Enum):
    """What ``max|p|`` means when the drive is a trigonometric polynomial.

    In the time domain the drive is a table of samples and the bound is a box on
    them; there is nothing to decide.  In frequency the drive is a *function*,
    and a scalar limit can be read three ways.

    They agree on one signal: a single harmonic ``A cos(m theta)`` with no mean,
    where the power, the sum of magnitudes and the peak are all ``A``.  They
    part company as soon as there is anything else -- notably a DC offset, which
    for a stiffness modulation is a static shift and is usually present.  With
    ``a_0 = a_1 = A/sqrt(2)`` the power budget is met exactly while the drive
    peaks at ``A sqrt(2)``.

    ``ENERGY``
        ``a_0^2 + sum_m (a_m^2 + b_m^2) <= A^2`` -- the coefficient 2-norm, one
        smooth quadratic row per channel.  This bounds the drive's **power**:
        by Parseval the mean square is ``a_0^2 + (1/2) sum (a_m^2 + b_m^2)``, so
        the constraint is an RMS budget.  It does *not* bound the peak, and the
        gap is not small in principle -- a signal that puts equal power in every
        harmonic and lines their phases up at one instant reaches ``sqrt(M+1) A``
        there.  Use it when the limit is a power or heating budget, which is
        often what a modulation limit physically is.

    ``AMPLITUDE``
        ``|a_0| + sum_m sqrt(a_m^2 + b_m^2) <= A`` -- the sum of the harmonics'
        magnitudes, again one row per channel.  Each harmonic is
        ``sqrt(a^2+b^2) cos(m theta - phi)``, so the triangle inequality makes
        this a *guaranteed* bound on the peak: ``max_t |p(t)| <= A`` everywhere,
        not merely at the samples.  It is conservative, because the harmonics
        cannot all peak at the same instant unless the phases conspire, so the
        drive it admits is smaller than the true peak limit would allow.

    ``SAMPLES``
        The box, imposed pointwise on a grid ``box_oversampling`` times finer
        than the samples.  The tightest of the three -- it is the actual
        constraint, evaluated -- at the cost of one linear row per point per
        channel, and of holding only up to the overshoot between those points,
        about ``(M pi / N_fine)^2 / 2``.

    ``ENERGY`` is the default in the frequency domain: it is one smooth row per
    channel, it is what a modulation *budget* usually means physically, and it
    solves as fast as the box.  Reach for ``AMPLITUDE`` when the limit is a
    ceiling the hardware cannot exceed -- it is the only one that guarantees
    that -- and for ``SAMPLES`` when you want the least conservative answer and
    can afford a row per point.

    Measured on the two-mode pair, ``max|p| = 0.3``, eight harmonics, with the
    drive optimised:

    ==========  ===========  =========  =========  =========  ======  =====
    bound       ``E_N``      peak       2-norm     1-norm     rows    iters
    ==========  ===========  =========  =========  =========  ======  =====
    ``energy``  ``-0.0044``  ``0.468``  ``0.300``  ``0.510``  943     36
    amplitude   ``-0.1260``  ``0.300``  ``0.300``  ``0.301``  970     303
    samples     ``-0.0042``  ``0.301``  ``0.359``  ``0.684``  1516    34
    ==========  ===========  =========  =========  =========  ======  =====

    Read it as: the power budget lets the peak run 56% over the number in it;
    the guaranteed ceiling costs most of the entanglement, because the harmonics
    are not allowed to be large at once; the box asks exactly for the peak and
    gets the best of the three.
    """

    ENERGY = "energy"
    AMPLITUDE = "amplitude"
    SAMPLES = "samples"


class ControlRateMode(str, Enum):
    """Which derivative the control-rate penalty measures.

    The control is ``u = -K r_hat`` and the conditional mean obeys the
    Kalman-Bucy filter ``d r_hat = (A - BK) r_hat dt + L (dy - C r_hat dt)``, so

    .. math::

        \\dot u = -\\dot K \\hat r - K \\dot{\\hat r}
               = -\\left[\\dot K + K(A - BK)\\right]\\hat r ;-; K L \\xi .

    ``SIGNAL``
        Penalise the whole predictable part, ``M = dK/dt + K(A - BK)``, giving
        ``E[u_dot^T S_c u_dot] = tr(M^T S_c M Xi)``.  This is what "control-rate
        cost" means: the slew rate of the *signal the actuator has to produce*.
        Note it is non-zero even for a constant gain -- a high-gain loop moves
        the control fast because the state moves fast.
    ``GAIN``
        Penalise only ``dK/dt``, i.e. how quickly the gain *schedule* varies.  A
        different and narrower question -- relevant when the hardware
        implementing a time-varying gain is itself rate-limited -- and what this
        package did before the correction.

    The innovation term ``-K L xi`` is dropped either way.  The innovation is
    zero-mean, but that is not the reason: it is *white*, so its contribution to
    ``E[u_dot^T S u_dot]`` is formally infinite -- the derivative of a diffusion
    is not a process.  A real actuator's finite bandwidth regularises it; here it
    is simply outside the cost.
    """

    SIGNAL = "signal"
    GAIN = "gain"


class WitnessPlacement(str, Enum):
    """Where the symplectic witness ``V`` lives in the transcription.

    ``TERMINAL``
        A single ``V`` evaluated on the state at ``t = 0``.  The cost is then the
        smallest symplectic eigenvalue at one instant of the periodic orbit --
        the "singular cost" of the original scripts.
    ``PER_STAGE``
        One ``V`` per stage; the cost is the time integral of the smallest
        symplectic eigenvalue over the period -- the "integral cost".
    """

    TERMINAL = "terminal"
    PER_STAGE = "per_stage"


class EntanglementCost(str, Enum):
    """What "most entangled" means to the objective.

    ``SINGULAR`` (``"singular"``)
        One witness at ``t = 0``: minimise ``2 nu_min`` at a single instant of
        the orbit, i.e. maximise ``E_N`` there.
    ``INTEGRAL`` (``"integral"``)
        One witness per stage, the stage terms averaged: minimise the period
        average of ``2 nu_min``.  That is *not* the average of ``E_N``.  Since
        ``-ln`` is convex, it maximises ``-ln(mean nu / vacuum)``, a lower bound
        on the mean ``E_N``, and it keeps rewarding a lower ``nu_min`` during
        separable stretches that carry no entanglement.
    ``INTEGRAL_LOGNEG`` (``"integral-logneg"``)
        One witness per stage, each term passed through ``ln(term / 2 vacuum)``
        before averaging: minimise ``-mean E_N``, the average logarithmic
        negativity itself.  The witness lift stays exact because ``ln`` is
        increasing, so it commutes with each stage's minimisation over its own
        witness -- ``docs/integral-cost-justification.pdf``, Theorem 9.

    Both integral costs need every witness term strictly positive; for the
    logarithm that is a domain requirement, not a safeguard, so
    ``enforce_physical_cost`` must stay on.
    """

    SINGULAR = "singular"
    INTEGRAL = "integral"
    INTEGRAL_LOGNEG = "integral-logneg"

    @property
    def placement(self) -> WitnessPlacement:
        """One witness at ``t = 0``, or one per stage."""
        if self is EntanglementCost.SINGULAR:
            return WitnessPlacement.TERMINAL
        return WitnessPlacement.PER_STAGE

    @property
    def logarithmic(self) -> bool:
        """Whether each stage term enters through ``ln``."""
        return self is EntanglementCost.INTEGRAL_LOGNEG


@dataclass(frozen=True)
class PeriodicHorizon:
    """The single period the optimiser searches over.

    Attributes
    ----------
    period
        Length of one period in the model's time units (normalised time, if the
        model is normalised).
    n_steps
        Number of shooting intervals covering the period.
    """

    period: float
    n_steps: int = 125

    def __post_init__(self) -> None:
        if self.period <= 0:
            raise ValueError(f"period must be positive, got {self.period}")
        if self.n_steps < 2:
            raise ValueError(f"n_steps must be at least 2, got {self.n_steps}")

    @classmethod
    def from_frequency(cls, frequency: float, n_steps: int = 125) -> "PeriodicHorizon":
        """One period of a drive at ``frequency``: ``period = 2 pi / frequency``.

        Pair it with :meth:`~entopt.models.base.GaussianModel.mode_frequencies`
        to lock the horizon to a normal mode::

            horizon = PeriodicHorizon.from_frequency(model.mode_frequencies()[0])
        """
        if frequency <= 0:
            raise ValueError(f"frequency must be positive, got {frequency}")
        return cls(period=2.0 * np.pi / frequency, n_steps=n_steps)

    @property
    def dt(self) -> float:
        """Shooting interval length."""
        return self.period / self.n_steps

    def stage_grid(self) -> np.ndarray:
        """``n_steps`` stage times covering ``[0, period)``."""
        return np.arange(self.n_steps) * self.dt

    def settling_grid(self, n_periods: int) -> np.ndarray:
        """Grid of ``n_periods`` repeats, used to relax onto the periodic orbit.

        Simulating a few periods from the algebraic steady state and taking the
        last one is how every script here builds its initial guess.
        """
        if n_periods < 1:
            raise ValueError(f"n_periods must be at least 1, got {n_periods}")
        return np.arange(n_periods * self.n_steps) * self.dt

    def last_period_slice(self, n_periods: int) -> slice:
        """Indices of the final period inside :meth:`settling_grid`."""
        return slice((n_periods - 1) * self.n_steps, n_periods * self.n_steps)


@dataclass(frozen=True)
class ModulationBounds:
    """Symmetric box bounds on the parametric modulation.

    Attributes
    ----------
    nu_max
        Maximum fractional spring-constant modulation, scalar or per oscillator.
    xi_max
        Maximum fractional coupling modulation.  Ignored by a model that has no
        coupling modulation to bound -- the three-oscillator model modulates only
        its traps, and the single oscillator has nothing to couple to.
    """

    nu_max: float | tuple[float, float] = 0.3
    xi_max: float = 0.0

    def upper(self, n_modulation: int, n_coupling: int = 1) -> np.ndarray:
        """Upper bound vector; the lower bound is its negation.

        ``n_coupling`` says how many of the *trailing* inputs are coupling
        modulations rather than stiffness ones.  It has to be told: the split is
        a property of the model, and assuming "the last one is always xi" bounds
        a stiffness input with ``xi_max`` on any model that does not happen to
        have exactly one coupling.
        """
        n_nu = n_modulation - n_coupling
        if n_nu < 0:
            raise ValueError(
                f"a model with {n_modulation} modulation inputs cannot have "
                f"{n_coupling} coupling inputs"
            )
        nu = np.atleast_1d(np.asarray(self.nu_max, dtype=float))
        if nu.size == 1:
            nu = np.repeat(nu, n_nu)
        if nu.size != n_nu:
            raise ValueError(f"nu_max must be a scalar or have {n_nu} entries, got {nu}")
        bounds = np.concatenate([nu, np.full(n_coupling, float(self.xi_max))])
        if np.any(bounds < 0):
            raise ValueError(f"modulation bounds must be non-negative, got {bounds}")
        return bounds


@dataclass(frozen=True)
class PeriodBounds:
    """Bounds on a free limit-cycle period, as a *fraction* of the nominal one.

    The period is optimised through a dimensionless scale ``s`` with
    ``T = s * T_nominal`` and ``s`` starting at ``1``, never through ``T``
    itself.  That matters: ``T`` is ``2 pi`` in normalised units but ``3e-5`` in
    SI, and IPOPT conditions its trust region on the raw variable values.

    Free-period optimisation is genuinely delicate.  The entanglement is
    *resonant* in ``T`` -- parametric amplification wants the drive at twice a
    normal-mode frequency -- so the objective has sharp, closely spaced local
    optima, and the period enters every shooting defect multiplicatively.  Three
    things keep it tractable, and all three are on by default:

    * a **narrow box** around the nominal period.  The default ``+-15%`` keeps
      the solver inside one resonance lobe.  Widening it does not find a better
      optimum, it finds a different lobe -- use :func:`~entopt.optimize.scan_period`
      for that, which is what the landscape actually calls for.
    * a **scaled variable**, as above.
    * an optional **quadratic penalty** ``penalty * (s - 1)^2`` that anchors the
      search near the nominal period.  Raise it if the solve becomes erratic.

    Attributes
    ----------
    minimum, maximum
        Allowed range of ``s``.  Must bracket ``1``.
    penalty
        Weight on ``(s - 1)^2``.  ``0`` disables it.
    """

    minimum: float = 0.85
    maximum: float = 1.15
    penalty: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.minimum <= 1.0 <= self.maximum:
            raise ValueError(
                "the period scale bounds must be positive and bracket 1, got "
                f"[{self.minimum}, {self.maximum}]"
            )
        if self.penalty < 0:
            raise ValueError(f"the period penalty must be non-negative, got {self.penalty}")

    @classmethod
    def fractional(cls, half_width: float, penalty: float = 0.0) -> "PeriodBounds":
        """``+- half_width`` around the nominal period, e.g. ``0.1`` for ``+-10%``."""
        if not 0 < half_width < 1:
            raise ValueError(f"half_width must lie in (0, 1), got {half_width}")
        return cls(minimum=1.0 - half_width, maximum=1.0 + half_width, penalty=penalty)


@dataclass(frozen=True)
class GainBounds:
    """Box bounds on every entry of the feedback gain ``K``."""

    minimum: float = -cas.inf
    maximum: float = cas.inf

    def __post_init__(self) -> None:
        if self.minimum > self.maximum:
            raise ValueError(f"gain bounds are inverted: [{self.minimum}, {self.maximum}]")


@dataclass(frozen=True)
class ExcessNoiseBounds:
    """Bounds on the diagonal of the excess-noise covariance ``Xi``.

    Capping it is the practical way to keep the feedback from buying entanglement
    with unbounded actuator energy.
    """

    diagonal_min: float = 0.0
    diagonal_max: float = cas.inf

    def __post_init__(self) -> None:
        if self.diagonal_min < 0:
            raise ValueError(f"Xi diagonal cannot be negative, got {self.diagonal_min}")
        if self.diagonal_min > self.diagonal_max:
            raise ValueError(
                f"excess-noise bounds are inverted: [{self.diagonal_min}, {self.diagonal_max}]"
            )


@dataclass(frozen=True)
class CostWeights:
    """Regularisation weights added to the entanglement objective.

    Every term is a **mean**, written ``<f> = (1/T) integral_0^T f dt``, and is
    divided by the dimension it sums over.  So a weight keeps its meaning when
    the period, the grid or the system size changes, and it never trades against
    the entanglement term -- itself an average, or a single instant -- through
    ``T``.  See :meth:`PeriodicEntanglementProblem._regularisation` for the
    full statement and section 4.4 of ``docs/optimisation-problem.md``.

    The rate term is the one exception worth knowing: it measures the
    derivative with respect to the *phase* ``t/T``, not real time, so it asks
    how much the gain moves over a cycle.  A real-time derivative would still
    fall like ``1/T^2`` and pull a free period to a bound.  If actuator
    bandwidth is the constraint, bound the period instead.

    Weights written under the previous convention (plain ``integral ... dt``,
    no dimension divisor) are weaker here by exactly the factor they now divide
    by: multiply by ``T * nx`` for ``excess_energy``, ``T * nx * n_control``
    for ``gain_magnitude``, ``nx * n_control / T`` for ``gain_rate`` and
    ``T * n_modulation`` for ``modulation``.

    Attributes
    ----------
    excess_energy
        Weight on ``<tr(Xi)> / nx`` -- the control energy proxy, per quadrature.
    gain_magnitude
        Weight on ``<tr(K^T K)> / (nx * n_control)`` -- per gain entry.
    gain_rate
        Weight on ``<|dK/d(t/T)|^2> / (nx * n_control)``; keeps the gain
        schedule smooth over a cycle.
    modulation
        Weight on ``<|u|^2> / n_modulation``.
    """

    excess_energy: float = 0.0
    gain_magnitude: float = 0.0
    gain_rate: float = 0.0
    modulation: float = 0.0

    def __post_init__(self) -> None:
        for name in ("excess_energy", "gain_magnitude", "gain_rate", "modulation"):
            if getattr(self, name) < 0:
                raise ValueError(f"cost weight {name} must be non-negative")

    @property
    def any_active(self) -> bool:
        return any(
            getattr(self, name) > 0
            for name in ("excess_energy", "gain_magnitude", "gain_rate", "modulation")
        )


@dataclass(frozen=True)
class QuadraticCostWeights:
    """LQG-style regularisation, weighted by the state it actually acts on.

    The feedback is ``u = -K \\hat r`` and the excess-noise block is the second
    moment of the conditional mean, ``Xi = E[\\hat r \\hat r^T]``.  The expected
    quadratic costs are therefore

    ============  =========================================  ===================
    term          expectation                                expression
    ============  =========================================  ===================
    state         ``E[r^T Q_c r]``                           ``tr(Q_c Xi)``
    control       ``E[u^T R_c u]``                           ``tr(K^T R_c K Xi)``
    control rate  ``E[\\dot u^T S_c \\dot u]``                 ``tr(M^T S_c M Xi)``
    ============  =========================================  ===================

    each **averaged** over one period and divided by the dimension it traces
    over -- ``nx`` for the state term, ``n_control`` for the two control ones
    -- so that neither the period nor the system size shifts the balance
    against the entanglement term.  The rate term measures the derivative with
    respect to the phase ``t/T`` rather than real time, i.e. it carries a
    factor ``T^2``; see :class:`CostWeights` for why, and for how to convert a
    weight written under the old plain-integral convention.  Here

    .. math::

        M = \\dot K + K(A - BK).

    That second piece is the one it is easy to drop.  Differentiating
    ``u = -K \\hat r`` gives ``\\dot u = -\\dot K \\hat r - K \\dot{\\hat r}``, and the
    Kalman-Bucy filter supplies ``\\dot{\\hat r} = (A - BK)\\hat r`` up to the
    zero-mean innovation -- so a *constant* gain still produces a moving control
    signal whenever the state moves.  Set
    ``control_rate_mode = ControlRateMode.GAIN`` to penalise ``\\dot K`` alone;
    see :class:`ControlRateMode`.

    This is the physically meaningful alternative to :class:`CostWeights`, whose
    terms (``tr(Xi)``, ``||K||_F^2``, ``||\\dot K||_F^2``) are dimensionally
    inhomogeneous -- they add a phase-space area to a squared gain -- and weight
    every quadrature and every actuator identically.  Here ``Q_c``, ``R_c`` and
    ``S_c`` say which ones matter.

    Attributes
    ----------
    state
        ``Q_c``, symmetric positive semi-definite, ``nx x nx``.  ``None`` drops
        the term.
    control
        ``R_c``, symmetric positive definite, ``n_control x n_control``.
    control_rate
        ``S_c``, symmetric positive definite, ``n_control x n_control``.
    control_rate_mode
        Whether the rate penalty measures the control *signal* (default) or
        only the gain schedule; see :class:`ControlRateMode`.
    gain_magnitude
        Scalar weight on ``<tr(K^T K)> / (nx * n_control)``.  Not an LQG term -- it is a
        Tikhonov regulariser, and it is there for a specific reason.  The
        control cost ``tr(K^T R_c K Xi)`` weights the gain *by the state it
        acts on*, so wherever ``Xi`` is near-singular the gain components
        along its null direction cost nothing at all.  The optimiser then has
        a flat direction and drifts along it: on the detuned mass-ratio points
        ``||K||`` reached 350 while the objective moved by 0.3%, and the solve
        never converged.  ``||K||_F^2`` has no null space, so a small weight
        removes the degeneracy and picks the minimum-norm gain among the
        otherwise equally good ones.  The scalar scheme never needed this
        because its control cost was already ``||K||_F^2``.
    modulation
        Scalar weight on ``<|u|^2> / n_modulation``, as in
        :class:`CostWeights`.
    """

    state: np.ndarray | None = None
    control: np.ndarray | None = None
    control_rate: np.ndarray | None = None
    control_rate_mode: ControlRateMode = ControlRateMode.SIGNAL
    gain_magnitude: float = 0.0
    modulation: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "control_rate_mode", ControlRateMode(self.control_rate_mode))
        if self.modulation < 0:
            raise ValueError("the modulation weight must be non-negative")
        if self.gain_magnitude < 0:
            raise ValueError("the gain-magnitude weight must be non-negative")
        for name in ("state", "control", "control_rate"):
            value = getattr(self, name)
            if value is None:
                continue
            array = np.asarray(value, dtype=float)
            if array.ndim != 2 or array.shape[0] != array.shape[1]:
                raise ValueError(f"{name} weight must be a square matrix, got {array.shape}")
            if not np.allclose(array, array.T, atol=1e-12):
                raise ValueError(f"{name} weight must be symmetric")
            eigenvalues = np.linalg.eigvalsh(array)
            if name == "state":
                if eigenvalues.min() < -1e-12:
                    raise ValueError("the state weight Q_c must be positive semi-definite")
            elif eigenvalues.min() <= 0:
                raise ValueError(
                    f"the {name.replace('_', ' ')} weight must be positive definite"
                )
            object.__setattr__(self, name, array)

    def validate_for(self, model) -> None:
        """Check the matrix shapes against a model's dimensions."""
        expected = {
            "state": (model.nx, model.nx),
            "control": (model.n_control, model.n_control),
            "control_rate": (model.n_control, model.n_control),
        }
        for name, shape in expected.items():
            value = getattr(self, name)
            if value is not None and value.shape != shape:
                raise ValueError(
                    f"the {name.replace('_', ' ')} weight must have shape {shape} for "
                    f"this model, got {value.shape}"
                )

    @property
    def any_active(self) -> bool:
        return (
            self.modulation > 0 or self.gain_magnitude > 0
            or any(
                getattr(self, name) is not None
                for name in ("state", "control", "control_rate")
            )
        )

    @classmethod
    def isotropic(
        cls,
        nx: int,
        n_control: int,
        *,
        state: float = 0.0,
        control: float = 0.0,
        control_rate: float = 0.0,
        gain_magnitude: float = 0.0,
        control_rate_mode: ControlRateMode = ControlRateMode.SIGNAL,
        modulation: float = 0.0,
    ) -> "QuadraticCostWeights":
        """Scalar multiples of the identity -- the simplest way in.

        ``QuadraticCostWeights.isotropic(4, 2, state=0.01, control=1e-3)`` gives
        ``Q_c = 0.01 I``, ``R_c = 1e-3 I`` and no rate penalty.
        """
        return cls(
            state=state * np.eye(nx) if state else None,
            control=control * np.eye(n_control) if control else None,
            control_rate=control_rate * np.eye(n_control) if control_rate else None,
            control_rate_mode=control_rate_mode,
            gain_magnitude=gain_magnitude,
            modulation=modulation,
        )


@dataclass(frozen=True)
class SolverOptions:
    """IPOPT and CasADi settings.

    The named fields are the ones that matter for this problem; ``extra`` is the
    escape hatch for anything else.

    Performance notes, measured on the 125-stage conditional problem
    (1633 variables, 1252 constraints):

    ``expand``
        Expands the MX graph to SX.  Costs ~1.6 s once, but makes each solve
        0.58 s instead of 2.1 s.  Worth it whenever the solver is reused --
        which, since 1.0, it is: see :meth:`PeriodicEntanglementProblem.solve`.
    ``mu_strategy``
        ``"adaptive"`` (the default here, not IPOPT's) cut the iteration count
        from 38 to 31 with an identical optimum.
    ``hessian_approximation``
        Leave it alone.  ``"limited-memory"`` looks tempting for a problem this
        size but is a trap here: the exact Hessian is cheap and sparse, and
        L-BFGS turned a 38-iteration solve into 800 iterations without
        converging.
    ``linear_solver``
        MUMPS by default.  The HSL solvers (``"ma27"``, ``"ma57"``) are usually
        2-3x faster but need a separate licensed library; if you have one,
        setting this is the single biggest remaining win.
    ``warm_start``
        Start IPOPT from the previous solution's primal *and* dual variables.
        Only useful when consecutive solves are similar, i.e. inside a sweep;
        see ``warm_start_from`` on :meth:`PeriodicEntanglementProblem.solve`.
    ``jit``
        Compile the generated derivative code with a C compiler.  Off by
        default because it needs a working toolchain and the compile time
        usually exceeds what it saves unless one solver is reused hundreds of
        times.
    """

    max_iter: int = 3000
    tol: float | None = None
    constr_viol_tol: float | None = None
    print_level: int = 5
    theta_max_fact: float | None = None
    alpha_red_factor: float | None = None
    max_soc: int | None = None
    bound_relax_factor: float | None = None
    honor_original_bounds: bool | None = None
    mu_strategy: str | None = "adaptive"
    hessian_approximation: str | None = None
    linear_solver: str | None = None
    warm_start: bool = False
    expand: bool = True
    jit: bool = False
    print_time: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def to_casadi(self) -> dict[str, Any]:
        """Translate to the flat dict CasADi's ``nlpsol`` expects."""
        options: dict[str, Any] = {
            "expand": self.expand,
            "print_time": self.print_time,
            "ipopt.max_iter": int(self.max_iter),
            "ipopt.print_level": int(self.print_level),
        }
        optional = {
            "ipopt.tol": self.tol,
            "ipopt.constr_viol_tol": self.constr_viol_tol,
            "ipopt.theta_max_fact": self.theta_max_fact,
            "ipopt.alpha_red_factor": self.alpha_red_factor,
            "ipopt.max_soc": self.max_soc,
            "ipopt.bound_relax_factor": self.bound_relax_factor,
            "ipopt.mu_strategy": self.mu_strategy,
            "ipopt.hessian_approximation": self.hessian_approximation,
            "ipopt.linear_solver": self.linear_solver,
        }
        options.update({key: value for key, value in optional.items() if value is not None})
        if self.honor_original_bounds is not None:
            options["ipopt.honor_original_bounds"] = "yes" if self.honor_original_bounds else "no"
        if self.jit:
            options["jit"] = True
            options["compiler"] = "shell"
            options["jit_options"] = {"flags": ["-O2"]}
        if self.warm_start:
            # Reusing the previous point only helps if IPOPT is told not to push
            # it away from the bounds first -- but pushing too little is worse
            # than pushing too much.  IPOPT's own "very good starting point"
            # values (1e-8) assume the *same* problem; across a sweep the
            # previous point belongs to a neighbouring one, and pinning the
            # iterate to its bounds sends the solver into restoration.  These
            # are the moderate values.
            options.update(
                {
                    "ipopt.warm_start_init_point": "yes",
                    "ipopt.warm_start_bound_push": 1e-4,
                    "ipopt.warm_start_bound_frac": 1e-4,
                    "ipopt.warm_start_slack_bound_push": 1e-4,
                    "ipopt.warm_start_slack_bound_frac": 1e-4,
                    "ipopt.warm_start_mult_bound_push": 1e-4,
                }
            )
        options.update(self.extra)
        return options

    def cache_key(self) -> tuple:
        """Identity of the underlying CasADi solver object.

        Two option sets with the same key can share one ``nlpsol``; building it
        is ~95% of the cost of a single solve, so this is what makes sweeps
        affordable.
        """
        return tuple(sorted(self.to_casadi().items(), key=lambda item: item[0]))

    @classmethod
    def quiet(cls, **kwargs) -> "SolverOptions":
        """Preset with IPOPT's console output turned off."""
        kwargs.setdefault("print_level", 0)
        kwargs.setdefault("print_time", False)
        return cls(**kwargs)


@dataclass
class InitialGuess:
    """Starting point for the NLP.

    Attributes
    ----------
    states
        ``(state_dimension, n_steps)`` trajectory over one period.
    modulation
        ``(n_modulation, n_steps)``, required when the modulation is optimised.
    gains
        ``(n_control, nx, n_steps)``, required when the gain is optimised.
    residual
        ``max |F(x_{N-1}) - x_0|`` after refinement -- how far the guess is from
        satisfying the periodicity constraint.  Machine precision means the
        optimiser starts on a feasible orbit.
    witness
        ``(nx, 2)`` symplectic witness; ``None`` uses
        :func:`entopt.optimize.periodic.default_witness`, which is feasible by
        construction.  Two of the original scripts started from a witness that
        violated its own equality constraint.
    """

    states: np.ndarray
    modulation: np.ndarray | None = None
    gains: np.ndarray | None = None
    witness: np.ndarray | None = None
    #: Residual of the periodicity constraint, if the orbit was refined.
    #: ``None`` means it was never measured, not that it is zero.
    residual: float | None = None
    #: Starting value of the free period, as a multiple of the nominal one
    #: (only used with ``optimise_period``).  ``None`` starts at the nominal
    #: period.  Set it when the guess was settled at another period -- e.g. seeded
    #: from a neighbouring solution -- so the states and the period agree.
    period_scale: float | None = None

    def validate(self, *, n_state: int, n_steps: int) -> None:
        states = np.asarray(self.states, dtype=float)
        if states.shape != (n_state, n_steps):
            raise ValueError(
                f"state guess must have shape ({n_state}, {n_steps}), got {states.shape}"
            )
        if not np.all(np.isfinite(states)):
            raise ValueError("state guess contains non-finite values")
