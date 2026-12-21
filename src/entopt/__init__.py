"""Entanglement optimisation for continuously measured Gaussian quantum systems.

Typical use::

    from entopt import (
        CoupledOscillatorPair, load_preset, PeriodicHorizon,
        conditional_initial_guess, sinusoidal_modulation,
        PeriodicEntanglementProblem, ModulationBounds, SolverOptions,
    )

    model = CoupledOscillatorPair(load_preset("ground_state_cooling"))
    horizon = PeriodicHorizon(period=2 * np.pi, n_steps=125)
    guess = conditional_initial_guess(
        model, horizon, sinusoidal_modulation(horizon.stage_grid(), nu_amplitude=0.3)
    )
    problem = PeriodicEntanglementProblem(
        model, horizon, modulation_bounds=ModulationBounds(nu_max=0.3)
    ).build(guess)
    solution = problem.solve(SolverOptions.quiet())
    print(solution.summary())

Layout
------
``linalg``          symmetric-matrix packing and the symplectic form
``gaussian``        symplectic eigenvalues, partial transpose, log-negativity
``parameters``      physical parameter sets and named presets
``models``          the ``A, B, C, G, R`` system models
``riccati``         symbolic Riccati equations
``integrate``       fixed-step and adaptive time integration
``steady_state``    algebraic Riccati and Lyapunov solutions
``control``         LQR gains from the value function
``initial_guess``   relaxation onto the periodic orbit
``optimize``        the periodic multiple-shooting NLP
``plotting``        diagnostic and publication figures
``storage``         named result archives
"""

from __future__ import annotations

__version__ = "1.0.0"

from .control import lqr_gain, lqr_gain_series
from .gaussian import (
    logarithmic_negativity,
    partial_transpose_matrix,
    purity,
    symplectic_eigenvalues,
    symplectic_spectrum,
)
from .initial_guess import (
    conditional_initial_guess,
    sinusoidal_modulation,
    unconditional_initial_guess,
)
from .integrate import integrate, make_step_integrator
from .linalg import symplectic_form, unvech, vech
from .models import (
    CoupledOscillatorPair,
    CoupledOscillatorStar,
    CoupledOscillatorTriple,
    GaussianModel,
    SingleOscillator,
)
from .optimize import (
    CONTROLLABILITY_WARNING_THRESHOLD,
    RetryAttempt,
    ControlRateMode,
    PsdEncoding,
    CostWeights,
    EntanglementTarget,
    ExcessNoiseBounds,
    GainBounds,
    InitialGuess,
    ModulationBounds,
    PeriodBounds,
    PeriodicEntanglementProblem,
    PeriodicHorizon,
    PeriodicSolution,
    QuadraticCostWeights,
    SolverOptions,
    PeriodScan,
    attempt_solve,
    mentions_the_period,
    retry_plan,
    scan_period,
    WitnessPlacement,
    EntanglementCost,
    ModulationBound,
    FourierBasis,
    Transcription,
    solve_with_retries,
)
from .parameters import (
    CoupledOscillatorParameters,
    StarOscillatorParameters,
    ThreeOscillatorParameters,
    SingleOscillatorParameters,
    available_presets,
    coupled_natural_frequency,
    load_preset,
)
from .riccati import OdeType
from .steady_state import (
    conditional_steady_state,
    excess_noise_steady_state,
    lqr_steady_state,
    unconditional_steady_state,
)
from .verification import (
    LimitCycleReport,
    NormalisationReport,
    check_normalisation,
    DimensionlessParameters,
    dimensionless_parameters,
    verify_limit_cycle,
)
from .storage import git_revision, load_legacy_npz, load_result, run_metadata, save_result

__all__ = [
    "__version__",
    # linear algebra / Gaussian quantities
    "vech",
    "unvech",
    "symplectic_form",
    "symplectic_eigenvalues",
    "symplectic_spectrum",
    "partial_transpose_matrix",
    "logarithmic_negativity",
    "purity",
    # parameters
    "SingleOscillatorParameters",
    "CoupledOscillatorParameters",
    "ThreeOscillatorParameters",
    "StarOscillatorParameters",
    "coupled_natural_frequency",
    "load_preset",
    "available_presets",
    # models
    "GaussianModel",
    "SingleOscillator",
    "CoupledOscillatorPair",
    "CoupledOscillatorTriple",
    "CoupledOscillatorStar",
    # dynamics
    "OdeType",
    "integrate",
    "make_step_integrator",
    "conditional_steady_state",
    "excess_noise_steady_state",
    "lqr_steady_state",
    "unconditional_steady_state",
    "lqr_gain",
    "lqr_gain_series",
    # optimisation
    "PeriodicHorizon",
    "ModulationBounds",
    "GainBounds",
    "PeriodBounds",
    "ExcessNoiseBounds",
    "CostWeights",
    "QuadraticCostWeights",
    "EntanglementTarget",
    "SolverOptions",
    "InitialGuess",
    "WitnessPlacement",
    "EntanglementCost",
    "ModulationBound",
    "FourierBasis",
    "Transcription",
    "CONTROLLABILITY_WARNING_THRESHOLD",
    "RetryAttempt",
    "retry_plan",
    "mentions_the_period",
    "ControlRateMode",
    "PsdEncoding",
    "PeriodicEntanglementProblem",
    "PeriodicSolution",
    "attempt_solve",
    "scan_period",
    "PeriodScan",
    "solve_with_retries",
    "sinusoidal_modulation",
    "conditional_initial_guess",
    "unconditional_initial_guess",
    # io
    "save_result",
    "load_result",
    "load_legacy_npz",
    "run_metadata",
    "git_revision",
    # verification
    "verify_limit_cycle",
    "LimitCycleReport",
    "check_normalisation",
    "NormalisationReport",
    "DimensionlessParameters",
    "dimensionless_parameters",
]
