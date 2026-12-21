"""Common interface for the linear Gaussian models.

A model supplies a continuously measured, linearly controlled system

.. math::

    \\dot r = A r + B u + G \\, dW, \\qquad dy = C r \\, dt + R^{1/2} dV

as CasADi ``SX`` expressions in two groups of symbols:

``physical``
    Time-invariant constants (masses, spring constants, spectral densities).
    They stay symbolic so a sweep can change them without rebuilding the
    optimisation problem.
``modulation``
    The time-varying *parametric* drive -- what the optimiser searches over.
    For the oscillator pair this is ``(nu_1, nu_2, xi)``: fractional detuning of
    each spring constant and of the coupling.

The full CasADi parameter vector of any ODE built from a model is

``p = [physical..., modulation..., (K flattened column-major, if applicable)]``

Note the deliberate separation between ``n_modulation`` (the drive the optimiser
searches over, dimension 3 for the pair) and ``n_control`` (the number of
feedback actuators, dimension 2).  The original code stored only ``Nu`` and used
it for both, which happened to work solely because the single-oscillator model
has one of each.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import casadi as cas
import numpy as np
from scipy.linalg import expm

from ..gaussian import partial_transpose_matrix
from ..linalg import vech_length

__all__ = ["GaussianModel"]


class GaussianModel(ABC):
    """Abstract linear Gaussian system with parametric modulation and feedback."""

    #: Number of bosonic modes; the state dimension is ``2 * n_modes``.
    n_modes: int
    #: Number of feedback actuators (columns of ``B``).
    n_control: int
    #: Number of parametric modulation inputs.
    n_modulation: int
    #: Human-readable names of the modulation inputs, in order.
    modulation_names: tuple[str, ...]
    #: How many *trailing* modulation inputs are coupling modulations rather than
    #: trap stiffnesses.  Bounds are applied by kind, so this cannot be guessed.
    n_coupling_modulation: int = 0

    def __init__(self) -> None:
        self.A_sym: cas.SX | None = None
        self.B_sym: cas.SX | None = None
        self.C_sym: cas.SX | None = None
        self.G_sym: cas.SX | None = None
        self.R_sym: cas.SX | None = None
        self.physical_sym: cas.SX | None = None
        self.modulation_sym: cas.SX | None = None

    # -- shape helpers ------------------------------------------------------ #
    @property
    def nx(self) -> int:
        """Phase-space dimension, ``2 * n_modes``."""
        return 2 * self.n_modes

    @property
    def n_covariance(self) -> int:
        """Length of a packed covariance vector for this model."""
        return vech_length(self.nx)

    @property
    def n_gain(self) -> int:
        """Number of entries in a feedback gain matrix ``K`` (shape ``n_control x nx``)."""
        return self.n_control * self.nx

    @property
    def parameter_sym(self) -> cas.SX:
        """``vertcat(physical, modulation)`` -- the ``p`` of every ODE."""
        return cas.vertcat(self.physical_sym, self.modulation_sym)

    @property
    def n_parameters(self) -> int:
        return int(self.parameter_sym.shape[0])

    def partial_transpose(self, modes: int | tuple[int, ...] = -1) -> np.ndarray:
        """Partial-transpose matrix matching this model's quadrature ordering."""
        return partial_transpose_matrix(self.n_modes, modes)

    @property
    @abstractmethod
    def vacuum_level(self) -> float:
        """Symplectic eigenvalue of the vacuum *in this model's coordinates*.

        ``1/2`` for the normalised models, ``hbar/2`` for the un-normalised ones.
        Pass it to :func:`entopt.gaussian.logarithmic_negativity` -- the bare
        ``-log(2 nu)`` is only correct when this equals ``1/2``.
        """

    # -- construction ------------------------------------------------------- #
    @abstractmethod
    def _build(self) -> None:
        """Populate the symbolic matrices and the two symbol groups."""

    @abstractmethod
    def physical_values(self) -> np.ndarray:
        """Numeric values for ``physical_sym``, in symbol order."""

    # -- parameter assembly ------------------------------------------------- #
    def parameter_values(
        self,
        modulation=None,
        *,
        physical: np.ndarray | None = None,
        gain: np.ndarray | None = None,
    ) -> cas.DM:
        """Build the numeric ``p`` vector for one time step.

        Parameters
        ----------
        modulation
            Length-``n_modulation`` values, or ``None`` for no modulation.
        physical
            Override for the physical constants; defaults to
            :meth:`physical_values`.
        gain
            Feedback gain ``K`` of shape ``(n_control, nx)``, appended
            column-major.  Required by the unconditional ODE and ignored by the
            others.
        """
        physical_values = self.physical_values() if physical is None else np.asarray(physical, float)
        if physical_values.shape != (int(self.physical_sym.shape[0]),):
            raise ValueError(
                f"expected {int(self.physical_sym.shape[0])} physical parameters, "
                f"got {physical_values.shape}"
            )

        if modulation is None:
            modulation_values = np.zeros(self.n_modulation)
        else:
            modulation_values = np.atleast_1d(np.asarray(modulation, dtype=float)).ravel()
        if modulation_values.shape != (self.n_modulation,):
            raise ValueError(
                f"expected {self.n_modulation} modulation inputs "
                f"({', '.join(self.modulation_names)}), got shape {modulation_values.shape}"
            )

        parameters = cas.vertcat(cas.DM(physical_values), cas.DM(modulation_values))
        if gain is not None:
            gain = np.asarray(gain, dtype=float)
            if gain.shape != (self.n_control, self.nx):
                raise ValueError(
                    f"gain K must have shape ({self.n_control}, {self.nx}), got {gain.shape}"
                )
            parameters = cas.vertcat(parameters, cas.reshape(cas.DM(gain), (self.n_gain, 1)))
        return parameters

    # -- numeric evaluation ------------------------------------------------- #
    def matrices(
        self,
        modulation=None,
        *,
        physical: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate ``A, B, C, G, R`` numerically at one modulation setting."""
        evaluate = cas.Function(
            "model_matrices",
            [self.parameter_sym],
            [self.A_sym, self.B_sym, self.C_sym, self.G_sym, self.R_sym],
            ["p"],
            ["A", "B", "C", "G", "R"],
        )
        result = evaluate(p=self.parameter_values(modulation, physical=physical))
        return {key: np.array(result[key].full()) for key in ("A", "B", "C", "G", "R")}

    def mode_frequencies(self, modulation=None, **kwargs) -> np.ndarray:
        """Oscillation frequencies of the open-loop dynamics, ascending.

        The distinct magnitudes of the imaginary parts of ``eig(A)``, in the
        model's own time units.  For a normalised model the lowest one is ``1``
        by construction, which is what makes a period of ``2 pi`` the natural
        default.
        """
        eigenvalues = np.linalg.eigvals(self.matrices(modulation, **kwargs)["A"])
        frequencies = np.unique(np.round(np.abs(eigenvalues.imag), 9))
        frequencies = frequencies[frequencies > 0]
        if frequencies.size == 0:
            raise ValueError("this model has no oscillatory modes")
        return frequencies

    def mode_controllability(self, modulation=None, **kwargs) -> np.ndarray:
        """How strongly each open-loop mode couples to the actuators, in ``[0, 1]``.

        The per-eigenvector PBH measure ``|w_i^H B| / (|w_i| |B|)`` for each left
        eigenvector ``w_i`` of ``A``.  A zero means that mode is *uncontrollable*:
        no gain can influence it.

        This matters because the oscillators are almost undamped (the normalised
        damping here is ~1e-9), so an uncontrollable mode is marginally stable
        rather than self-correcting.  The excess-noise equation then has no
        bounded periodic solution at all, and the unconditional problem is
        ill-posed -- which a solver reports as "did not converge", giving no clue
        that the fault is in the actuation rather than the numerics.

        With one actuator the force direction is fixed, so a mode whose shape
        turns orthogonal to it is lost.  For the shipped parameters this happens
        at ``m_2/m_1 = 1.1778``; two actuators span the whole force space and
        never lose a mode.

        **This is a per-mode diagnostic, not the whole story.**  It is exact only
        when the eigenvalues of ``A`` are distinct.  For a repeated eigenvalue the
        eigenvectors are not unique, so a projection onto any particular choice of
        them can be comfortably non-zero while the system is uncontrollable -- one
        input cannot govern two modes that oscillate at the same frequency.  Use
        it to see *which* mode is in trouble; use :meth:`controllability_margin`
        to decide whether there is trouble at all.
        """
        matrices = self.matrices(modulation, **kwargs)
        A, B = matrices["A"], matrices["B"]
        scale = np.linalg.norm(B)
        if scale == 0:
            return np.zeros(self.nx)
        _, left = np.linalg.eig(A.T)
        return np.array(
            [
                np.linalg.norm(left[:, i].conj() @ B) / (np.linalg.norm(left[:, i]) * scale)
                for i in range(A.shape[0])
            ]
        )

    def controllability_margin(self, modulation=None, **kwargs) -> float:
        """Distance to uncontrollability: ``0`` means some mode cannot be reached.

        The rank form of the Popov--Belevitch--Hautus test.  ``(A, B)`` is
        controllable iff ``[A - lambda I, B]`` has full row rank at every
        eigenvalue ``lambda`` of ``A``; how far it is from losing rank is its
        smallest singular value, so

        ``margin = min_lambda sigma_min([A - lambda I, B]) / ||[A, B]||``

        with the norm making it scale-free.

        Unlike :meth:`mode_controllability` this is correct for *repeated*
        eigenvalues, and that is not a technicality here.  The shipped oscillators
        are identical, so as the static coupling ``g`` goes to zero their normal
        modes become degenerate, and a single actuator cannot control a degenerate
        pair however well it is aligned with each mode separately.  The margin
        falls off linearly with ``g`` -- ``7e-4`` at ``g/c = 0.01`` against
        ``0.26`` for two actuators -- while the per-eigenvector measure reads a
        flat ``0.17`` across the whole range and sees nothing.

        Two independent failure mechanisms therefore show up on this one scale:
        a mode turning orthogonal to a fixed actuator (the mass sweep) and two
        modes becoming degenerate (the coupling sweep).
        """
        matrices = self.matrices(modulation, **kwargs)
        A, B = matrices["A"], matrices["B"]
        scale = np.linalg.norm(np.hstack([A, B]))
        if scale == 0:
            return 0.0
        identity = np.eye(A.shape[0])
        return float(
            min(
                np.linalg.svd(
                    np.hstack([A - eigenvalue * identity, B]), compute_uv=False
                ).min()
                for eigenvalue in np.linalg.eigvals(A)
            )
            / scale
        )

    def controllability_gramian(
        self, time: float = 2 * np.pi, modulation=None, **kwargs
    ) -> np.ndarray:
        """The reachability Gramian over a window of length ``time``,

        ``W(T) = int_0^T exp(A s) B B^T exp(A^T s) ds`` .

        ``W`` is the shape of what the actuators can reach: the set of states
        reachable from rest with control energy ``int |u|^2 dt <= 1`` is the
        ellipsoid ``{x : x^T W^-1 x <= 1}``, so the minimum energy needed to
        reach a unit vector ``v`` in time ``T`` is ``1 / (v^T W v)`` and the
        worst direction costs ``1 / lambda_min(W)``.  A singular ``W`` means some
        direction cannot be reached at any energy.

        **Finite horizon, deliberately.**  The infinite-horizon Gramian is the
        more familiar object, but it is the wrong one here: it solves
        ``A W + W A^T + B B^T = 0`` and so exists only for a Hurwitz ``A``, which
        these oscillators satisfy only barely -- the shipped damping puts the
        eigenvalues at a real part of ``-2.5e-9``, and the resulting ``W`` is of
        order ``1/gamma ~ 1e8``, dominated by how long the ringdown lasts rather
        than by how well the actuators reach.  Over one drive period the question
        is the one the periodic problem actually asks: what can the actuators
        reach *within a period*.  ``time`` therefore defaults to ``2 pi``, one
        period of the normalised fundamental; pass ``horizon.period`` to match a
        particular run.

        Computed by Van Loan's identity rather than by quadrature: the block
        matrix ``[[-A, BB^T], [0, A^T]] T`` exponentiates to blocks whose product
        ``F22^T F12`` is exactly ``W(T)``.  No integration error, one matrix
        exponential.

        Like :meth:`controllability_margin` this freezes the modulation at a
        single sample -- by default the unmodulated system.  A periodically driven
        system can be controllable when every frozen system along the orbit is
        not, so both measures are conservative for the modulated problem: they
        can report trouble the optimiser then solves anyway.  They do not miss
        trouble that is there.
        """
        matrices = self.matrices(modulation, **kwargs)
        A, B = matrices["A"], matrices["B"]
        n = A.shape[0]
        block = np.block([[-A, B @ B.T], [np.zeros_like(A), A.T]])
        exponential = expm(block * float(time))
        gramian = exponential[n:, n:].T @ exponential[:n, n:]
        return (gramian + gramian.T) / 2  # symmetric by construction, not by luck

    def gramian_margin(
        self, time: float = 2 * np.pi, modulation=None, normalise: bool = True, **kwargs
    ) -> float:
        """How reachable the *worst* direction is: the smallest eigenvalue of
        :meth:`controllability_gramian`, by default divided by the largest.

        The normalised form is the eccentricity of the reachability ellipsoid,
        which is dimensionless, unchanged by rescaling ``B`` or the units of the
        state, and lies in ``[0, 1]``: ``1`` is an isotropic reach, ``0`` is a
        direction that cannot be reached at all.  ``normalise=False`` returns
        ``lambda_min(W)`` itself, whose reciprocal is the minimum control energy
        to reach the worst unit direction in time ``time``.

        **It measures the same thing as** :meth:`controllability_margin`
        **, squared.**  Both vanish exactly when ``(A, B)`` loses a mode, but the
        Gramian is quadratic in the state where the PBH distance is linear, so
        the two are related by ``mu = const * sqrt(lambda_min/lambda_max)`` along
        a sweep: ``0.216 +- 0.031`` for the shipped pair with one actuator and
        ``0.390 +- 0.050`` with two, over 400 mass ratios.  The prefactor belongs
        to the actuator geometry rather than to the sweep, so it is constant as
        the parameters move but not across different ``B``.  That is worth
        knowing in both directions.  It makes the Gramian the more *legible* of the two --
        it answers "at what energy?" rather than "rank-deficient or not?" -- and
        it makes it the less *numerically useful*: squaring the measure halves
        the significant digits, so where the PBH margin reads a clean ``1e-6``
        the Gramian is already at ``2e-11``, and a system an order of magnitude
        worse would put it under the noise floor of the matrix exponential.
        Skip decisions are therefore taken on ``mu``; this is the diagnostic that
        says what the loss costs.
        """
        gramian = self.controllability_gramian(time, modulation, **kwargs)
        eigenvalues = np.linalg.eigvalsh(gramian)
        smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])
        if largest <= 0:
            return 0.0  # B = 0: nothing is reachable, and the ratio is 0/0
        return max(smallest, 0.0) / largest if normalise else max(smallest, 0.0)

    #: Constructor keywords that define this model's *structure*, as opposed to
    #: its numbers.  :meth:`with_parameters` carries them across.
    structural_flags: tuple[str, ...] = ()

    def with_parameters(self, parameters):
        """A model of the same structure built from a different parameter set.

        Used to build the ideal-limit twin in
        :func:`entopt.verification.check_normalisation` without the caller
        having to remember which flags the original was constructed with.
        """
        flags = {name: getattr(self, name) for name in self.structural_flags}
        return type(self)(parameters, **flags)

    def process_noise(self, modulation=None, **kwargs) -> np.ndarray:
        """``Q = G G^T``, the process-noise covariance rate."""
        G = self.matrices(modulation, **kwargs)["G"]
        return G @ G.T

    def measurement_map(self, modulation=None, **kwargs) -> np.ndarray:
        """``S = C^T R^-1 C``, the measurement information rate."""
        matrices = self.matrices(modulation, **kwargs)
        C, R = matrices["C"], matrices["R"]
        return C.T @ np.linalg.inv(R) @ C

    def describe(self, modulation=None) -> str:
        """Multi-line summary of the system, for the top of a run.

        Prints the parameter set, the mode frequencies, the vacuum level and the
        numeric matrices -- the diagnostic block the old scripts open with,
        available anywhere without copying it around.
        """
        matrices = self.matrices(modulation)
        lines = [getattr(self.parameters, "describe", lambda: repr(self.parameters))()]
        lines.append("")
        lines.append(f"mode frequencies            : {self.mode_frequencies()}")
        lines.append(f"vacuum symplectic eigenvalue: {self.vacuum_level:.6g}")
        for name in ("A", "B", "C", "R"):
            lines.append(f"\n{name} =\n{matrices[name]}")
        lines.append(f"\nQ = G G^T =\n{matrices['G'] @ matrices['G'].T}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"{type(self).__name__}(n_modes={self.n_modes}, nx={self.nx}, "
            f"n_control={self.n_control}, n_modulation={self.n_modulation})"
        )
