"""Two spring-coupled, continuously measured harmonic oscillators.

State ordering is ``(x_1, x_2, p_1, p_2)`` with *canonical momenta*, matching the
symplectic form ``J = [[0, I], [-I, 0]]``.  A force therefore enters the momentum
equations directly, with no ``1/m``; the mass appears in the ``M^-1`` block that
maps momentum to velocity.

Modulation inputs are fractional:

* ``nu_1, nu_2`` scale the two spring constants, ``c_k -> c_k (1 + nu_k)``;
* ``xi`` scales the coupling, ``g -> g (1 + xi)``.
"""

from __future__ import annotations

import casadi as cas
import numpy as np

from ..parameters import CoupledOscillatorParameters
from .base import GaussianModel

__all__ = ["CoupledOscillatorPair"]


class CoupledOscillatorPair(GaussianModel):
    """Coupled oscillator pair with parametric modulation and feedback control.

    Parameters
    ----------
    parameters
        Physical constants.  Use :meth:`CoupledOscillatorParameters.with_consistent_frequency`
        so that ``Ome_0`` really is the system's lowest normal-mode frequency;
        the presets already do.
    normalise
        Non-dimensionalise: rescale quadratures by the zero-point amplitudes and
        time by ``Ome_0``.  Strongly recommended -- with SI parameters the
        un-normalised problem spans 30 orders of magnitude.  After normalising,
        the vacuum sits at ``1/2`` and the familiar ``E_N = -log(2 nu)`` holds.
    differential_measurement
        ``True`` measures the sum and difference of the two positions;
        ``False`` measures each position separately.
    dynamic_measurement_noise
        Tie the read-out strength to the modulation: ``R_kk -> Snn_k/(1 + nu_k)``
        and the back-action to ``Sff_k (1 + nu_k)``.
    single_control
        ``True`` drives both oscillators from one actuator (``B`` has one active
        column); ``False`` gives each oscillator its own actuator.
    """

    n_modes = 2
    n_control = 2
    n_modulation = 3
    modulation_names = ("nu_1", "nu_2", "xi")
    n_coupling_modulation = 1

    structural_flags = (
        "normalise",
        "differential_measurement",
        "dynamic_measurement_noise",
        "single_control",
    )

    def __init__(
        self,
        parameters: CoupledOscillatorParameters | None = None,
        *,
        normalise: bool = True,
        differential_measurement: bool = False,
        dynamic_measurement_noise: bool = True,
        single_control: bool = False,
    ) -> None:
        super().__init__()
        self.parameters = parameters or CoupledOscillatorParameters().with_consistent_frequency()
        self.normalise = bool(normalise)
        self.differential_measurement = bool(differential_measurement)
        self.dynamic_measurement_noise = bool(dynamic_measurement_noise)
        self.single_control = bool(single_control)
        self._build()

    # -- construction ------------------------------------------------------- #
    def _build(self) -> None:
        Ome_0 = cas.SX.sym("Ome_0")
        c = cas.SX.sym("c", 2)
        m = cas.SX.sym("m", 2)
        gam = cas.SX.sym("gam", 2)
        g = cas.SX.sym("g")
        C_mV = cas.SX.sym("C_mV", 2)
        C_NV = cas.SX.sym("C_NV", 2)
        Sff = cas.SX.sym("Sff", 2)
        Snn = cas.SX.sym("Snn", 2)
        # Symbolic, so that a problem compiled once and reused across parameter
        # values (e.g. a mass-ratio sweep, where S_th follows the mass) sees the
        # thermal noise of each point rather than that of the build parameters.
        S_th = cas.SX.sym("S_th", 2)

        nu = cas.SX.sym("nu", 2)
        xi = cas.SX.sym("xi")

        self.physical_sym = cas.vertcat(Ome_0, c, m, gam, g, C_mV, C_NV, Sff, Snn, S_th)
        self.modulation_sym = cas.vertcat(nu, xi)

        # -- Hamiltonian and dissipative structure -------------------------- #
        stiffness = cas.diag(c * (1 + nu))
        coupling = g * (1 + xi) * cas.SX([[1, -1], [-1, 1]])
        mass = cas.diag(m)
        damping = cas.diag(gam)

        A = cas.SX.zeros(4, 4)
        A[0:2, 2:4] = cas.inv(mass)
        A[2:4, 0:2] = -(stiffness + coupling)
        A[2:4, 2:4] = -damping

        # -- actuation ------------------------------------------------------ #
        B = cas.SX.zeros(4, 2)
        if self.single_control:
            # One physical actuator whose force reaches both oscillators.
            B[2, 0] = C_NV[0]
            B[3, 0] = C_NV[1]
        else:
            B[2, 0] = C_NV[0]
            B[3, 1] = C_NV[1]

        # -- measurement ---------------------------------------------------- #
        C = cas.SX.zeros(2, 4)
        if self.differential_measurement:
            C[0, 0], C[0, 1] = C_mV[0], C_mV[1]
            C[1, 0], C[1, 1] = C_mV[0], -C_mV[1]
        else:
            C[0, 0] = C_mV[0]
            C[1, 1] = C_mV[1]

        # -- noise ---------------------------------------------------------- #
        # Both branches drive the *momentum* rows (2 and 3).  The original code
        # wrote row 1 -- the position of oscillator 2 -- in the static branch,
        # which injected force noise into the wrong equation.
        G = cas.SX.zeros(4, 2)
        R = cas.SX.zeros(2, 2)
        if self.dynamic_measurement_noise:
            R[0, 0] = Snn[0] / (1 + nu[0])
            R[1, 1] = Snn[1] / (1 + nu[1])
            G[2, 0] = cas.sqrt(Sff[0] * (1 + nu[0] + S_th[0]))
            G[3, 1] = cas.sqrt(Sff[1] * (1 + nu[1] + S_th[1]))
        else:
            R[0, 0] = Snn[0]
            R[1, 1] = Snn[1]
            G[2, 0] = cas.sqrt(Sff[0] * (1 + S_th[0]))
            G[3, 1] = cas.sqrt(Sff[1] * (1 + S_th[1]))

        if self.normalise:
            A, B, C, G, R = self._normalise(A, B, C, G, R, Ome_0, m)

        self.A_sym, self.B_sym, self.C_sym, self.G_sym, self.R_sym = A, B, C, G, R

    def _normalise(self, A, B, C, G, R, Ome_0, m):
        """Zero-point scaling of the quadratures plus time rescaling by ``Ome_0``.

        With ``Lambda = diag(sqrt(hbar/(Ome_0 m)), sqrt(hbar Ome_0 m))`` and
        ``tau = Ome_0 t``, the covariance transforms as
        ``Sigma_z = Lambda^-1 Sigma Lambda^-T`` and the Riccati equation keeps
        its form with

        ``A -> Lambda^-1 A Lambda / Ome_0``,  ``B -> Lambda^-1 B / Ome_0``,
        ``G -> Lambda^-1 G / sqrt(Ome_0)``.

        The readout is *whitened* rather than rescaled: ``sqrt(R^-1)`` is folded
        into ``C``, so ``C -> sqrt(R^-1) C Lambda / sqrt(Ome_0)`` and ``R -> 1``.
        The innovation is then measured in units of its own noise, and nothing
        downstream inverts an ``R`` that spans orders of magnitude.  Only
        ``C^T R^-1 C`` enters the dynamics and it is untouched:
        ``C_z^T C_z = Lambda^T C^T R^-1 C Lambda / Ome_0``, which is what the
        old ``c_scale`` split produced as well.
        """
        hbar = self.parameters.hbar

        Lambda = cas.SX.zeros(4, 4)
        Lambda[0, 0] = cas.sqrt(hbar / ( Ome_0 * m[0]))
        Lambda[1, 1] = cas.sqrt(hbar / ( Ome_0 * m[1]))
        Lambda[2, 2] = cas.sqrt(hbar * Ome_0 * m[0])
        Lambda[3, 3] = cas.sqrt(hbar * Ome_0 * m[1])
        Lambda_inv = cas.inv(Lambda)

        A_z = cas.simplify(Lambda_inv @ A @ Lambda / Ome_0)
        B_z = cas.simplify(Lambda_inv @ B / Ome_0)
        G_z = cas.simplify(Lambda_inv @ G / cas.sqrt(Ome_0))

        C_z = cas.simplify(cas.sqrt(cas.inv(R)) @ C @ Lambda / cas.sqrt(Ome_0))
        R_z = cas.DM.eye(2)

        return A_z, B_z, C_z, G_z, R_z

    def physical_values(self) -> np.ndarray:
        return self.parameters.to_vector()

    @property
    def vacuum_level(self) -> float:
        """``1/2`` when normalised, ``hbar/2`` otherwise.

        The normalisation ``Lambda`` satisfies ``Lambda^T J Lambda = hbar J``, so
        it is symplectic up to the factor ``hbar``; dividing the covariance by
        ``hbar`` is exactly what moves the vacuum from ``hbar/2`` to ``1/2``.
        """
        return 0.5 if self.normalise else 0.5 * self.parameters.hbar

    @property
    def time_scale(self) -> float:
        """Factor converting normalised time back to physical time: ``t = tau / Ome_0``."""
        return 1.0 / self.parameters.Ome_0 if self.normalise else 1.0
