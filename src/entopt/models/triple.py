"""Three spring-coupled, continuously measured oscillators.

The smallest system in which entanglement has a *structure* rather than a value:
with three modes the question "how entangled is it" has no answer until a
bipartition is named.  The one this model is built for is **one particle against
the other two**, so the partial transpose acts on a single mode and
:math:`\\mathcal E_{\\mathcal N}` measures the ``1|23`` split.

Compared with :class:`~entopt.models.coupled.CoupledOscillatorPair`:

* only the three trap stiffnesses are modulated -- ``p = (nu_1, nu_2, nu_3)``.
  There is no coupling modulation, so entanglement has to be generated purely by
  driving the traps against a *static* spring network.
* all three positions are measured, independently -- ``C`` is ``3 x 6``.
* there are exactly **two** feedback channels for three oscillators, each with
  its own force pattern across all three.  Two channels cannot span the
  three-dimensional force space, so some direction is always unactuated; which
  one depends on ``C_NV``, and whether it matters is what
  :meth:`~entopt.models.base.GaussianModel.controllability_margin` reports.
"""

from __future__ import annotations

import casadi as cas
import numpy as np

from ..parameters import ThreeOscillatorParameters
from .base import GaussianModel

__all__ = ["CoupledOscillatorTriple"]


class CoupledOscillatorTriple(GaussianModel):
    """Three coupled oscillators, stiffness-modulated, with two feedback channels.

    Parameters
    ----------
    normalise
        Rescale quadratures by their zero-point amplitudes and time by
        ``Ome_0``, which moves the vacuum to ``1/2``.  Leave it on.
    dynamic_measurement_noise
        Tie the read-out strength to the modulation, as in the two-mode model:
        ``R_kk -> Snn_k/(1 + nu_k)`` and the back-action to ``Sff_k (1 + nu_k)``.
    """

    n_modes = 3
    n_control = 2
    n_modulation = 3
    modulation_names = ("nu_1", "nu_2", "nu_3")
    structural_flags = ("normalise", "dynamic_measurement_noise")

    def __init__(
        self,
        parameters: ThreeOscillatorParameters | None = None,
        *,
        normalise: bool = True,
        dynamic_measurement_noise: bool = True,
    ) -> None:
        super().__init__()
        self.parameters = (
            parameters or ThreeOscillatorParameters().with_consistent_frequency()
        )
        self.normalise = bool(normalise)
        self.dynamic_measurement_noise = bool(dynamic_measurement_noise)
        self._build()

    def _build(self) -> None:
        Ome_0 = cas.SX.sym("Ome_0")
        c = cas.SX.sym("c", 3)
        m = cas.SX.sym("m", 3)
        gam = cas.SX.sym("gam", 3)
        g = cas.SX.sym("g", 3)
        C_mV = cas.SX.sym("C_mV", 3)
        C_NV = cas.SX.sym("C_NV", 6)      # (3, 2), row-major as in to_vector
        Sff = cas.SX.sym("Sff", 3)
        Snn = cas.SX.sym("Snn", 3)

        nu = cas.SX.sym("nu", 3)

        self.physical_sym = cas.vertcat(Ome_0, c, m, gam, g, C_mV, C_NV, Sff, Snn)
        self.modulation_sym = nu

        # -- Hamiltonian and dissipative structure -------------------------- #
        stiffness = cas.SX.zeros(3, 3)
        for k in range(3):
            stiffness[k, k] = c[k] * (1 + nu[k])
        # g_ij (x_i - x_j)^2 / 2 adds +g to both diagonals and -g off-diagonal
        for index, (i, j) in enumerate(ThreeOscillatorParameters.PAIRS):
            stiffness[i, i] += g[index]
            stiffness[j, j] += g[index]
            stiffness[i, j] -= g[index]
            stiffness[j, i] -= g[index]

        A = cas.SX.zeros(6, 6)
        A[0:3, 3:6] = cas.inv(cas.diag(m))
        A[3:6, 0:3] = -stiffness
        A[3:6, 3:6] = -cas.diag(gam)

        # -- actuation: two channels, each pushing on all three -------------- #
        B = cas.SX.zeros(6, 2)
        for k in range(3):
            B[3 + k, 0] = C_NV[2 * k]
            B[3 + k, 1] = C_NV[2 * k + 1]

        # -- measurement: every position, independently ---------------------- #
        C = cas.SX.zeros(3, 6)
        for k in range(3):
            C[k, k] = C_mV[k]

        # -- noise: force noise on the momentum rows ------------------------- #
        S_th = self.parameters.S_th
        G = cas.SX.zeros(6, 3)
        R = cas.SX.zeros(3, 3)
        for k in range(3):
            if self.dynamic_measurement_noise:
                R[k, k] = Snn[k] / (1 + nu[k])
                G[3 + k, k] = cas.sqrt(Sff[k] * (1 + nu[k] + 0.5 * S_th[k]))
            else:
                R[k, k] = Snn[k]
                G[3 + k, k] = cas.sqrt(Sff[k] * (1 + S_th[k]))

        if self.normalise:
            A, B, C, G, R = self._normalise(A, B, C, G, R, Ome_0, m)

        self.A_sym, self.B_sym, self.C_sym, self.G_sym, self.R_sym = A, B, C, G, R

    def _normalise(self, A, B, C, G, R, Ome_0, m):
        """Zero-point scaling of the quadratures plus time rescaling by ``Ome_0``.

        Identical in form to the two-mode case, with
        ``Lambda = diag(sqrt(hbar/(Ome_0 m)), sqrt(hbar Ome_0 m))`` over three
        modes.

        The readout is *whitened* rather than rescaled: ``sqrt(R^-1)`` is folded
        into ``C``, so ``C -> sqrt(R^-1) C Lambda / sqrt(Ome_0)`` and ``R -> 1``.
        The innovation is then measured in units of its own noise, and nothing
        downstream inverts an ``R`` that spans orders of magnitude.  Only
        ``C^T R^-1 C`` enters the dynamics and it is untouched.
        """
        hbar = self.parameters.hbar

        Lambda = cas.SX.zeros(6, 6)
        for k in range(3):
            Lambda[k, k] = cas.sqrt(hbar / (Ome_0 * m[k]))
            Lambda[3 + k, 3 + k] = cas.sqrt(hbar * Ome_0 * m[k])
        Lambda_inv = cas.inv(Lambda)

        A_z = cas.simplify(Lambda_inv @ A @ Lambda / Ome_0)
        B_z = cas.simplify(Lambda_inv @ B / Ome_0)
        G_z = cas.simplify(Lambda_inv @ G / cas.sqrt(Ome_0))

        C_z = cas.simplify(C @ Lambda / cas.sqrt(Ome_0))
        # R is diagonal by construction -- one detector per oscillator -- so
        # whitening it is a row scaling, not a matrix square root.
        whitening = cas.SX.zeros(3, 3)
        for k in range(3):
            whitening[k, k] = 1 / cas.sqrt(R[k, k])
        C_z = cas.simplify(whitening @ C_z)
        R_z = cas.DM.eye(3)

        return A_z, B_z, C_z, G_z, R_z

    def physical_values(self) -> np.ndarray:
        return self.parameters.to_vector()

    @property
    def vacuum_level(self) -> float:
        """``1/2`` when normalised, ``hbar/2`` otherwise."""
        return 0.5 if self.normalise else 0.5 * self.parameters.hbar

    def bipartition(self, mode: int = 0) -> np.ndarray:
        """Partial transpose for the ``mode | rest`` split.

        With three modes the entanglement is not a single number, so the split
        has to be named.  ``mode=0`` gives ``1|23``: oscillator 1 against the
        other two, which is the one this model is built to optimise.
        """
        return self.partial_transpose(modes=mode)
