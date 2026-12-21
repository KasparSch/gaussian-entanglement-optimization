"""A star of continuously measured oscillators: one centre, ``n-1`` leaves.

The three-mode chain generalised to any size, and the topology worth going to
four and five modes for. Every leaf is sprung to the centre with the *same*
coupling and to nothing else, only the trap stiffnesses are modulated, and every
position is measured.

The symmetry that defines a star is also what makes it hard. Permuting the
leaves is an exact symmetry, so the modes in which leaves move against one
another while the centre stays still are ``n-2``-fold degenerate:

=========  ==========================  =====================
``n``      normal-mode frequencies     degenerate multiplicity
=========  ==========================  =====================
3          ``1, 1.072, 1.204``         none
4          ``1, 1.072, 1.072, 1.265``  2
5          ``1, 1.072x3, 1.323``       3
=========  ==========================  =====================

A repeated eigenvalue of multiplicity ``m`` cannot be controlled by fewer than
``m`` inputs -- that is the rank form of the PBH test, not a matter of aiming
them well -- so the actuator count has to grow with the star. See
:func:`entopt.parameters.default_star_actuation`.
"""

from __future__ import annotations

import casadi as cas
import numpy as np

from ..parameters import StarOscillatorParameters
from .base import GaussianModel

__all__ = ["CoupledOscillatorStar"]


class CoupledOscillatorStar(GaussianModel):
    """``n`` coupled oscillators in a star, stiffness-modulated, with feedback.

    Parameters
    ----------
    normalise
        Rescale quadratures by their zero-point amplitudes and time by
        ``Ome_0``, which moves the vacuum to ``1/2``.  Leave it on: without it
        ``A`` is badly enough scaled that no explicit integrator can follow it.
    dynamic_measurement_noise
        Tie the read-out strength to the modulation, as in the smaller models:
        ``R_kk -> Snn_k/(1 + nu_k)`` and the back-action to ``Sff_k (1 + nu_k)``.
    """

    n_coupling_modulation = 0    # traps only; a star has no coupling drive
    structural_flags = ("normalise", "dynamic_measurement_noise")

    def __init__(
        self,
        parameters: StarOscillatorParameters | None = None,
        *,
        normalise: bool = True,
        dynamic_measurement_noise: bool = True,
    ) -> None:
        super().__init__()
        self.parameters = (
            parameters or StarOscillatorParameters().with_consistent_frequency()
        )
        self.n_modes = self.parameters.n_modes
        self.n_control = self.parameters.n_control
        self.n_modulation = self.parameters.n_modes
        self.modulation_names = tuple(
            f"nu_{k + 1}" for k in range(self.parameters.n_modes)
        )
        self.normalise = bool(normalise)
        self.dynamic_measurement_noise = bool(dynamic_measurement_noise)
        self._build()

    def _build(self) -> None:
        n = self.parameters.n_modes
        n_control = self.parameters.n_control

        Ome_0 = cas.SX.sym("Ome_0")
        c = cas.SX.sym("c", n)
        m = cas.SX.sym("m", n)
        gam = cas.SX.sym("gam", n)
        g = cas.SX.sym("g")
        C_mV = cas.SX.sym("C_mV", n)
        C_NV = cas.SX.sym("C_NV", n * n_control)    # row-major, as in to_vector
        Sff = cas.SX.sym("Sff", n)
        Snn = cas.SX.sym("Snn", n)
        nu = cas.SX.sym("nu", n)

        self.physical_sym = cas.vertcat(
            Ome_0, c, m, gam, g, C_mV, C_NV, Sff, Snn
        )
        self.modulation_sym = nu

        # -- stiffness: traps plus one spring from each leaf to the centre --- #
        stiffness = cas.SX.zeros(n, n)
        for k in range(n):
            stiffness[k, k] = c[k] * (1 + nu[k])
        for i, j in self.parameters.pairs:
            stiffness[i, i] += g
            stiffness[j, j] += g
            stiffness[i, j] -= g
            stiffness[j, i] -= g

        A = cas.SX.zeros(2 * n, 2 * n)
        A[0:n, n : 2 * n] = cas.inv(cas.diag(m))
        A[n : 2 * n, 0:n] = -stiffness
        A[n : 2 * n, n : 2 * n] = -cas.diag(gam)

        # -- actuation: every channel pushes on every oscillator ------------- #
        B = cas.SX.zeros(2 * n, n_control)
        for k in range(n):
            for j in range(n_control):
                B[n + k, j] = C_NV[k * n_control + j]

        # -- measurement: every position, independently ---------------------- #
        C = cas.SX.zeros(n, 2 * n)
        for k in range(n):
            C[k, k] = C_mV[k]

        # -- noise: force noise on the momentum rows ------------------------- #
        S_th = self.parameters.S_th
        G = cas.SX.zeros(2 * n, n)
        R = cas.SX.zeros(n, n)
        for k in range(n):
            if self.dynamic_measurement_noise:
                R[k, k] = Snn[k] / (1 + nu[k])
                G[n + k, k] = cas.sqrt(Sff[k] * (1 + nu[k] + 0.5 * S_th[k]))
            else:
                R[k, k] = Snn[k]
                G[n + k, k] = cas.sqrt(Sff[k] * (1 + S_th[k]))

        if self.normalise:
            A, B, C, G, R = self._normalise(A, B, C, G, R, Ome_0, m)

        self.A_sym, self.B_sym, self.C_sym, self.G_sym, self.R_sym = A, B, C, G, R

    def _normalise(self, A, B, C, G, R, Ome_0, m):
        """Zero-point scaling of the quadratures plus time rescaling by ``Ome_0``.

        ``Lambda = diag(sqrt(hbar/(Ome_0 m)), sqrt(hbar Ome_0 m))`` over ``n``
        modes, exactly as in the two- and three-mode models.

        The readout is *whitened* rather than rescaled: ``sqrt(R^-1)`` is folded
        into ``C``, so ``C -> sqrt(R^-1) C Lambda / sqrt(Ome_0)`` and ``R -> 1``.
        The innovation is then measured in units of its own noise, and nothing
        downstream inverts an ``R`` that spans orders of magnitude.  Only
        ``C^T R^-1 C`` enters the dynamics and it is untouched.
        """
        n = self.parameters.n_modes
        hbar = self.parameters.hbar

        Lambda = cas.SX.zeros(2 * n, 2 * n)
        for k in range(n):
            Lambda[k, k] = cas.sqrt(hbar / (Ome_0 * m[k]))
            Lambda[n + k, n + k] = cas.sqrt(hbar * Ome_0 * m[k])
        Lambda_inv = cas.inv(Lambda)

        A_z = cas.simplify(Lambda_inv @ A @ Lambda / Ome_0)
        B_z = cas.simplify(Lambda_inv @ B / Ome_0)
        G_z = cas.simplify(Lambda_inv @ G / cas.sqrt(Ome_0))

        C_z = cas.simplify(C @ Lambda / cas.sqrt(Ome_0))
        # R is diagonal by construction -- one detector per oscillator -- so
        # whitening it is a row scaling, not a matrix square root.
        whitening = cas.SX.zeros(n, n)
        for k in range(n):
            whitening[k, k] = 1 / cas.sqrt(R[k, k])
        C_z = cas.simplify(whitening @ C_z)
        R_z = cas.DM.eye(n)

        return A_z, B_z, C_z, G_z, R_z

    def physical_values(self) -> np.ndarray:
        return self.parameters.to_vector()

    @property
    def vacuum_level(self) -> float:
        """``1/2`` when normalised, ``hbar/2`` otherwise."""
        return 0.5 if self.normalise else 0.5 * self.parameters.hbar

    def bipartition(self, mode: int | None = None) -> np.ndarray:
        """Partial transpose for the ``mode | rest`` split.

        Defaults to the **centre against all the leaves**, which is the split a
        star makes interesting: the centre is the only oscillator every other one
        talks to, so its entanglement with the rest is where the topology shows.
        Pass a leaf index for a ``leaf | rest`` split instead.
        """
        mode = self.parameters.centre if mode is None else mode
        return self.partial_transpose(modes=mode)

    def degenerate_multiplicity(self) -> int:
        """How many normal modes share the leaf-antisymmetric frequency.

        ``n - 2`` for a symmetric star, and the minimum number of independent
        actuators the system needs: fewer cannot control a degenerate subspace,
        however they are aimed.
        """
        frequencies = np.sort(self.parameters.eigenfrequencies)
        counts = {}
        for value in np.round(frequencies, 9):
            counts[value] = counts.get(value, 0) + 1
        return max(counts.values())