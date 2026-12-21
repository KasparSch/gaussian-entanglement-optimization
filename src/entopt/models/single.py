"""Single continuously measured harmonic oscillator.

State ordering ``(x, v)`` -- position and *velocity*, so a force enters divided
by the mass.  (The two-oscillator model uses momentum instead; see
:mod:`entopt.models.coupled`.)
"""

from __future__ import annotations

import casadi as cas
import numpy as np

from ..parameters import SingleOscillatorParameters
from .base import GaussianModel

__all__ = ["SingleOscillator"]


class SingleOscillator(GaussianModel):
    """One oscillator whose spring constant is modulated by ``nu``.

    Parameters
    ----------
    parameters
        Physical constants.
    normalise
        Apply the coordinate scaling ``T = diag(1/C_mV, sqrt(c/m)/C_mV)``.  This
        is a numerical conditioning transform only -- unlike the two-oscillator
        normalisation it is not symplectic, so :attr:`vacuum_level` shifts
        accordingly and is reported correctly.
    dynamic_measurement_noise
        Tie the measurement rate to the modulated spring constant:
        ``R -> Snn/(1 + nu)`` and ``Sff -> Sff (1 + nu)``.  Models an optical
        spring where modulating the trap also modulates the read-out strength.
    """

    n_modes = 1
    n_control = 1
    n_modulation = 1
    modulation_names = ("nu",)

    structural_flags = ("normalise", "dynamic_measurement_noise")

    def __init__(
        self,
        parameters: SingleOscillatorParameters | None = None,
        *,
        normalise: bool = True,
        dynamic_measurement_noise: bool = False,
    ) -> None:
        super().__init__()
        self.parameters = parameters or SingleOscillatorParameters()
        self.normalise = bool(normalise)
        self.dynamic_measurement_noise = bool(dynamic_measurement_noise)
        self._build()

    # -- construction ------------------------------------------------------- #
    def _build(self) -> None:
        c, m, gam, C_mV, C_NV, Sff, Snn = (
            cas.SX.sym(name) for name in SingleOscillatorParameters.NAMES
        )
        nu = cas.SX.sym("nu")

        self.physical_sym = cas.vertcat(c, m, gam, C_mV, C_NV, Sff, Snn)
        self.modulation_sym = nu

        A = cas.SX.zeros(2, 2)
        A[0, 1] = 1
        A[1, 0] = -c * (1 + nu) / m
        A[1, 1] = -gam / m

        B = cas.SX.zeros(2, 1)
        B[1, 0] = C_NV / m

        C = cas.SX.zeros(1, 2)
        C[0, 0] = C_mV

        G = cas.SX.zeros(2, 1)
        R = cas.SX.zeros(1, 1)
        if self.dynamic_measurement_noise:
            R[0, 0] = Snn / (1 + nu)
            G[1, 0] = cas.sqrt(Sff * (1 + nu)) / m
        else:
            R[0, 0] = Snn
            G[1, 0] = cas.sqrt(Sff) / m

        if self.normalise:
            # Sigma -> T^-1 Sigma T^-T, hence A -> T^-1 A T, C -> C T,
            # B -> T^-1 B, G -> T^-1 G and R unchanged.
            T = cas.SX.zeros(2, 2)
            T[0, 0] = 1 / C_mV
            T[1, 1] = cas.sqrt(c / m) / C_mV
            T_inv = cas.inv(T)
            A, B, C, G = (
                cas.simplify(T_inv @ A @ T),
                cas.simplify(T_inv @ B),
                cas.simplify(C @ T),
                cas.simplify(T_inv @ G),
            )

        self.A_sym, self.B_sym, self.C_sym, self.G_sym, self.R_sym = A, B, C, G, R

    def physical_values(self) -> np.ndarray:
        return self.parameters.to_vector()

    @property
    def vacuum_level(self) -> float:
        """Vacuum symplectic eigenvalue in the model's working coordinates.

        The normalisation ``T`` scales the symplectic form by
        ``s = T_00 T_11 = sqrt(c/m) / C_mV^2``, so the vacuum sits at
        ``hbar / (2 s)`` rather than at ``hbar / 2``.
        """
        p = self.parameters
        if not self.normalise:
            return 0.5 * p.hbar
        scale = np.sqrt(p.c / p.m) / p.C_mV**2
        return 0.5 * p.hbar / scale
