"""Physical parameter sets for the oscillator models.

The original code hid these behind ``caluclate_coupled_dynamic_parameters_from_physical(param_set=N)``,
where ``N`` was an integer with no meaning outside the author's head, several
values were dead code, and an unknown ``N`` fell through to an ``UnboundLocalError``.
Here each parameter set is a named, documented, validated dataclass, and the
derived quantities (normalisation frequency, back-action / imprecision spectra)
are computed by functions you can call and test on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

__all__ = [
    "SingleOscillatorParameters",
    "CoupledOscillatorParameters",
    "coupled_natural_frequency",
    "PRESETS",
    "load_preset",
    "available_presets",
]


def _as_pair(value, name: str) -> np.ndarray:
    """Coerce a scalar or length-2 sequence to a ``(2,)`` float array."""
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        arr = np.repeat(arr, 2)
    if arr.shape != (2,):
        raise ValueError(f"{name} must be a scalar or a length-2 sequence, got {value!r}")
    return arr


# --------------------------------------------------------------------------- #
# single oscillator
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SingleOscillatorParameters:
    """One continuously measured, feedback-controlled harmonic oscillator.

    Attributes
    ----------
    c
        Spring constant.
    m
        Mass.
    gam
        Velocity damping coefficient.
    C_mV
        Measurement transduction, position -> detector output.
    C_NV
        Actuation transduction, control signal -> force.
    Sff
        Force-noise power spectral density (back-action + thermal).
    Snn
        Detector imprecision power spectral density.
    hbar
        Reduced Planck constant in the unit system the other entries use.
        Keep at ``1.0`` for dimensionless work.
    """

    c: float = 1.0
    m: float = 1.0
    gam: float = 1e-9
    C_mV: float = 1.0
    C_NV: float = 1.0
    Sff: float = 0.1
    Snn: float = 2.5
    hbar: float = 1.0

    def __post_init__(self) -> None:
        for name in ("c", "m", "Sff", "Snn", "hbar"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.gam < 0:
            raise ValueError(f"gam must be non-negative, got {self.gam}")

    @property
    def natural_frequency(self) -> float:
        """``sqrt(c/m)``."""
        return float(np.sqrt(self.c / self.m))

    @property
    def measurement_efficiency(self) -> float:
        """Quantum efficiency of the detector, ``hbar^2 C_mV^2 / (4 Sff Snn)``.

        Imprecision and back-action obey ``Sff Snn >= hbar^2 C_mV^2 / 4``, so
        this is at most ``1``; equality is a quantum-limited measurement, which
        keeps the conditional state pure.  See
        :func:`entopt.verification.check_normalisation`.
        """
        return float(self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff * self.Snn))

    def ideal_limit(self) -> "SingleOscillatorParameters":
        """Copy with every non-unitary channel switched off.

        Damping to zero and the detector to the quantum limit, so the only
        remaining dynamics are Hamiltonian evolution and efficient measurement --
        both of which preserve purity.
        """
        return replace(
            self, gam=0.0, Snn=float(self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff))
        )

    def to_vector(self) -> np.ndarray:
        """Numeric parameter vector in the model's symbolic ordering."""
        return np.array(
            [self.c, self.m, self.gam, self.C_mV, self.C_NV, self.Sff, self.Snn], dtype=float
        )

    #: Names in ``to_vector`` order, for error messages and debugging.
    NAMES = ("c", "m", "gam", "C_mV", "C_NV", "Sff", "Snn")


# --------------------------------------------------------------------------- #
# coupled oscillator pair
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CoupledOscillatorParameters:
    """Two spring-coupled, continuously measured oscillators.

    All per-oscillator quantities are length-2 arrays; scalars are broadcast.

    Attributes
    ----------
    Ome_0
        Frequency used to non-dimensionalise time and the quadratures.  Use
        :meth:`with_consistent_frequency` to set it to the system's own lowest
        eigenfrequency, which is what every script in this project wants.
    c, m, gam
        Spring constants, masses, damping coefficients.
    g
        Coupling spring constant between the two oscillators.
    C_mV, C_NV
        Measurement and actuation transduction coefficients.
    Sff
        Back-action force-noise spectral density per oscillator.
    Snn
        Detector imprecision spectral density per oscillator.
    S_th
        Thermal force-noise contribution, expressed as a *ratio* to ``Sff``
        (the original code's ``thermal_noise``).  Enters the noise input matrix
        as ``sqrt(Sff * (1 + nu + S_th))`` in the dynamic-measurement-noise
        model and as ``sqrt(Sff * (1 + S_th))`` otherwise.  Ignored, and
        derived instead, when ``temperature`` is set.
    temperature
        Bath temperature.  When set, the thermal force noise follows from the
        fluctuation-dissipation theorem in the high-temperature limit,
        ``S_th,i * Sff_i = 2 m_i k_B temperature gam_i``, so it scales with the
        mass and is recomputed by every copy (e.g. :meth:`with_mass_ratio`).
        ``None`` (default) keeps ``S_th`` as given.  Requires ``gam`` to be the
        damping *rate* and all quantities in the units of ``boltzmann``.
    boltzmann
        Boltzmann's constant in the unit system of the other entries (SI by
        default); only used with ``temperature``.
    hbar
        Reduced Planck constant in the unit system of the other entries.
    label
        Free-form provenance note; carried along so saved results say where the
        numbers came from.
    """

    Ome_0: float = 1.0
    c: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0]))
    m: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0]))
    gam: np.ndarray = field(default_factory=lambda: np.array([1e-9, 1e-9]))
    g: float = 0.15
    C_mV: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0]))
    C_NV: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0]))
    Sff: np.ndarray = field(default_factory=lambda: np.array([0.1, 0.1]))
    Snn: np.ndarray = field(default_factory=lambda: np.array([2.5, 2.5]))
    S_th: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    hbar: float = 1.0
    label: str = "custom"
    temperature: float | None = None
    boltzmann: float = 1.380649e-23

    def __post_init__(self) -> None:
        for name in ("c", "m", "gam", "C_mV", "C_NV", "Sff", "Snn", "S_th"):
            object.__setattr__(self, name, _as_pair(getattr(self, name), name))
        if self.temperature is not None:
            if self.temperature < 0:
                raise ValueError(f"temperature must be non-negative, got {self.temperature}")
            # fluctuation-dissipation theorem, high-temperature limit:
            # S_th,i = 2 m_i k_B T gam_i, stored as a ratio to the back-action Sff_i
            thermal_psd = 2.0 * self.m * self.boltzmann * self.temperature * self.gam
            object.__setattr__(self, "S_th", thermal_psd / self.Sff)
        if np.any(self.m <= 0):
            raise ValueError(f"masses must be positive, got {self.m}")
        if np.any(self.c <= 0):
            raise ValueError(f"spring constants must be positive, got {self.c}")
        if np.any(self.gam < 0):
            raise ValueError(f"damping must be non-negative, got {self.gam}")
        if np.any(self.Sff <= 0) or np.any(self.Snn <= 0):
            raise ValueError("noise spectral densities must be positive")
        if np.any(self.S_th < 0):
            raise ValueError(f"thermal noise ratio must be non-negative, got {self.S_th}")
        if self.hbar <= 0:
            raise ValueError(f"hbar must be positive, got {self.hbar}")
        if self.Ome_0 <= 0:
            raise ValueError(f"Ome_0 must be positive, got {self.Ome_0}")

    # -- derived quantities ------------------------------------------------- #
    @property
    def eigenfrequencies(self) -> np.ndarray:
        """The two normal-mode frequencies, ascending."""
        return coupled_natural_frequency(
            self.c, self.m, self.gam, self.g, return_all=True
        )

    def with_consistent_frequency(self) -> "CoupledOscillatorParameters":
        """Copy with ``Ome_0`` set to the lowest normal-mode frequency.

        This is the normalisation the models assume.  Doing it as an explicit
        method (rather than silently inside a parameter factory, as the original
        code did) means a parameter set carries a frequency you can inspect and
        that survives being written to disk.
        """
        return replace(self, Ome_0=float(np.min(self.eigenfrequencies)))

    @property
    def measurement_efficiency(self) -> np.ndarray:
        """Per-oscillator quantum efficiency, ``hbar^2 C_mV^2 / (4 Sff Snn)``.

        Imprecision and back-action obey ``Sff Snn >= hbar^2 C_mV^2 / 4``, so
        this is at most ``1``.  At ``1`` the measurement is quantum limited: it
        extracts exactly as much information as its back-action injects, and the
        conditional state of an undamped, unheated oscillator stays pure.
        """
        return np.asarray(
            self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff * self.Snn), dtype=float
        )

    def ideal_limit(self, *, decouple: bool = True) -> "CoupledOscillatorParameters":
        """Copy with every non-unitary and every entangling channel switched off.

        Damping to zero, thermal noise to zero, the detectors to the quantum
        limit, and -- with ``decouple`` -- the spring coupling to zero.  What
        survives is Hamiltonian evolution plus efficient measurement, neither of
        which can make a pure state mixed, so each oscillator must stay exactly
        at the vacuum symplectic eigenvalue for *any* modulation.  That is a
        sharp test of the normalisation: see
        :func:`entopt.verification.check_normalisation`.

        The coupling is removed because an entangling interaction leaves the
        *joint* state pure while making each oscillator's reduced state mixed --
        true physics, but it would mask the scaling error the check is looking
        for.
        """
        ideal = replace(
            self,
            gam=np.zeros(2),
            g=0.0 if decouple else self.g,
            S_th=np.zeros(2),
            temperature=None,
            Snn=np.asarray(self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff), dtype=float),
            label=f"{self.label} (ideal limit)",
        )
        return ideal.with_consistent_frequency()

    def with_mass_ratio(self, ratio: float) -> "CoupledOscillatorParameters":
        """Copy with ``m2 = ratio * m1`` and ``Ome_0`` recomputed.

        Replaces the in-place mutation of a CasADi parameter vector that the
        mass-imbalance sweep used to do.
        """
        if ratio <= 0:
            raise ValueError(f"mass ratio must be positive, got {ratio}")
        masses = np.array([self.m[0], ratio * self.m[0]])
        return replace(self, m=masses).with_consistent_frequency()

    def to_vector(self) -> np.ndarray:
        """Numeric parameter vector in the model's symbolic ordering."""
        return np.concatenate(
            [
                [self.Ome_0],
                self.c,
                self.m,
                self.gam,
                [self.g],
                self.C_mV,
                self.C_NV,
                self.Sff,
                self.Snn,
                self.S_th,
            ]
        )

    #: Names matching ``to_vector`` entry-by-entry.
    NAMES = (
        "Ome_0",
        "c_1", "c_2",
        "m_1", "m_2",
        "gam_1", "gam_2",
        "g",
        "C_mV_1", "C_mV_2",
        "C_NV_1", "C_NV_2",
        "Sff_1", "Sff_2",
        "Snn_1", "Snn_2",
        "S_th_1", "S_th_2",
    )

    def describe(self) -> str:
        """Multi-line human-readable summary, for logging alongside results."""
        lines = [f"CoupledOscillatorParameters({self.label!r})"]
        for name, value in zip(self.NAMES, self.to_vector()):
            lines.append(f"  {name:<8} = {value:.6g}")
        if self.temperature is not None:
            lines.append(f"  temperature = {self.temperature:.6g}  (S_th from 2 m k_B T gam)")
        lines.append(f"  hbar     = {self.hbar:.6g}")
        lines.append(f"  eigenfreqs = {np.array2string(self.eigenfrequencies, precision=6)}")
        return "\n".join(lines)


def coupled_natural_frequency(
    c, m, gam, g, *, return_all: bool = False
) -> float | np.ndarray:
    """Normal-mode frequencies of the coupled pair.

    Builds the same dynamic matrix the model uses,

    ``A = [[0, M^-1], [-(C + G), -Gamma]]``  with ``G = g [[1, -1], [-1, 1]]``

    and returns the magnitudes of the imaginary parts of its eigenvalues.

    Parameters
    ----------
    return_all
        ``True`` returns both distinct frequencies ascending; ``False`` (default)
        returns only the lowest, which is the normalisation frequency.
    """
    c = _as_pair(c, "c")
    m = _as_pair(m, "m")
    gam = _as_pair(gam, "gam")
    g = float(np.asarray(g).reshape(()))

    stiffness = np.diag(c)
    coupling = g * np.array([[1.0, -1.0], [-1.0, 1.0]])

    A = np.block(
        [
            [np.zeros((2, 2)), np.linalg.inv(np.diag(m))],
            [-(stiffness + coupling), -np.diag(gam)],
        ]
    )
    frequencies = np.unique(np.round(np.abs(np.imag(np.linalg.eigvals(A))), 12))
    frequencies = frequencies[frequencies > 0]
    if frequencies.size == 0:
        raise ValueError("the coupled system has no oscillatory modes")
    return frequencies if return_all else float(frequencies.min())


# --------------------------------------------------------------------------- #
# named presets
# --------------------------------------------------------------------------- #
def _preset_paper() -> CoupledOscillatorParameters:
    """Dimensionless parameter set of the paper (formerly ``param_set=1``).

    Fixes two problems with the original: the docstring advertised ``m = [1, 0.9]``
    while the code used ``[1.0, 0.94]``, and the thermal-noise ratio was divided
    by the masses here but not in the other parameter set.  The ratio is
    dimensionless, so it is not divided by anything.

    Regime
    ------
    ``Gamma_ba / Ome_0 = 0.05``, ``Gamma_th / Gamma_ba = 0.05``,
    ``g / Ome_0 = 0.15``, ``eta_1 = eta_2 = 0.35``, ``gam / Ome_0 = 1e-9``.
    """
    eta = 0.35
    gamma_ba = 0.05
    return CoupledOscillatorParameters(
        Ome_0=1.0,
        c=[1.0, 1.0],
        m=[1.0, 0.94],
        gam=[1e-9, 1e-9],
        g=0.15,
        C_mV=[1.0, 1.0],
        C_NV=[1.25, -0.75],
        Sff=[2 * gamma_ba, 2 * gamma_ba],
        Snn=[1.0 / (8 * gamma_ba * eta), 1.0 / (8 * gamma_ba * eta)],
        S_th=[0.05, 0.05],
        hbar=1.0,
        label="paper",
    ).with_consistent_frequency()


def _preset_ground_state_cooling() -> CoupledOscillatorParameters:
    """SI parameter set from the ground-state-cooling reference (``param_set=2``).

    This is the set every optimisation script in the project actually ran with.
    The dead ``Gamma_ba`` / duplicated ``eta`` assignments of the original are
    dropped.

    Thermal noise follows the fluctuation-dissipation theorem,
    ``S_th,i = 2 m_i k_B Theta gam_i`` at ``Theta = 295 K`` with the damping
    rate ``gam_i = 2 pi x 4.8e-7 Hz`` of both particles, so it scales with the
    mass: ``S_th,1 / Sff = 0.05`` for ``m_1`` and ``0.05 m_2/m_1`` for particle 2.
    (Earlier runs used a fixed ratio ``0.05`` for both particles, independent of
    the mass.)  The back-action ``Sff`` is kept equal for both particles.
    """
    kappa = 1.0  # relative measurement strength
    eta = 0.35  # 0.35 detection efficiency
    S_f_ba = 1.37e-41 * kappa  # back-action force noise [N^2/Hz]
    S_imp = 2.12e-28 / kappa  # imprecision [m^2/Hz]
    mass_ratio = 0.75
    damping_rate = 2 * np.pi * 4.8e-7  # oscillator-bath coupling rate [1/s]

    return CoupledOscillatorParameters(
        Ome_0=1.0,
        c=[1.2e-6, 1.2e-6],
        m=[2.8e-17, 2.8e-17 * mass_ratio],
        gam=[damping_rate, damping_rate],
        g=0.15 * 1.2e-6,
        C_mV=[1, 1],
        C_NV=[1.25e-17, -0.75e-17],
        Sff=[S_f_ba, S_f_ba],
        Snn=[S_imp / eta, S_imp / eta],
        hbar=1.05e-34,
        label="ground_state_cooling",
        temperature=295.0,
    ).with_consistent_frequency()


def _preset_symmetric_test() -> CoupledOscillatorParameters:
    """Symmetric dimensionless test set (formerly ``param_set=3``).

    Equal masses and equal spring constants; useful as a sanity case because the
    two normal modes are then exactly ``sqrt(c/m)`` and ``sqrt((c + 2g)/m)``.
    """
    eta = 0.5
    gamma_ba = 0.05
    return CoupledOscillatorParameters(
        Ome_0=1.0,
        c=[1.0, 1.0],
        m=[1.0, 1.0],
        gam=[1e-9, 1e-9],
        g=0.16,
        C_mV=[np.sqrt(4 * gamma_ba * eta), np.sqrt(4 * gamma_ba * eta)],
        C_NV=[1.0, 0.5],
        Sff=[2 * gamma_ba, 2 * gamma_ba],
        Snn=[0.5, 0.5],
        S_th=[0.05, 0.05],
        hbar=1.0,
        label="symmetric_test",
    ).with_consistent_frequency()


#: Registry of named parameter sets.  Values are zero-argument factories so that
#: every caller gets an independent, freshly validated object.
PRESETS: dict[str, Callable[[], CoupledOscillatorParameters]] = {
    "paper": _preset_paper,
    "ground_state_cooling": _preset_ground_state_cooling,
    "symmetric_test": _preset_symmetric_test,
}


def available_presets() -> list[str]:
    """Names accepted by :func:`load_preset`."""
    return sorted(PRESETS)


def load_preset(name: str) -> CoupledOscillatorParameters:
    """Look up a named parameter set.

    Raises a helpful ``KeyError`` for unknown names instead of the original's
    ``UnboundLocalError``.
    """
    try:
        return PRESETS[name]()
    except KeyError:
        raise KeyError(
            f"unknown parameter preset {name!r}; available: {', '.join(available_presets())}"
        ) from None


# --------------------------------------------------------------------------- #
# three coupled oscillators
# --------------------------------------------------------------------------- #
def _as_triple(value, name: str) -> np.ndarray:
    array = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    if array.size == 1:
        array = np.repeat(array, 3)
    if array.size != 3:
        raise ValueError(f"{name} must be a scalar or have 3 entries, got {array.size}")
    return array


@dataclass(frozen=True)
class ThreeOscillatorParameters:
    """Three spring-coupled, continuously measured oscillators.

    The generalisation of :class:`CoupledOscillatorParameters` to the smallest
    system with a non-trivial entanglement *structure*: with three modes there is
    no single "the" entanglement, only a choice of bipartition, and the
    interesting one here is one particle against the other two.

    Per-oscillator quantities are length-3 arrays; scalars are broadcast.

    Attributes
    ----------
    g
        Pair couplings ``(g_12, g_23, g_13)``.  A chain is
        ``(g, g, 0)`` -- the default -- and a triangle is ``(g, g, g)``.  Each
        entry is the spring constant of the potential
        ``g_ij (x_i - x_j)^2 / 2``, so it adds ``+g_ij`` to both diagonal
        stiffnesses and ``-g_ij`` off-diagonal.
    C_NV
        Actuation transduction, shape ``(3, 2)``: **two** independent feedback
        channels, each pushing on all three oscillators with its own pattern.

        Independence of the two columns is necessary but not sufficient.  Two
        channels cannot span a three-dimensional force space, so what matters is
        *which* two-dimensional subspace they span: if it is the span of two
        normal modes, the third is orthogonal to both and uncontrollable.  The
        symmetric chain makes that trap easy to fall into -- its modes are
        ``(1,1,1)``, ``(1,0,-1)`` and ``(1,-2,1)``, so the natural-looking
        "common mode and gradient" choice gives a controllability margin of
        *exactly zero*, as does ``(1,0.5,0)`` with ``(0,0.5,1)``, which spans the
        same plane.  The default below is deliberately not aligned with any mode
        and reaches all three; check
        :meth:`~entopt.models.base.GaussianModel.controllability_margin` after
        changing it.
    """

    Ome_0: float = 1.0
    c: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    m: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    gam: np.ndarray = field(default_factory=lambda: np.array([1e-9, 1e-9, 1e-9]))
    g: np.ndarray = field(default_factory=lambda: np.array([0.15, 0.15, 0.0]))
    C_mV: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    C_NV: np.ndarray = field(
        default_factory=lambda: np.array([[1.0, 0.25], [0.5, 1.0], [0.25, 0.5]])
    )
    Sff: np.ndarray = field(default_factory=lambda: np.array([0.1, 0.1, 0.1]))
    Snn: np.ndarray = field(default_factory=lambda: np.array([2.5, 2.5, 2.5]))
    S_th: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hbar: float = 1.0
    label: str = "custom"

    def __post_init__(self) -> None:
        for name in ("c", "m", "gam", "C_mV", "Sff", "Snn", "S_th", "g"):
            object.__setattr__(self, name, _as_triple(getattr(self, name), name))
        object.__setattr__(self, "C_NV", np.asarray(self.C_NV, dtype=float))
        if self.C_NV.shape != (3, 2):
            raise ValueError(f"C_NV must have shape (3, 2), got {self.C_NV.shape}")
        if np.linalg.matrix_rank(self.C_NV) < 2:
            raise ValueError(
                "the two feedback channels must be independent; the columns of "
                f"C_NV are proportional:\n{self.C_NV}"
            )
        if np.any(self.m <= 0):
            raise ValueError(f"masses must be positive, got {self.m}")
        if np.any(self.c <= 0):
            raise ValueError(f"spring constants must be positive, got {self.c}")
        if np.any(self.gam < 0):
            raise ValueError(f"damping must be non-negative, got {self.gam}")
        if np.any(self.g < 0):
            raise ValueError(f"couplings must be non-negative, got {self.g}")
        if np.any(self.Sff <= 0) or np.any(self.Snn <= 0):
            raise ValueError("noise spectral densities must be positive")
        if np.any(self.S_th < 0):
            raise ValueError(f"thermal noise ratio must be non-negative, got {self.S_th}")
        if self.hbar <= 0 or self.Ome_0 <= 0:
            raise ValueError("hbar and Ome_0 must be positive")

    #: Which oscillator pair each entry of ``g`` couples.
    PAIRS = ((0, 1), (1, 2), (0, 2))

    def stiffness_matrix(self, modulation=None) -> np.ndarray:
        """``diag(c(1+nu)) + coupling``, the potential's Hessian."""
        nu = np.zeros(3) if modulation is None else _as_triple(modulation, "modulation")
        matrix = np.diag(self.c * (1.0 + nu))
        for coupling, (i, j) in zip(self.g, self.PAIRS):
            matrix[i, i] += coupling
            matrix[j, j] += coupling
            matrix[i, j] -= coupling
            matrix[j, i] -= coupling
        return matrix

    @property
    def eigenfrequencies(self) -> np.ndarray:
        """The three normal-mode frequencies, ascending."""
        dynamic = np.linalg.inv(np.diag(self.m)) @ self.stiffness_matrix()
        return np.sqrt(np.sort(np.abs(np.linalg.eigvals(dynamic))))

    @property
    def measurement_efficiency(self) -> np.ndarray:
        """Per-oscillator quantum efficiency; see the two-mode class."""
        return np.asarray(
            self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff * self.Snn), dtype=float
        )

    def with_consistent_frequency(self) -> "ThreeOscillatorParameters":
        """Copy with ``Ome_0`` set to the lowest normal-mode frequency."""
        return replace(self, Ome_0=float(np.min(self.eigenfrequencies)))

    def ideal_limit(self, *, decouple: bool = True) -> "ThreeOscillatorParameters":
        """Copy with every non-unitary and entangling channel switched off."""
        return replace(
            self,
            gam=np.zeros(3),
            g=np.zeros(3) if decouple else self.g,
            S_th=np.zeros(3),
            Snn=np.asarray(self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff), dtype=float),
            label=f"{self.label} (ideal limit)",
        ).with_consistent_frequency()

    def to_vector(self) -> np.ndarray:
        """Numeric parameter vector in the model's symbolic ordering."""
        return np.concatenate(
            [
                [self.Ome_0], self.c, self.m, self.gam, self.g,
                self.C_mV, self.C_NV.reshape(-1), self.Sff, self.Snn,
            ]
        )

    #: Names matching ``to_vector`` entry-by-entry.
    NAMES = (
        "Ome_0",
        "c_1", "c_2", "c_3",
        "m_1", "m_2", "m_3",
        "gam_1", "gam_2", "gam_3",
        "g_12", "g_23", "g_13",
        "C_mV_1", "C_mV_2", "C_mV_3",
        "C_NV_11", "C_NV_12", "C_NV_21", "C_NV_22", "C_NV_31", "C_NV_32",
        "Sff_1", "Sff_2", "Sff_3",
        "Snn_1", "Snn_2", "Snn_3",
    )

    def describe(self) -> str:
        lines = [f"ThreeOscillatorParameters({self.label!r})"]
        for name, value in zip(self.NAMES, self.to_vector()):
            lines.append(f"  {name:<9} = {value:.6g}")
        lines.append(f"  S_th      = {np.array2string(self.S_th, precision=4)}")
        lines.append(f"  hbar      = {self.hbar:.6g}")
        lines.append(f"  eigenfreqs = {np.array2string(self.eigenfrequencies, precision=6)}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# a star of oscillators: one centre, n-1 leaves
# --------------------------------------------------------------------------- #
def default_star_actuation(
    n_modes: int, n_control: int | None = None, leak: float = 0.3
) -> np.ndarray:
    """Force patterns for a star, one channel per oscillator bar the last.

    A star with ``L = n_modes - 1`` identical leaves has an ``L - 1``-fold
    degenerate eigenvalue: the modes in which leaves move against one another
    while the centre stays put all share a frequency.  A repeated eigenvalue of
    multiplicity ``m`` cannot be controlled by fewer than ``m`` inputs -- that is
    the rank form of the PBH test, not a matter of aiming them well -- so the
    actuator count has to grow with the star.

    Measured margins for these patterns, over the shipped defaults:

    =======  ==========  ==========  ==========  ==========
    modes    2 channels  3 channels  4 channels  5 channels
    =======  ==========  ==========  ==========  ==========
    3        ``2.1e-2``  ``1.6e-1``
    4        ``4.5e-4``  ``1.6e-2``  ``1.4e-1``
    5        ``4.7e-17`` ``2.4e-4``  ``1.3e-2``  ``1.2e-1``
    =======  ==========  ==========  ==========  ==========

    ``n_modes - 1`` is therefore the default: the smallest count that clears the
    warning threshold at every size.  One fewer is either uncontrollable outright
    or so weak that the unconditional problem has no usable solution.

    Each channel pushes mainly on one oscillator and leaks onto the rest.  That
    is generic with respect to the normal modes, which matters: a channel that
    *is* a normal mode contributes nothing towards its degenerate partners, which
    is exactly how the obvious "common mode and gradient" pair makes a
    three-oscillator chain exactly uncontrollable.
    """
    n_control = max(1, n_modes - 1) if n_control is None else int(n_control)
    columns = []
    for j in range(n_control):
        weights = np.array(
            [1.0 if k == j else leak / (1.0 + abs(k - j)) for k in range(n_modes)]
        )
        columns.append(weights / np.linalg.norm(weights))
    return np.column_stack(columns)


@dataclass(frozen=True)
class StarOscillatorParameters:
    """``n_modes`` oscillators, one coupled to all the others with equal strength.

    A centre plus ``n_modes - 1`` leaves, each leaf sprung to the centre by the
    same ``g`` and to nothing else.  Only the trap stiffnesses are modulated, as
    in :class:`ThreeOscillatorParameters`; there is no coupling modulation.

    The symmetry is the point and the difficulty at once.  Permuting the leaves
    is an exact symmetry of the star, so the leaf-antisymmetric modes are
    ``n_modes - 2``-fold degenerate -- see :func:`default_star_actuation` for
    what that costs in actuators, and check
    :meth:`~entopt.models.base.GaussianModel.controllability_margin` after
    changing anything.
    """

    n_modes: int = 4
    centre: int = 0
    Ome_0: float = 1.0
    c: np.ndarray = None
    m: np.ndarray = None
    gam: np.ndarray = None
    g: float = 0.15
    C_mV: np.ndarray = None
    C_NV: np.ndarray = None
    Sff: np.ndarray = None
    Snn: np.ndarray = None
    S_th: np.ndarray = None
    hbar: float = 1.0
    label: str = "star"

    def __post_init__(self) -> None:
        n = int(self.n_modes)
        if n < 2:
            raise ValueError(f"a star needs at least two oscillators, got {n}")
        if not 0 <= int(self.centre) < n:
            raise ValueError(f"centre must index one of the {n} oscillators")
        object.__setattr__(self, "n_modes", n)
        object.__setattr__(self, "centre", int(self.centre))

        defaults = {"c": 1.0, "m": 1.0, "gam": 1e-9, "C_mV": 1.0,
                    "Sff": 0.1, "Snn": 2.5, "S_th": 0.0}
        for name, default in defaults.items():
            value = getattr(self, name)
            value = np.full(n, default) if value is None else np.asarray(value, dtype=float)
            value = np.atleast_1d(value).ravel()
            if value.size == 1:
                value = np.repeat(value, n)
            if value.shape != (n,):
                raise ValueError(f"{name} must be a scalar or have {n} entries")
            object.__setattr__(self, name, value)

        actuation = default_star_actuation(n) if self.C_NV is None else self.C_NV
        actuation = np.asarray(actuation, dtype=float)
        if actuation.ndim != 2 or actuation.shape[0] != n:
            raise ValueError(
                f"C_NV must have shape ({n}, n_control), got {actuation.shape}"
            )
        if np.linalg.matrix_rank(actuation) < actuation.shape[1]:
            raise ValueError(
                "the feedback channels must be independent; the columns of C_NV "
                f"have rank {np.linalg.matrix_rank(actuation)} of {actuation.shape[1]}"
            )
        object.__setattr__(self, "C_NV", actuation)

        if np.any(self.m <= 0) or np.any(self.c <= 0):
            raise ValueError("masses and spring constants must be positive")
        if np.any(self.gam < 0) or np.any(self.S_th < 0) or self.g < 0:
            raise ValueError("damping, thermal noise and coupling must be non-negative")
        if np.any(self.Sff <= 0) or np.any(self.Snn <= 0):
            raise ValueError("noise spectral densities must be positive")
        if self.hbar <= 0 or self.Ome_0 <= 0:
            raise ValueError("hbar and Ome_0 must be positive")

    @property
    def n_control(self) -> int:
        return int(self.C_NV.shape[1])

    @property
    def leaves(self) -> tuple:
        return tuple(k for k in range(self.n_modes) if k != self.centre)

    @property
    def pairs(self) -> tuple:
        """The springs: every leaf to the centre, and nothing else."""
        return tuple((self.centre, leaf) for leaf in self.leaves)

    def stiffness_matrix(self, modulation=None) -> np.ndarray:
        """``diag(c(1 + nu))`` plus the star's coupling."""
        nu = (
            np.zeros(self.n_modes)
            if modulation is None
            else np.asarray(modulation, dtype=float)
        )
        matrix = np.diag(self.c * (1.0 + nu))
        for i, j in self.pairs:
            matrix[i, i] += self.g
            matrix[j, j] += self.g
            matrix[i, j] -= self.g
            matrix[j, i] -= self.g
        return matrix

    @property
    def eigenfrequencies(self) -> np.ndarray:
        dynamic = np.linalg.inv(np.diag(self.m)) @ self.stiffness_matrix()
        return np.sqrt(np.sort(np.abs(np.linalg.eigvals(dynamic))))

    @property
    def measurement_efficiency(self) -> np.ndarray:
        return np.asarray(
            self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff * self.Snn), dtype=float
        )

    def with_consistent_frequency(self) -> "StarOscillatorParameters":
        return replace(self, Ome_0=float(np.min(self.eigenfrequencies)))

    def ideal_limit(self, *, decouple: bool = True) -> "StarOscillatorParameters":
        return replace(
            self,
            gam=np.zeros(self.n_modes),
            g=0.0 if decouple else self.g,
            S_th=np.zeros(self.n_modes),
            Snn=np.asarray(self.hbar**2 * self.C_mV**2 / (4.0 * self.Sff), dtype=float),
            label=f"{self.label} (ideal limit)",
        ).with_consistent_frequency()

    def to_vector(self) -> np.ndarray:
        return np.concatenate([
            [self.Ome_0], self.c, self.m, self.gam, [self.g],
            self.C_mV, self.C_NV.reshape(-1), self.Sff, self.Snn,
        ])

    @property
    def NAMES(self) -> tuple:
        n = self.n_modes
        names = ["Ome_0"]
        for prefix in ("c", "m", "gam"):
            names += [f"{prefix}_{k + 1}" for k in range(n)]
        names.append("g")
        names += [f"C_mV_{k + 1}" for k in range(n)]
        names += [
            f"C_NV_{k + 1}{j + 1}" for k in range(n) for j in range(self.n_control)
        ]
        for prefix in ("Sff", "Snn"):
            names += [f"{prefix}_{k + 1}" for k in range(n)]
        return tuple(names)

    def describe(self) -> str:
        return "\n".join([
            f"StarOscillatorParameters({self.label!r})",
            f"  {self.n_modes} oscillators: centre {self.centre + 1}, "
            f"leaves {[k + 1 for k in self.leaves]}",
            f"  n_control  = {self.n_control}",
            f"  g          = {self.g:.6g}   (equal to every leaf)",
            f"  c          = {np.array2string(self.c, precision=4)}",
            f"  m          = {np.array2string(self.m, precision=4)}",
            f"  efficiency = {np.array2string(self.measurement_efficiency, precision=4)}",
            f"  eigenfreqs = {np.array2string(self.eigenfrequencies, precision=6)}",
        ])
