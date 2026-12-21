"""Gaussian-state quantities: symplectic spectra, partial transpose, log-negativity.

Conventions used everywhere in this package
-------------------------------------------
* Quadrature ordering is ``(x_1, ..., x_n, p_1, ..., p_n)``.
* The symplectic form is ``J = [[0, I], [-I, 0]]`` (see :func:`entopt.linalg.symplectic_form`).
* The covariance matrix is the *symmetrised* second moment
  ``Sigma_ij = <{r_i, r_j}>/2 - <r_i><r_j>``, so the vacuum has
  ``Sigma = (hbar/2) I`` and every symplectic eigenvalue obeys ``nu >= hbar/2``.

The ``vacuum`` argument of :func:`logarithmic_negativity` makes that last point
explicit.  In the normalised (dimensionless) coordinates used by the optimiser
the vacuum level is ``1/2``, which is where the familiar ``-log(2*nu)`` comes
from; in SI coordinates it is ``hbar/2`` and the ``2`` would be wrong.
"""

from __future__ import annotations

import numpy as np

from .linalg import symplectic_form, unvech

__all__ = [
    "partial_transpose_matrix",
    "apply_partial_transpose",
    "symplectic_spectrum",
    "symplectic_eigenvalues",
    "smallest_symplectic_eigenvalue",
    "logarithmic_negativity",
    "logarithmic_negativity_series",
    "is_physical_state",
    "purity",
]

#: Default vacuum symplectic eigenvalue: the normalised (hbar = 1) convention.
VACUUM_NORMALISED = 0.5


# --------------------------------------------------------------------------- #
# partial transpose
# --------------------------------------------------------------------------- #
def partial_transpose_matrix(n_modes: int, modes: int | tuple[int, ...] = -1) -> np.ndarray:
    """Diagonal matrix implementing partial transposition of the given modes.

    Time reversal on a mode flips the sign of its momentum, so ``Theta`` is the
    identity with ``-1`` at position ``n_modes + k`` for every transposed mode
    ``k``.  For a two-mode system with the last mode transposed this reproduces
    the ``diag(1, 1, 1, -1)`` used throughout the original scripts.

    Parameters
    ----------
    n_modes
        Number of modes; the matrix is ``2 n_modes`` square.
    modes
        Mode index or indices to transpose.  ``-1`` (default) means the last mode.
    """
    if isinstance(modes, (int, np.integer)):
        modes = (int(modes),)
    theta = np.eye(2 * n_modes)
    for mode in modes:
        k = mode % n_modes
        theta[n_modes + k, n_modes + k] = -1.0
    return theta


def apply_partial_transpose(sigma: np.ndarray, theta: np.ndarray | None) -> np.ndarray:
    """``Theta @ Sigma @ Theta`` with ``Theta = I`` when ``theta`` is ``None``."""
    if theta is None:
        return sigma
    if sigma.ndim == 3:
        return np.einsum("ij,jkt,kl->ilt", theta, sigma, theta)
    return theta @ sigma @ theta


# --------------------------------------------------------------------------- #
# symplectic spectrum
# --------------------------------------------------------------------------- #
def _covariance_series(sigma_or_vector: np.ndarray) -> tuple[np.ndarray, bool]:
    """Normalise input to a ``(2n, 2n, n_t)`` series plus a "was it a single state" flag.

    Accepted forms, and how they are told apart:

    ==================  ==================================  ==============
    input shape         interpretation                      result
    ==================  ==================================  ==============
    ``(m,)``            one packed covariance               single
    ``(n, n)`` sym.     one covariance matrix               single
    ``(m, n_t)``        packed time series                  series
    ``(n, n, n_t)``     matrix time series                  series
    ==================  ==================================  ==============

    A square *symmetric* 2-D array is read as a single matrix.  That is the only
    ambiguous case and it is resolved in favour of the reading that a caller
    passing ``Sigma`` directly expects.
    """
    arr = np.asarray(sigma_or_vector, dtype=float)
    if arr.ndim == 1:
        return unvech(arr)[:, :, None], True
    if arr.ndim == 2:
        if arr.shape[0] == arr.shape[1] and np.allclose(arr, arr.T, atol=1e-10, rtol=0.0):
            return arr[:, :, None], True
        return unvech(arr), False
    if arr.ndim == 3:
        return arr, False
    raise ValueError(f"cannot interpret an array of shape {arr.shape} as a covariance")


def symplectic_spectrum(
    sigma_or_vector: np.ndarray,
    theta: np.ndarray | None = None,
    *,
    imag_tol: float = 1e-8,
) -> np.ndarray:
    """All ``2n`` real eigenvalues of ``i J Theta Sigma Theta``, descending.

    The eigenvalues come in ``+-nu`` pairs; :func:`symplectic_eigenvalues` returns
    just the positive half, which is normally what you want.  This function is
    kept because the original code plotted the full, descending-sorted list.

    Returns
    -------
    ``(2n, n_t)`` array, or ``(2n,)`` if a single covariance was passed.
    """
    series, is_single = _covariance_series(sigma_or_vector)
    dim, _, n_t = series.shape
    if dim % 2 != 0:
        raise ValueError(f"covariance dimension must be even, got {dim}")
    n_modes = dim // 2

    if theta is not None:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (dim, dim):
            raise ValueError(f"Theta must be {dim}x{dim}, got {theta.shape}")

    J = symplectic_form(n_modes)
    spectrum = np.zeros((dim, n_t))
    for t in range(n_t):
        transposed = apply_partial_transpose(series[:, :, t], theta)
        eigenvalues = np.linalg.eigvals(1j * J @ transposed)
        if np.max(np.abs(eigenvalues.imag)) > imag_tol * max(1.0, np.max(np.abs(eigenvalues))):
            raise ValueError(
                "symplectic eigenvalues are not real; the input is not a valid "
                "symmetric covariance matrix"
            )
        spectrum[:, t] = np.sort(eigenvalues.real)[::-1]

    return spectrum[:, 0] if is_single else spectrum


def symplectic_eigenvalues(
    sigma_or_vector: np.ndarray,
    theta: np.ndarray | None = None,
) -> np.ndarray:
    """The ``n`` positive symplectic eigenvalues, sorted **ascending**.

    ``result[0]`` is therefore always the smallest one -- the one that decides
    entanglement -- with no dependence on the number of modes.  The original code
    read index ``1`` out of a descending list of all ``2n`` eigenvalues, which
    only happens to be the smallest positive one for exactly two modes.
    """
    spectrum = symplectic_spectrum(sigma_or_vector, theta)
    single = spectrum.ndim == 1
    spectrum = spectrum[:, None] if single else spectrum

    # The spectrum is +-paired and sorted descending, so its first n_modes
    # entries are exactly the positive half.  (Sorting by magnitude instead would
    # return each of the smallest values twice.)
    n_modes = spectrum.shape[0] // 2
    positive = spectrum[:n_modes, :][::-1, :]  # flip to ascending
    return positive[:, 0] if single else positive


def smallest_symplectic_eigenvalue(
    sigma_or_vector: np.ndarray,
    theta: np.ndarray | None = None,
) -> np.ndarray | float:
    """Smallest positive symplectic eigenvalue at each time."""
    values = symplectic_eigenvalues(sigma_or_vector, theta)
    return float(values[0]) if values.ndim == 1 else values[0, :]


# --------------------------------------------------------------------------- #
# entanglement measures
# --------------------------------------------------------------------------- #
def logarithmic_negativity(
    sigma_or_vector: np.ndarray,
    theta: np.ndarray | None = None,
    *,
    vacuum: float = VACUUM_NORMALISED,
    clip: bool = False,
) -> np.ndarray | float:
    """Logarithmic negativity ``E_N = -ln(nu_min / vacuum)``.

    Parameters
    ----------
    theta
        Partial-transpose matrix; pass :func:`partial_transpose_matrix` output.
        Without it this measures squeezing of the *un*-transposed state, not
        entanglement.
    vacuum
        Symplectic eigenvalue of the vacuum in the coordinates ``sigma`` is
        expressed in: ``1/2`` for the normalised coordinates the models produce,
        ``hbar/2`` in SI coordinates.
    clip
        If ``True``, return ``max(0, E_N)``, which is the actual entanglement
        monotone.  The default ``False`` keeps the raw value so that separable
        states show up as a negative number, matching the original plots.
    """
    if vacuum <= 0:
        raise ValueError(f"vacuum level must be positive, got {vacuum}")
    nu_min = smallest_symplectic_eigenvalue(sigma_or_vector, theta)
    with np.errstate(divide="ignore"):
        value = -np.log(np.asarray(nu_min, dtype=float) / vacuum)
    if clip:
        value = np.maximum(value, 0.0)
    return float(value) if np.ndim(value) == 0 else value


def logarithmic_negativity_series(
    sigma_vectors: np.ndarray,
    theta: np.ndarray | None = None,
    **kwargs,
) -> np.ndarray:
    """:func:`logarithmic_negativity` over a packed covariance time series."""
    return np.atleast_1d(logarithmic_negativity(sigma_vectors, theta, **kwargs))


def is_physical_state(
    sigma_or_vector: np.ndarray,
    *,
    vacuum: float = VACUUM_NORMALISED,
    atol: float = 1e-9,
) -> bool | np.ndarray:
    """Check the uncertainty relation ``Sigma + i (hbar/2) J >= 0``.

    Equivalent to every symplectic eigenvalue of the *un*-transposed state being
    at least ``vacuum``.  A state violating this is unphysical and any
    entanglement read off it is meaningless -- worth asserting after a long
    integration or an optimiser run.
    """
    values = symplectic_eigenvalues(sigma_or_vector, theta=None)
    if values.ndim == 1:
        return bool(values[0] >= vacuum - atol)
    return values[0, :] >= vacuum - atol


def purity(sigma_or_vector: np.ndarray, *, vacuum: float = VACUUM_NORMALISED) -> np.ndarray | float:
    """Purity ``mu = prod(vacuum / nu_k)`` of a Gaussian state."""
    values = symplectic_eigenvalues(sigma_or_vector, theta=None)
    if values.ndim == 1:
        return float(np.prod(vacuum / values))
    return np.prod(vacuum / values, axis=0)
