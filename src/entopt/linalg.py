"""Packing conventions for symmetric matrices and the canonical symplectic form.

Everything in this project stores a symmetric ``n x n`` matrix as a flat vector of
its ``n(n+1)/2`` unique entries.  Exactly one ordering is used throughout, the
**row-major upper-triangular** ordering produced by :func:`numpy.triu_indices`::

    n = 4  ->  (0,0) (0,1) (0,2) (0,3) (1,1) (1,2) (1,3) (2,2) (2,3) (3,3)
    index:       0     1     2     3     4     5     6     7     8     9

so the diagonal of a 4x4 covariance sits at vector indices ``0, 4, 7, 9``.  Use
:func:`diagonal_positions` instead of writing those numbers down by hand.

A second, *different* ordering is needed for the square-root (Cholesky factor)
form of the Riccati equation, where the state is a lower-triangular factor rather
than a symmetric matrix.  That one is **column-major lower-triangular**::

    n = 4  ->  (0,0) (1,0) (2,0) (3,0) (1,1) (2,1) (3,1) (2,2) (3,2) (3,3)

It is the transpose of the first ordering, which is exactly why mixing the two up
is easy -- and why the two are given separate, explicitly named functions here.
"""

from __future__ import annotations

import numpy as np
import casadi as cas

__all__ = [
    "vech_length",
    "matrix_dimension",
    "triu_index_pairs",
    "diagonal_positions",
    "lower_index_pairs",
    "lower_diagonal_positions",
    "vec_lower",
    "vech",
    "unvech",
    "symplectic_form",
    "casadi_unvech",
    "casadi_vech",
    "casadi_unvec_lower",
    "casadi_vec_lower",
    "is_symplectic",
]


# --------------------------------------------------------------------------- #
# index bookkeeping
# --------------------------------------------------------------------------- #
def vech_length(n: int) -> int:
    """Number of unique entries of a symmetric ``n x n`` matrix."""
    if n < 1:
        raise ValueError(f"matrix dimension must be >= 1, got {n}")
    return n * (n + 1) // 2


def matrix_dimension(m: int) -> int:
    """Inverse of :func:`vech_length`: the ``n`` for a packed vector of length ``m``."""
    n = (-1.0 + np.sqrt(1.0 + 8.0 * m)) / 2.0
    n_int = int(round(n))
    if vech_length(n_int) != m:
        raise ValueError(
            f"vector length {m} does not correspond to a symmetric matrix "
            f"(needs n*(n+1)/2 for integer n)"
        )
    return n_int


def triu_index_pairs(n: int) -> list[tuple[int, int]]:
    """``[(i, j), ...]`` in packing order, row-major upper triangle."""
    return [(i, j) for i in range(n) for j in range(i, n)]


def diagonal_positions(n: int) -> np.ndarray:
    """Positions inside a packed vector that hold the matrix diagonal.

    These are the entries that must stay non-negative for a covariance matrix,
    and they are what the optimizer's lower bounds key off of.
    """
    pairs = triu_index_pairs(n)
    return np.array([k for k, (i, j) in enumerate(pairs) if i == j], dtype=int)


# --------------------------------------------------------------------------- #
# numpy packing
# --------------------------------------------------------------------------- #
def vech(matrix: np.ndarray, *, check_symmetry: bool = True, atol: float = 1e-10) -> np.ndarray:
    """Pack a symmetric matrix (or a ``(n, n, n_t)`` time series) into a vector.

    Parameters
    ----------
    matrix
        ``(n, n)`` or ``(n, n, n_t)``.
    check_symmetry
        Raise if the input is not symmetric to within ``atol``.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim not in (2, 3):
        raise ValueError(f"expected a 2-D or 3-D array, got shape {matrix.shape}")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {matrix.shape}")

    if check_symmetry:
        transposed = matrix.transpose(1, 0, 2) if matrix.ndim == 3 else matrix.T
        if not np.allclose(matrix, transposed, atol=atol, rtol=0.0):
            raise ValueError("input matrix is not symmetric")

    iu = np.triu_indices(matrix.shape[0])
    return matrix[iu] if matrix.ndim == 2 else matrix[iu[0], iu[1], :]


def unvech(vector: np.ndarray) -> np.ndarray:
    """Unpack a vector (or ``(m, n_t)`` time series) into symmetric matrices.

    Returns ``(n, n)`` for a 1-D input and ``(n, n, n_t)`` for a 2-D input.
    """
    vector = np.asarray(vector)
    if vector.ndim not in (1, 2):
        raise ValueError(f"expected a 1-D or 2-D array, got shape {vector.shape}")

    n = matrix_dimension(vector.shape[0])
    iu = np.triu_indices(n)

    if vector.ndim == 1:
        matrix = np.zeros((n, n), dtype=vector.dtype)
        matrix[iu[0], iu[1]] = vector
        matrix[iu[1], iu[0]] = vector
        return matrix

    n_t = vector.shape[1]
    matrices = np.zeros((n, n, n_t), dtype=vector.dtype)
    matrices[iu[0], iu[1], :] = vector
    matrices[iu[1], iu[0], :] = vector
    return matrices


def lower_index_pairs(n: int) -> list[tuple[int, int]]:
    """``(row, column)`` pairs of the lower triangle, column-major.

    The ordering :func:`casadi_vec_lower` uses, i.e. the transpose of the
    row-major upper packing the covariance state uses.
    """
    return [(i, j) for j in range(n) for i in range(j, n)]


def lower_diagonal_positions(n: int) -> np.ndarray:
    """Indices of the diagonal within a column-major *lower* packed vector.

    The counterpart of :func:`diagonal_positions`, which is for the row-major
    upper packing.  Mixing the two silently transposes a triangular factor, so
    they are separate functions with separate names.
    """
    pairs = lower_index_pairs(n)
    return np.array([pairs.index((k, k)) for k in range(n)], dtype=int)


def vec_lower(matrix: np.ndarray) -> np.ndarray:
    """Pack a matrix's lower triangle column-major.

    The numpy counterpart of :func:`casadi_vec_lower`.
    """
    matrix = np.asarray(matrix, dtype=float)
    n = matrix.shape[0]
    return np.array([matrix[i, j] for i, j in lower_index_pairs(n)], dtype=float)


# --------------------------------------------------------------------------- #
# symplectic form
# --------------------------------------------------------------------------- #
def symplectic_form(n_modes: int) -> np.ndarray:
    """Canonical symplectic form for the ordering ``(x_1..x_n, p_1..p_n)``.

    ``J = [[0, I], [-I, 0]]``, so mode ``k`` pairs quadrature ``k`` with
    quadrature ``n_modes + k``.  Note this is *not* the "anti-diagonal" form that
    pairs ``1<->2n``; using the wrong one silently changes which mode is which.
    """
    if n_modes < 1:
        raise ValueError(f"n_modes must be >= 1, got {n_modes}")
    identity = np.eye(n_modes)
    zero = np.zeros((n_modes, n_modes))
    return np.block([[zero, identity], [-identity, zero]])


def is_symplectic(matrix: np.ndarray, *, atol: float = 1e-9) -> bool:
    """True if ``S^T J S == J`` for the canonical form of matching size."""
    matrix = np.asarray(matrix, dtype=float)
    dim = matrix.shape[0]
    if dim % 2 != 0 or matrix.shape[0] != matrix.shape[1]:
        return False
    J = symplectic_form(dim // 2)
    return bool(np.allclose(matrix.T @ J @ matrix, J, atol=atol, rtol=0.0))


# --------------------------------------------------------------------------- #
# CasADi packing (symbolic)
# --------------------------------------------------------------------------- #
def casadi_unvech(vector, n: int):
    """Symmetric CasADi matrix from a packed CasADi vector (upper, row-major)."""
    expected = vech_length(n)
    if vector.shape[0] != expected:
        raise ValueError(f"expected a vector of length {expected}, got {vector.shape[0]}")

    matrix = _zeros_like_symbol(vector, n, n)
    for k, (i, j) in enumerate(triu_index_pairs(n)):
        matrix[i, j] = vector[k]
        if i != j:
            matrix[j, i] = vector[k]
    return matrix


def casadi_vech(matrix, n: int):
    """Pack a CasADi matrix's upper triangle into a vector (row-major)."""
    vector = _zeros_like_symbol(matrix, vech_length(n), 1)
    for k, (i, j) in enumerate(triu_index_pairs(n)):
        vector[k] = matrix[i, j]
    return vector


def casadi_unvec_lower(vector, n: int):
    """Lower-triangular CasADi matrix from a packed vector (column-major lower).

    This is the packing used by the square-root Riccati state; it is the
    transpose of :func:`casadi_unvech`'s.
    """
    expected = vech_length(n)
    if vector.shape[0] != expected:
        raise ValueError(f"expected a vector of length {expected}, got {vector.shape[0]}")

    matrix = _zeros_like_symbol(vector, n, n)
    for k, (i, j) in enumerate(triu_index_pairs(n)):
        matrix[j, i] = vector[k]  # transpose of the upper packing
    return matrix


def casadi_vec_lower(matrix, n: int):
    """Pack a CasADi matrix's lower triangle into a vector (column-major).

    Exact inverse of :func:`casadi_unvec_lower`.  The original code paired
    ``casadi_unvec_lower`` with the *upper* packer, which silently transposed the
    square-root factor on every integration step.
    """
    vector = _zeros_like_symbol(matrix, vech_length(n), 1)
    for k, (i, j) in enumerate(triu_index_pairs(n)):
        vector[k] = matrix[j, i]
    return vector


def _zeros_like_symbol(reference, rows: int, cols: int):
    """Zero matrix of the same CasADi type (SX/MX/DM) as ``reference``."""
    return type(reference).zeros(rows, cols)
