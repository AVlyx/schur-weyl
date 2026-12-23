"""Young's orthogonal form: explicit matrices for the irreps of S_n.

Conventions (consistent with the rest of the project):
  - cells are 0-indexed, content(i, j) = j - i
  - tableau ENTRIES are 1-indexed, i.e. 1..n
  - permutations are 0-indexed one-line tuples, compose(s, t)(i) = s(t(i))
  - the adjacent transposition s_k swaps the ENTRIES k and k+1, for
    1 <= k <= n-1.  It equals the 0-indexed permutation swapping k-1 and k.
"""

# Claude

from functools import lru_cache

import numpy as np

from . import _backend
from ._validation import as_int, as_partition, as_permutation
from .dimensions import dim_specht
from .tableaux import standard_young_tableaux

# ------------------------------------------------------------------ tableaux


@lru_cache(maxsize=None)
def syt_basis(lam: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], ...], ...]:
    lam = as_partition(lam)
    return tuple(standard_young_tableaux(lam))


def _positions(T):
    """{entry: (i, j)} for a tableau."""
    return {v: (i, j) for i, row in enumerate(T) for j, v in enumerate(row)}


def _swap_entries(T, k):
    """The tableau with entries k and k+1 exchanged (may not be standard)."""
    rows = [list(r) for r in T]
    for r in rows:
        for c, v in enumerate(r):
            if v == k:
                r[c] = k + 1
            elif v == k + 1:
                r[c] = k
    return tuple(tuple(r) for r in rows)


# ---------------------------------------------------------- adjacent generator


def axial_distance(T, k):
    """cont(box holding k+1) - cont(box holding k), with content = col - row."""
    pos = _positions(T)
    i1, j1 = pos[k]
    i2, j2 = pos[k + 1]
    return (j2 - i2) - (j1 - i1)


@lru_cache(maxsize=None)
def _young_generator_data(lam):
    """(axial, partner): read-only int64 arrays of shape (n - 1, f) describing every rho^lam(s_k).

    For the tableau T_b = syt_basis(lam)[b], axial[k - 1, b] = axial_distance(T_b, k) and
    partner[k - 1, b] is the index of s_k T_b, or b itself when s_k T_b is not standard (when the
    axial distance is +1 or -1: k and k+1 share a row or a column).
    """
    core = _backend.core
    parts = _backend.core_partition(lam) if core is not None else None
    if core is not None and parts is not None:
        axial, partner = core.young_generators(parts)
    else:
        basis = syt_basis(lam)
        index = {T: a for a, T in enumerate(basis)}
        n = sum(lam)
        axial = np.empty((max(n - 1, 0), len(basis)), dtype=np.int64)
        partner = np.empty_like(axial)
        for b, T in enumerate(basis):
            for k in range(1, n):
                delta = axial_distance(T, k)
                axial[k - 1, b] = delta
                partner[k - 1, b] = b if abs(delta) == 1 else index[_swap_entries(T, k)]
    for array in (axial, partner):
        array.flags.writeable = False
    return axial, partner


@lru_cache(maxsize=None)
def _generator_columns(lam, k):
    """rho^lam(s_k) in sparse form: (diag, partner, off), read-only arrays of length f^lam.

    Column b of the matrix is diag[b] e_b + off[b] e_partner[b].  A tableau with no mixing
    partner has partner[b] = b and off[b] = 0.
    """
    axial, partners = _young_generator_data(lam)
    if not 1 <= k <= len(axial):
        raise ValueError(f"s_k needs 1 <= k < n = {sum(lam)}, got k = {k}")
    partner = partners[k - 1]
    diag = 1.0 / axial[k - 1]
    off = np.where(partner != np.arange(len(partner)), np.sqrt(1.0 - diag * diag), 0.0)
    for array in (diag, off):
        array.flags.writeable = False
    return diag, partner, off


@lru_cache(maxsize=None)
def _generator_stack(lam):
    """(diag, off, partner) of every generator, stacked: row k - 1 describes rho^lam(s_k)."""
    axial, partners = _young_generator_data(lam)
    f = axial.shape[1]
    diag = np.empty((len(axial), f))
    off = np.empty((len(axial), f))
    for k in range(1, len(axial) + 1):
        diag[k - 1], _, off[k - 1] = _generator_columns(lam, k)
    for array in (diag, off):
        array.flags.writeable = False
    return diag, off, partners


@lru_cache(maxsize=None)
def _generator_pairs(lam, k):
    """rho^lam(s_k) as 2x2 rotations: (lo, hi, r, s, flipped).

    For each mixing pair lo[p] < hi[p], rows/columns (lo, hi) carry [[r, s], [s, -r]]
    (the partner tableau has the opposite axial distance).  The tableaux without a partner
    have eigenvalue +1 or -1; `flipped` lists those with -1.
    """
    diag, partner, off = _generator_columns(lam, k)
    b = np.arange(len(partner))
    lo = np.flatnonzero(partner > b)
    flipped = np.flatnonzero((partner == b) & (diag < 0))
    return lo, partner[lo], diag[lo, None], off[lo, None], flipped


@lru_cache(maxsize=None)
def young_orthogonal_generator(lam, k):
    """The matrix of rho^lam(s_k), where s_k swaps the entries k and k+1.

    On the span of {T, s_k T}, with r = 1 / axial_distance(T, k):

        [  r              sqrt(1 - r^2) ]
        [  sqrt(1 - r^2)  -r            ]

    If k and k+1 share a row the distance is +1 (so r = 1, eigenvalue +1);
    if they share a column it is -1 (eigenvalue -1).  In both cases s_k T is
    not standard and the off-diagonal term vanishes on its own.
    """
    lam = as_partition(lam)
    diag, partner, off = _generator_columns(lam, k)
    M = np.diag(diag)
    M[partner, np.arange(len(diag))] += off
    return M


# ------------------------------------------------------------ general element


def _adjacent_factorization(sigma):
    """[i_1, ..., i_m] (0-indexed) with sigma == s_{i_1} s_{i_2} ... s_{i_m}."""
    arr = list(sigma)
    n = len(arr)
    right = []
    for i in range(n):
        for j in range(n - 1 - i):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                right.append(j)
    return list(reversed(right))


def young_orthogonal(lam: tuple[int, ...], sigma: tuple[int, ...]):
    """rho^lam(sigma) for a 0-indexed one-line permutation tuple sigma.

    Factors sigma into adjacent transpositions and multiplies the generators,
    using their sparsity: each product costs O(f^2) instead of O(f^3).  The compiled kernel
    pushes blocks of rows through all the generators while they are in cache.
    """
    lam = as_partition(lam)
    steps = _adjacent_factorization(as_permutation(sigma, sum(lam)))
    core = _backend.core
    if core is not None:
        diag, off, partner = _generator_stack(lam)
        return core.orthogonal_product(diag, off, partner, steps)
    f = dim_specht(lam)
    # Build the transpose N = M^T, so that M <- M @ rho(s) is a row update of N:
    # rho(s) is a 2x2 rotation on each mixing pair of tableaux and +-1 elsewhere,
    # and rows of N are contiguous.  Each step costs O(f^2) instead of a dense O(f^3) product.
    N = np.eye(f)
    for i in steps:
        lo, hi, r, s, flipped = _generator_pairs(lam, i + 1)  # 0-indexed i -> entry i+1
        x, y = N[lo], N[hi]
        new_x = r * x
        new_x += s * y
        y *= -r
        y += s * x
        N[lo], N[hi] = new_x, y
        N[flipped] *= -1.0
    return np.ascontiguousarray(N.T)


# --------------------------------------------------------- Jucys-Murphy


def _check_entry(k, n):
    if as_int(k, "k", 1) > n:
        raise ValueError(f"X_k needs 1 <= k <= n = {n}, got k = {k}")


def jucys_murphy(lam: tuple[int, ...], k: int):
    """rho^lam(X_k) with X_k = sum_{i<k} (i k), 1-indexed:  X_k = sum over the
    transpositions swapping entries i and k for i = 1..k-1.

    In Young's orthogonal basis this is DIAGONAL, with the entry for tableau T
    equal to the content of the box holding k.
    """
    lam = as_partition(lam)
    n = sum(lam)
    _check_entry(k, n)
    f = dim_specht(lam)
    total = np.zeros((f, f))
    for i in range(1, k):
        # 0-indexed transposition swapping i-1 and k-1
        p = list(range(n))
        p[i - 1], p[k - 1] = p[k - 1], p[i - 1]
        total += young_orthogonal(lam, tuple(p))
    return total


def jucys_murphy_contents(lam, k):
    """The predicted diagonal of jucys_murphy(lam, k): content of the box
    holding the entry k, one value per standard tableau."""
    lam = as_partition(lam)
    _check_entry(k, sum(lam))
    out = []
    for T in syt_basis(lam):
        i, j = _positions(T)[k]
        out.append(j - i)
    return np.array(out, dtype=float)
