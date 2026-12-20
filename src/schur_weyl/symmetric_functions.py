r"""Symmetric polynomials: Schur, power-sum, monomial, elementary and complete.

The Schur polynomials $s_\lambda$ are evaluated with the branching rule
$s_\lambda(x_1, \dots, x_N) = \sum_\mu s_\mu(x_1, \dots, x_{N-1})\, x_N^{|\lambda/\mu|}$,
summed over the $\mu$ with $\lambda/\mu$ a horizontal strip: one variable at a time,
for all the requested partitions and points at once (`schur_polynomials`). For
non-negative variables, such as a spectrum, every term is non-negative, so there is no
cancellation and the values are accurate to rounding at any size. This is what the
[Schur–Weyl measure][schur_weyl.sw_measure.schur_weyl_measure] evaluates.

The module also gives the power sums $p_\mu$, the monomial symmetric polynomials
$m_\mu$, and the expansions in the Schur basis of $m_\mu$ (a row of the inverse
Kostka matrix), $p_\mu$ (characters), $e_\mu$ and $h_\mu$ (Kostka numbers), and of a
product $s_\lambda s_\mu$ (Littlewood–Richardson coefficients). Expansions are lists of
pairs `(coefficient, nu)`, with the partitions `nu` in the order of `partitions`.
`SymmetricPolynomial` wraps such expansions in a class with arithmetic.
"""

from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from itertools import pairwise, product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .character import character_table
from .tableaux import inverse_kostka_matrix, kostka_matrix
from .young_diagrams import partition_conjugate, partitions, removable_corners

# Pairs (point chunk x strip pairs) evaluated at once by schur_polynomials, to bound memory.
_EVALUATION_BLOCK = 1 << 22


def _as_partition(lam: Iterable[int]) -> tuple[int, ...]:
    """lam as a tuple without zero parts, or ValueError if it is not a partition."""
    parts = tuple(int(x) for x in lam)
    if any(x < 0 for x in parts) or any(a < b for a, b in pairwise(parts)):
        raise ValueError(f"{tuple(lam)} is not a partition: expected non-increasing non-negative integers")
    return tuple(x for x in parts if x)


def _as_multiset(mu: Iterable[int]) -> tuple[int, ...]:
    """The parts of mu as a partition: sorted, without zeros. For products of p, e or h, whose order does not matter."""
    parts = [int(x) for x in mu]
    if any(x < 0 for x in parts):
        raise ValueError(f"{tuple(mu)} has negative parts")
    return tuple(sorted((x for x in parts if x), reverse=True))


def schur_polynomial(lam: tuple[int, ...], xs: ArrayLike) -> float | complex:
    """The Schur polynomial s_lam evaluated at the variables xs.

    Uses the branching rule (see the module doc), accurate to rounding for non-negative
    variables at any size. To evaluate several partitions or many points, use
    `schur_polynomials`, which shares the work.

    Args:
        lam (tuple[int, ...]): The partition
        xs (list[float]): The input variables (real or complex)

    Returns:
        float: the value of the polynomial (complex for complex input)

    Examples:
        >>> schur_polynomial((2, 1), [1, 2])      # x1^2 x2 + x1 x2^2
        6.0
        >>> schur_polynomial((1, 1, 1), [1, 2])   # more rows than variables
        0.0
        >>> schur_polynomial((), [0.3, 0.7])
        1.0
    """
    value = schur_polynomials([lam], xs)[0]
    return complex(value) if np.iscomplexobj(value) else float(value)


def schur_polynomials(lams: Iterable[Iterable[int]], xs: ArrayLike) -> np.ndarray:
    """The Schur polynomials s_lam for several partitions, at one or many points.

    The branching rule adds one variable at a time to the values of every partition
    contained in a requested one, so all the requested partitions (of any sizes) share
    the work, and all points are handled at once by numpy. For non-negative variables
    every term is non-negative: no cancellation, unlike determinant formulas.

    Args:
        lams (Iterable[Iterable[int]]): The partitions, of any sizes
        xs: The points, an array_like of shape (..., N): the last axis holds the N
            variables. Real or complex.

    Returns:
        np.ndarray: shape xs.shape[:-1] + (len(lams),); entry [..., i] is s_{lams[i]}
            at the point xs[...]. float64, or complex128 for complex input.

    Examples:
        >>> schur_polynomials([(2,), (1, 1)], [0.75, 0.25])
        array([0.8125, 0.1875])
        >>> schur_polynomials([(1,), (2, 1)], [[1, 2], [1, 1]])
        array([[3., 6.],
               [2., 2.]])
    """
    lams = [_as_partition(lam) for lam in lams]
    points = np.asarray(xs)
    if points.ndim == 0:
        raise ValueError("xs must have at least one axis: the variables")
    dtype = np.result_type(points.dtype, np.float64)
    num_vars = points.shape[-1]
    num_points = int(np.prod(points.shape[:-1], dtype=np.int64))
    flat = points.reshape(num_points, num_vars).astype(dtype, copy=False)
    out = np.zeros((flat.shape[0], len(lams)), dtype=dtype)

    targets = tuple(sorted({lam for lam in lams if len(lam) <= num_vars}))
    if not targets:
        return out.reshape(points.shape[:-1] + (len(lams),))
    stages, shapes = _branching_plan(targets, num_vars)
    index = {lam: i for i, lam in enumerate(shapes)}
    wanted = [(i, index[lam]) for i, lam in enumerate(lams) if lam in index]
    chunk = max(1, _EVALUATION_BLOCK // max((len(src) for src, _, _ in stages), default=1))
    for first in range(0, flat.shape[0], chunk):
        block = flat[first : first + chunk]
        values = np.ones((1, len(block)), dtype=dtype)  # s_() = 1, before any variable
        for j, (src, strip, starts) in enumerate(stages):
            max_strip = int(strip.max(initial=0))
            powers = np.ones((max_strip + 1, len(block)), dtype=dtype)
            for s in range(1, max_strip + 1):
                powers[s] = powers[s - 1] * block[:, j]
            # pairs sorted by dst, every shape has at least one: reduceat yields all rows in order
            values = np.add.reduceat(values[src] * powers[strip], starts, axis=0)
        for i, a in wanted:
            out[first : first + chunk, i] = values[a]
    return out.reshape(points.shape[:-1] + (len(lams),))


@lru_cache(maxsize=256)
def _branching_plan(targets: tuple[tuple[int, ...], ...], num_vars: int):
    """The branching steps from s_() to the targets, one per variable.

    After k of the num_vars variables, the only shapes worth carrying are those with at most
    k rows (the others are 0) that the remaining r = num_vars - k variables can still grow
    into a target: mu inside lam, with lam / mu of columns at most r long (lam_{i+r} <= mu_i).
    For a short spectrum this drops most of the down-closure of the targets.

    Returns (stages, shapes). Stage k, for variable k, is (src, strip, starts): pair p adds a
    horizontal strip of strip[p] boxes to shape src[p] of the previous stage; the pairs are
    sorted by the shape they make, and starts[a] is the first pair of shape a. shapes are
    those of the last stage: the targets, in order.
    """
    closure: set[tuple[int, ...]] = {()}
    stack: list[tuple[int, ...]] = list(targets)
    for lam in stack:
        if lam in closure:
            continue
        closure.add(lam)
        for row, _ in removable_corners(lam):
            child = list(lam)
            child[row] -= 1
            stack.append(tuple(x for x in child if x))
    ordered = sorted(closure, key=lambda lam: (sum(lam), tuple(-x for x in lam)))
    height = max(len(lam) for lam in targets)

    def reaches(mu: tuple[int, ...], lam: tuple[int, ...], r: int) -> bool:
        return len(mu) <= len(lam) and all(
            m <= l for m, l in zip(mu, lam)
        ) and all(lam[i + r] <= (mu[i] if i < len(mu) else 0) for i in range(len(lam) - r))

    # The constraints stop binding once k or r reaches the height, so stages in the middle repeat.
    @lru_cache(maxsize=None)
    def shapes_after(k: int, r: int) -> tuple[tuple[int, ...], ...]:
        return tuple(mu for mu in ordered if len(mu) <= k and any(reaches(mu, lam, r) for lam in targets))

    @lru_cache(maxsize=None)
    def stage(before: tuple[tuple[int, ...], ...], after: tuple[tuple[int, ...], ...]):
        index = {mu: i for i, mu in enumerate(before)}
        src, strip, starts = [], [], []
        for lam in after:
            starts.append(len(src))
            # mu interlaces lam: lam_1 >= mu_1 >= lam_2 >= mu_2 >= ...
            ranges = [range(lam[i + 1] if i + 1 < len(lam) else 0, lam[i] + 1) for i in range(len(lam))]
            for parts in product(*ranges):
                mu = tuple(x for x in parts if x)
                if mu in index:
                    src.append(index[mu])
                    strip.append(sum(lam) - sum(mu))
        return tuple(np.array(values, dtype=np.int64) for values in (src, strip, starts))

    before = ((),)
    stages = []
    for k in range(1, num_vars + 1):
        after = shapes_after(min(k, height), min(num_vars - k, height))
        stages.append(stage(before, after))
        before = after
    return tuple(stages), before


def _jacobi_trudi(lam: tuple[int, ...], xs: Iterable[Any]) -> float:
    """s_lam(xs) as the Jacobi-Trudi determinant det(h_{lam_i - i + j}). Loses precision to
    cancellation for long partitions; kept as an independent check of the branching rule."""
    if not lam:
        return 1.0
    ell: int = len(lam)
    h_k: list[float] = h_0_to_k(ell + lam[0] - 1, xs)
    mat = np.array(
        [[h_k[lam[i] - i + j] if lam[i] - i + j >= 0 else 0.0 for j in range(ell)] for i in range(ell)],
        dtype=float,
    )
    return float(np.linalg.det(mat))


def h_0_to_k(k: int, xs: Iterable[Any]) -> list[float]:
    """Completely homogenous symmetric polynomial from h_0 to h_k

    Args:
        k (int): k
        xs (list[float]): The input values

    Returns:
        list[float]: h_0 to h_k
    """
    h_i: list[float] = [1.0] + [0.0] * k
    for xi in xs:
        for i in range(1, k + 1):
            h_i[i] += xi * h_i[i - 1]
    return h_i


def power_sum(mu: tuple[int, ...], xs: Iterable[Any]) -> float:
    """p_mu(x) = prod_i (sum_j x_j^{mu_i}).

    Examples:
        >>> power_sum((1,), [2, 3])        # p_1 = 2 + 3
        5
        >>> power_sum((2,), [2, 3])        # p_2 = 4 + 9
        13
        >>> power_sum((2, 1), [2, 3])     # p_2 * p_1 = 13 * 5
        65
        >>> power_sum((), [2, 3])
        1
    """
    result = 1
    for part in mu:
        result *= sum(xj**part for xj in xs)
    return result


def monomial_symmetric(mu: tuple[int, ...], xs: Iterable[Any]) -> float:
    """The monomial symmetric polynomial m_mu evaluated on input xs:
    the sum of x^alpha over the distinct rearrangements alpha of mu (padded with zeros to len(xs)).

    Computed variable by variable, keeping track of which parts of mu are still unassigned.

    Args:
        mu (tuple[int, ...]): The partition
        xs (list[float]): The input variables

    Returns:
        float: the value of the polynomial

    Examples:
        >>> monomial_symmetric((1, 1), [2, 3, 5])   # 2*3 + 2*5 + 3*5
        31
        >>> monomial_symmetric((2, 1), [2, 3])      # 4*3 + 9*2
        30
        >>> monomial_symmetric((1, 1, 1), [2, 3])   # more parts than variables
        0
        >>> monomial_symmetric((), [2, 3])
        1
    """
    counts = Counter(mu)
    parts = list(counts)
    # remaining multiplicity of each distinct part -> accumulated value
    state: dict[tuple[int, ...], float] = {tuple(counts[p] for p in parts): 1}
    for xi in xs:
        new_state: dict[tuple[int, ...], float] = {}
        for remaining, value in state.items():
            new_state[remaining] = new_state.get(remaining, 0) + value
            for j, part in enumerate(parts):
                if remaining[j]:
                    nxt = remaining[:j] + (remaining[j] - 1,) + remaining[j + 1 :]
                    new_state[nxt] = new_state.get(nxt, 0) + value * xi**part
        state = new_state
    return state.get((0,) * len(parts), 0)


def monomial_in_schur_basis(mu: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
    """Expand the monomial symmetric function m_mu in the Schur basis.

    A row of inverse_kostka_matrix.

    Args:
        mu (tuple[int, ...]): The partition

    Returns:
        list[tuple[int, tuple[int, ...]]]: pairs (coefficient, nu) with m_mu = sum coefficient * s_nu

    Examples:
        >>> monomial_in_schur_basis((2,))
        [(1, (2,)), (-1, (1, 1))]
        >>> monomial_in_schur_basis((2, 1))
        [(1, (2, 1)), (-2, (1, 1, 1))]
        >>> monomial_in_schur_basis((3,))
        [(1, (3,)), (-1, (2, 1)), (1, (1, 1, 1))]
    """
    ps, table = inverse_kostka_matrix(sum(mu))
    row = table[ps.index(tuple(mu))]
    return [(c, nu) for c, nu in zip(row, ps) if c]


def power_sum_in_schur_basis(mu: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
    """Expand the power sum p_mu in the Schur basis: p_mu = sum_lam chi^lam(mu) s_lam (Frobenius).

    A column of the character table, computed by the compiled kernel up to n = 35.

    Args:
        mu (tuple[int, ...]): The parts of the power sum, in any order

    Returns:
        list[tuple[int, tuple[int, ...]]]: pairs (coefficient, lam) with p_mu = sum coefficient * s_lam

    Examples:
        >>> power_sum_in_schur_basis((2,))          # p_2 = s_(2) - s_(1,1)
        [(1, (2,)), (-1, (1, 1))]
        >>> power_sum_in_schur_basis((1, 1))        # p_1^2 = s_(2) + s_(1,1)
        [(1, (2,)), (1, (1, 1))]
    """
    mu = _as_multiset(mu)
    rows, cols, table = character_table(sum(mu))
    column = cols.index(mu)
    return [(row[column], lam) for row, lam in zip(table, rows) if row[column]]


def complete_in_schur_basis(mu: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
    """Expand the complete homogeneous symmetric polynomial h_mu = prod_i h_{mu_i} in the Schur basis.

    Pieri: h_mu = sum_lam K_{lam, mu} s_lam, a column of the Kostka matrix.

    Examples:
        >>> complete_in_schur_basis((2, 1))
        [(1, (3,)), (1, (2, 1))]
    """
    mu = _as_multiset(mu)
    ps, table = kostka_matrix(sum(mu))
    column = ps.index(mu)
    return [(row[column], lam) for row, lam in zip(table, ps) if row[column]]


def elementary_in_schur_basis(mu: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
    """Expand the elementary symmetric polynomial e_mu = prod_i e_{mu_i} in the Schur basis.

    e_mu = sum_lam K_{lam', mu} s_lam, with lam' the conjugate partition; e_n = s_(1^n).

    Examples:
        >>> elementary_in_schur_basis((3,))
        [(1, (1, 1, 1))]
        >>> elementary_in_schur_basis((2, 1))
        [(1, (2, 1)), (1, (1, 1, 1))]
    """
    mu = _as_multiset(mu)
    ps, table = kostka_matrix(sum(mu))
    index = {lam: a for a, lam in enumerate(ps)}
    column = ps.index(mu)
    out = []
    for lam in ps:
        c = table[index[partition_conjugate(lam)]][column]
        if c:
            out.append((c, lam))
    return out


def littlewood_richardson(lam: tuple[int, ...], mu: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
    """Expand the product s_lam s_mu in the Schur basis: s_lam s_mu = sum_nu c^nu_{lam, mu} s_nu.

    The Littlewood-Richardson coefficient c^nu_{lam, mu} counts the LR tableaux of shape nu/lam
    and content mu: semistandard fillings whose reverse reading word (rows top to bottom,
    each right to left) is a lattice word. They are built by adding the mu_i boxes labelled i
    as a horizontal strip, for i = 1, 2, ..., keeping the lattice condition. The smaller of the
    two partitions is the one added (c^nu_{lam, mu} = c^nu_{mu, lam}).

    Args:
        lam (tuple[int, ...]): A partition
        mu (tuple[int, ...]): A partition

    Returns:
        list[tuple[int, tuple[int, ...]]]: pairs (c^nu_{lam, mu}, nu) for the nu |- |lam| + |mu| with
            a nonzero coefficient, in the order of partitions(|lam| + |mu|)

    Examples:
        >>> littlewood_richardson((1,), (1,))
        [(1, (2,)), (1, (1, 1))]
        >>> littlewood_richardson((2, 1), (2, 1))
        [(1, (4, 2)), (1, (4, 1, 1)), (1, (3, 3)), (2, (3, 2, 1)), (1, (3, 1, 1, 1)), (1, (2, 2, 2)), (1, (2, 2, 1, 1))]
    """
    return list(_littlewood_richardson(_as_partition(lam), _as_partition(mu)))


def littlewood_richardson_coefficient(lam: tuple[int, ...], mu: tuple[int, ...], nu: tuple[int, ...]) -> int:
    """The Littlewood-Richardson coefficient c^nu_{lam, mu}, the multiplicity of s_nu in s_lam s_mu.

    Also the multiplicity of the GL_d irrep nu in the tensor product of the irreps lam and mu.

    Examples:
        >>> littlewood_richardson_coefficient((2, 1), (2, 1), (3, 2, 1))
        2
        >>> littlewood_richardson_coefficient((2, 1), (2, 1), (6,))
        0
    """
    nu = _as_partition(nu)
    lam, mu = _as_partition(lam), _as_partition(mu)
    if sum(nu) != sum(lam) + sum(mu):
        return 0
    return {shape: c for c, shape in _littlewood_richardson(lam, mu)}.get(nu, 0)


@lru_cache(maxsize=1024)
def _littlewood_richardson(lam: tuple[int, ...], mu: tuple[int, ...]) -> tuple[tuple[int, tuple[int, ...]], ...]:
    if sum(mu) > sum(lam) or (sum(mu) == sum(lam) and mu > lam):
        lam, mu = mu, lam
    # A state is a filling of nu/lam: per row, the labels added to it (non-decreasing).
    states: list[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]] = [(lam, tuple(() for _ in lam))]
    for label, size in enumerate(mu, start=1):
        grown = []
        for shape, filling in states:
            for added in _strip_rows(shape, size, first_row=label - 1):
                rows = len(added)
                new_shape = tuple(
                    (shape[r] if r < len(shape) else 0) + added[r] for r in range(rows)
                )
                new_filling = tuple(
                    (filling[r] if r < len(filling) else ()) + (label,) * added[r] for r in range(rows)
                )
                new_shape = tuple(x for x in new_shape if x)
                new_filling = new_filling[: len(new_shape)]
                if label == 1 or _lattice(new_filling, label):
                    grown.append((new_shape, new_filling))
        states = grown
    counts = Counter(shape for shape, _ in states)
    order = {nu: i for i, nu in enumerate(partitions(sum(lam) + sum(mu)))}
    return tuple((counts[nu], nu) for nu in sorted(counts, key=order.__getitem__))


def _strip_rows(shape: tuple[int, ...], size: int, first_row: int):
    """Box counts per row of the horizontal strips of `size` boxes added to `shape`, using only
    rows >= first_row (a label i of an LR tableau never lies above row i)."""
    rows = len(shape) + 1
    limits = [size if r == 0 else (shape[r - 1] - (shape[r] if r < len(shape) else 0)) for r in range(rows)]
    for r in range(min(first_row, rows)):
        limits[r] = 0

    def fill(r: int, left: int):
        if r == rows:
            if left == 0:
                yield ()
            return
        for a in range(min(limits[r], left) + 1):
            for rest in fill(r + 1, left - a):
                yield (a,) + rest

    yield from fill(0, size)


def _lattice(filling: tuple[tuple[int, ...], ...], label: int) -> bool:
    """Whether, in the reverse reading word of the filling, label never outnumbers label - 1 in a prefix."""
    below = count = 0
    for row in filling:
        for entry in reversed(row):
            if entry == label - 1:
                below += 1
            elif entry == label:
                count += 1
                if count > below:
                    return False
    return True
