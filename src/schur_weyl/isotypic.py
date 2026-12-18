r"""Isotypic projectors on $(\mathbb{C}^d)^{\otimes n}$.

The isotypic projector cuts $(\mathbb{C}^d)^{\otimes n}$ down to the $\lambda$
block. It is a class sum of the permutation action $U(\sigma)$, which shuffles
the tensor factors:

$$
P_\lambda \;=\; \frac{f^\lambda}{n!} \sum_{\sigma \in S_n} \chi^\lambda(\sigma)\, U(\sigma) .
$$

`isotypic_proj` builds this as a dense $d^n \times d^n$ matrix, which gets
expensive fast. When you only need to *apply* it, `apply_isotypic_proj` works on
the tensor directly, never allocating a $d^n \times d^n$ matrix. The $n$ axes you
name are the tensor factors, in slot order; every other axis is carried along
untouched, which lets you project a batch of tensors, or one leg of a larger
network, in a single call.

The class sum has $n!$ terms, so for all but small $n$ both functions use the
Jucys–Murphy elements $X_k = \sum_{i<k} (i\,k)$ instead. On the
$\mu$-isotypic block of $S_{k-1}$, $X_k$ acts with one eigenvalue per addable
corner of $\mu$ (its content), and the eigenspace of the corner that makes $\nu$
is exactly the part of the block inside the $\nu$-isotypic block of $S_k$. So
the projections onto the isotypic blocks of $S_1 \subset S_2 \subset \cdots$ are
built shape by shape, inside $\lambda$, with a polynomial in each $X_k$ — a
number of steps polynomial in $n$, against the $n!$ of the class sum. Whichever
of the two takes fewer passes over the tensor is used.

Examples:
    >>> import numpy as np
    >>> from schur_weyl import partitions, isotypic_proj, apply_isotypic_proj
    >>> P = isotypic_proj((2, 1), d=2)
    >>> P.shape, bool(np.allclose(P @ P, P))
    ((8, 8), True)

    Axes 0 and 4 ride along, and the blocks resolve the identity:

    >>> T = np.random.default_rng(0).normal(size=(4, 2, 2, 2, 5))
    >>> apply_isotypic_proj(T, (2, 1), axes=(1, 2, 3)).shape
    (4, 2, 2, 2, 5)
    >>> bool(np.allclose(sum(apply_isotypic_proj(T, lam, axes=(1, 2, 3)) for lam in partitions(3)), T))
    True
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial, prod

import numpy as np
from numpy.polynomial import polynomial

from . import _backend
from .character import character
from .dimensions import dim_specht
from .symmetric_group import all_permutations_by_cycle_type, permutation_inverse
from .young_diagrams import addable_corners, is_in_partition


def _perm_index_map(sigma, d):
    n = len(sigma)
    idx = np.arange(d**n).reshape((d,) * n)
    return np.transpose(idx, axes=permutation_inverse(sigma)).reshape(-1)


def isotypic_proj(lam: tuple[int, ...], d: int) -> np.ndarray:
    """Return the isotypic projector acting on $(C^d)^{\\otimes k}$

    Args:
        lam (tuple[int, ...]): The partition k = sum(lam)
        d (int): The basis dimension

    Returns:
        np.ndarray: The projector
    """
    lam = tuple(part for part in lam if part)
    k = sum(lam)
    dimension = d**k
    if _use_jucys_murphy(lam):
        # P_lam = P_lam @ I: project the columns of the identity
        identity = np.eye(dimension).reshape((d,) * k + (dimension,))
        return _jucys_murphy_isotypic(identity, lam).reshape(dimension, dimension)

    rows = np.arange(dimension)
    proj = np.zeros((dimension, dimension), dtype=np.int64)

    for cycle, perms in all_permutations_by_cycle_type(k).items():
        char = character(lam, cycle)
        if char == 0:
            continue
        for perm in perms:
            proj[rows, _perm_index_map(perm, d)] += char

    return proj * (dim_specht(lam) / factorial(k))


def _axes_transpose(ndim: int, axes: tuple[int, ...], sigma: tuple[int, ...]) -> tuple[int, ...]:
    inv = permutation_inverse(sigma)
    perm = list(range(ndim))
    for i, axis in enumerate(axes):
        perm[axis] = axes[inv[i]]
    return tuple(perm)


def apply_isotypic_proj(tensor: np.ndarray, lam: tuple[int, ...], axes: tuple[int, ...] | None = None) -> np.ndarray:
    """Apply the isotypic projector $P_\\lambda$ along the chosen axes of a tensor.

    Args:
        tensor (np.ndarray): The tensor to project.
        lam (tuple[int, ...]): The partition
        axes (tuple[int, ...] | None): The k axes carrying the tensor factors. Defaults to the first k axes.

    Returns:
        np.ndarray: The projected tensor, of the same shape as tensor.

    Examples:
        >>> import numpy as np
        >>> v = np.arange(8.0).reshape(2, 2, 2)
        >>> p = apply_isotypic_proj(v, (2, 1))
        >>> bool(np.allclose(apply_isotypic_proj(p, (2, 1)), p))
        True
    """
    lam = tuple(part for part in lam if part)
    k = sum(lam)
    if not k:
        return tensor
    if axes is None:
        axes = tuple(range(k))
    axes = tuple(a % tensor.ndim for a in axes)
    if len(axes) != k:
        raise ValueError(f"expected {k} axes for lam={lam}, got {len(axes)}")
    if len(set(axes)) != k:
        raise ValueError(f"axes must be distinct, got {axes}")
    if len({tensor.shape[a] for a in axes}) != 1:
        raise ValueError(f"axes must have equal length, got {[tensor.shape[a] for a in axes]}")

    dtype = np.result_type(tensor.dtype, np.float64)
    if _use_jucys_murphy(lam):
        factors_first = np.moveaxis(tensor, axes, range(k)).astype(dtype, copy=False)
        projected = _jucys_murphy_isotypic(factors_first, lam)
        return np.ascontiguousarray(np.moveaxis(projected, range(k), axes))
    return _class_sum_isotypic(tensor, lam, axes, dtype)


def _class_sum_isotypic(tensor: np.ndarray, lam: tuple[int, ...], axes: tuple[int, ...], dtype) -> np.ndarray:
    """P_lam along `axes`, as the class sum over all of S_n: n! permuted copies of the tensor."""
    k = sum(lam)
    out = np.zeros(tensor.shape, dtype=dtype)
    for cycle, perms in all_permutations_by_cycle_type(k).items():
        char = character(lam, cycle)
        if char == 0:
            continue
        acc = np.zeros_like(out)
        for perm in perms:
            acc += np.transpose(tensor, _axes_transpose(tensor.ndim, axes, perm))
        out += char * acc

    return out * (dim_specht(lam) / factorial(k))


# ------------------------------------------------------------ Jucys-Murphy


def _add_cell(mu: tuple[int, ...], i: int) -> tuple[int, ...]:
    """mu with one more cell in row i (an addable corner)."""
    return mu[:i] + (mu[i] + 1,) + mu[i + 1 :] if i < len(mu) else mu + (1,)


@lru_cache(maxsize=None)
def _jucys_murphy_plan(lam: tuple[int, ...]):
    """The schedule of `_jucys_murphy_isotypic`, and its cost in passes over the tensor.

    Returns (levels, cost).  levels[k] lists, for each shape mu of size k inside lam,
    (mu, number of addable corners m, [(nu, coefficients)]) with nu = mu + a corner inside lam
    and coefficients those of the Lagrange polynomial in X_{k+1} that keeps the eigenvalue
    content(nu / mu) and kills the contents of the other addable corners of mu.
    """
    n = sum(lam)
    levels = []
    shapes = [()]
    cost = 0
    for k in range(n):
        level = []
        following: dict[tuple[int, ...], None] = {}
        for mu in shapes:
            corners = list(addable_corners(mu))
            contents = [j - i for i, j in corners]
            children = []
            for i, j in corners:
                if not is_in_partition(lam, i, j):
                    continue
                others = [c for c in contents if c != j - i]
                coefficients = polynomial.polyfromroots(others) / prod(j - i - c for c in others)
                nu = _add_cell(mu, i)
                children.append((nu, tuple(float(a) for a in coefficients)))
                following[nu] = None
            level.append((mu, len(corners), children))
            # X_{k+1} costs k passes; each power of it is needed once
            cost += (len(corners) - 1) * k + len(children) * len(corners)
        levels.append(level)
        shapes = list(following)
    return levels, cost


def _use_jucys_murphy(lam: tuple[int, ...]) -> bool:
    """True when the Jucys-Murphy construction takes fewer passes than the n! of the class sum."""
    return _jucys_murphy_plan(lam)[1] < factorial(sum(lam))


def _jucys_murphy_apply(w: np.ndarray, k: int) -> np.ndarray:
    """X_{k+1} w = sum_{a<k} (a k) w, where the tensor factors are the leading axes of w."""
    out = np.swapaxes(w, 0, k).copy()
    for a in range(1, k):
        out += np.swapaxes(w, a, k)
    return out


def _jucys_murphy_isotypic(tensor: np.ndarray, lam: tuple[int, ...]) -> np.ndarray:
    """P_lam applied to the leading sum(lam) axes of tensor, via the Jucys-Murphy elements.

    level[mu] is P_mu t, with P_mu the mu-isotypic projector of S_k acting on the first
    k factors.  On that block X_{k+1} has one eigenvalue per addable corner of mu, and the
    eigenspace for the corner giving nu is P_nu P_mu t.  Summing over mu gives P_nu t.
    """
    core = _backend.core
    if core is not None and tensor.dtype in (np.dtype(np.float64), np.dtype(np.complex128)):
        return _jucys_murphy_isotypic_core(core, np.ascontiguousarray(tensor), lam)
    levels, _ = _jucys_murphy_plan(lam)
    current: dict[tuple[int, ...], np.ndarray] = {(): tensor}
    for k, level in enumerate(levels):
        following: dict[tuple[int, ...], np.ndarray] = {}
        for mu, num_corners, children in level:
            powers = [current.pop(mu)]
            for _ in range(num_corners - 1):
                powers.append(_jucys_murphy_apply(powers[-1], k))
            for nu, coefficients in children:
                part = following.get(nu)
                for a, power in zip(coefficients, powers):
                    if a == 0.0:
                        continue
                    if part is None:
                        part = a * power
                    else:
                        part += a * power
                following[nu] = part if part is not None else np.zeros_like(tensor)
        current = following
    return current[lam]


def _jucys_murphy_isotypic_core(core, tensor: np.ndarray, lam: tuple[int, ...]) -> np.ndarray:
    """`_jucys_murphy_isotypic` with the compiled kernels, for a C-contiguous float64 or complex128
    tensor: each X_{k+1} is one pass over the tensor, and each linear combination of its powers
    is one pass with no temporaries."""
    levels, _ = _jucys_murphy_plan(lam)
    current: dict[tuple[int, ...], np.ndarray] = {(): tensor}
    for k, level in enumerate(levels):
        following: dict[tuple[int, ...], np.ndarray] = {}
        for mu, num_corners, children in level:
            powers = [current.pop(mu)]
            for _ in range(num_corners - 1):
                powers.append(core.jucys_murphy_apply(powers[-1], k))
            for nu, coefficients in children:
                used = [(a, power) for a, power in zip(coefficients, powers) if a != 0.0]
                part = following.get(nu)
                if part is None:
                    part = np.zeros_like(tensor)
                    following[nu] = part
                if used:
                    core.linear_combination([a for a, _ in used], [power for _, power in used], part)
        current = following
    return current[lam]
