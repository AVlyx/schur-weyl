from functools import reduce
from itertools import combinations
from math import prod

import numpy as np
import pytest

from schur_weyl.dimensions import dim_specht, dim_weyl
from schur_weyl.isotypic import _perm_index_map, isotypic_proj
from schur_weyl.symmetric_group import all_permutations, permutation_compose, permutation_cycle_type
from schur_weyl.young_diagrams import partitions


def perm_action(psi: np.ndarray, sigma: tuple[int, ...], d: int) -> np.ndarray:
    """P(sigma) applied to a flattened state of (C^d)^{otimes n}."""
    return psi[_perm_index_map(sigma, d)]


# Phase 6 -- tensor space and the permutation action


@pytest.mark.parametrize("d", [2, 3])
def test_permutation_action_is_a_homomorphism(d):
    n = 4
    rng = np.random.default_rng(0)
    psi = rng.normal(size=d**n) + 1j * rng.normal(size=d**n)
    for sigma in all_permutations(n):
        for tau in all_permutations(n):
            composed = perm_action(psi, permutation_compose(sigma, tau), d)
            assert np.array_equal(perm_action(perm_action(psi, tau, d), sigma, d), composed)


def test_permuted_tensor_power_trace():
    n, d = 4, 3
    rng = np.random.default_rng(0)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    rho /= np.trace(rho).real
    rho_n = reduce(np.kron, [rho] * n)
    for sigma in all_permutations(n):
        trace = rho_n[_perm_index_map(sigma, d), np.arange(d**n)].sum()
        cycles = prod(np.trace(np.linalg.matrix_power(rho, c)) for c in permutation_cycle_type(sigma))
        assert np.isclose(trace, cycles)


# Phase 7 -- isotypic projectors


@pytest.mark.parametrize("n, d", [(4, 2), (4, 3), (5, 3)])
def test_isotypic_projectors(n, d):
    projectors = {lam: isotypic_proj(lam, d) for lam in partitions(n)}
    total = np.zeros((d**n, d**n))
    for lam, p in projectors.items():
        assert np.allclose(p @ p, p)
        assert np.isclose(np.trace(p), dim_specht(lam) * dim_weyl(lam, d))
        total += p
    assert np.allclose(total, np.eye(d**n))
    for lam, mu in combinations(projectors, 2):
        assert np.allclose(projectors[lam] @ projectors[mu], 0)


# Jucys-Murphy construction against the class sum


def test_both_algorithms_are_used():
    from schur_weyl.isotypic import _use_jucys_murphy

    assert not _use_jucys_murphy((2, 1))
    assert _use_jucys_murphy((4, 3, 1))


@pytest.mark.parametrize("n, d", [(2, 2), (3, 2), (4, 2), (4, 3), (5, 2), (5, 3), (6, 2)])
def test_jucys_murphy_matches_class_sum(n, d):
    from schur_weyl.isotypic import _class_sum_isotypic, _jucys_murphy_isotypic

    rng = np.random.default_rng(n * 10 + d)
    tensor = rng.normal(size=(d,) * n + (3,)) + 1j * rng.normal(size=(d,) * n + (3,))
    axes = tuple(range(n))
    for lam in partitions(n):
        expected = _class_sum_isotypic(tensor, lam, axes, np.complex128)
        assert np.allclose(_jucys_murphy_isotypic(tensor, lam), expected)


def test_apply_with_scattered_axes_matches_dense_projector():
    from schur_weyl.isotypic import apply_isotypic_proj

    n, d = 6, 2
    rng = np.random.default_rng(1)
    tensor = rng.normal(size=(4, d, d, 5, d, d, d, d))
    axes = (6, 1, 4, 2, 7, 5)  # factor slots in this order, axes 0 and 3 ride along
    for lam in partitions(n):
        projected = apply_isotypic_proj(tensor, lam, axes=axes)
        assert projected.shape == tensor.shape and projected.flags.c_contiguous
        flat = np.moveaxis(tensor, axes, range(n)).reshape(d**n, -1)
        expected = isotypic_proj(lam, d) @ flat
        assert np.allclose(np.moveaxis(projected, axes, range(n)).reshape(d**n, -1), expected)


@pytest.mark.parametrize("n, d", [(8, 2), (6, 3)])
def test_large_projectors_resolve_the_identity(n, d):
    from schur_weyl.isotypic import apply_isotypic_proj

    rng = np.random.default_rng(2)
    tensor = rng.normal(size=(d,) * n)
    parts = {lam: apply_isotypic_proj(tensor, lam) for lam in partitions(n)}
    assert np.allclose(sum(parts.values()), tensor)
    for lam, part in parts.items():
        assert np.allclose(apply_isotypic_proj(part, lam), part)
        if len(lam) > d:
            assert np.allclose(part, 0)


def test_trailing_zeros_in_lam():
    from schur_weyl.isotypic import apply_isotypic_proj

    tensor = np.random.default_rng(3).normal(size=(2,) * 6)
    assert np.allclose(apply_isotypic_proj(tensor, (4, 2, 0)), apply_isotypic_proj(tensor, (4, 2)))
    assert np.allclose(isotypic_proj((4, 2, 0), 2), isotypic_proj((4, 2), 2))


def test_input_is_not_modified():
    from schur_weyl.isotypic import apply_isotypic_proj

    tensor = np.random.default_rng(4).normal(size=(2,) * 7)
    copy = tensor.copy()
    apply_isotypic_proj(tensor, (4, 2, 1))
    assert np.array_equal(tensor, copy)
