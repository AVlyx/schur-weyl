"""The inverse Schur transform and the irreducible representations of GL_d."""

import numpy as np
import pytest

from schur_weyl import (
    apply_inverse_schur_transform,
    apply_isotypic_proj,
    apply_schur_transform,
    dim_specht,
    dim_weyl,
    gl_irrep,
    partitions,
    schur_polynomial,
    schur_transform_matrix,
)
from schur_weyl.isotypic import _perm_index_map
from schur_weyl.young_orthonormal import young_orthogonal

CASES = [(1, 3), (2, 1), (2, 4), (3, 3), (3, 5), (4, 4), (2, 7)]


def _random(shape, seed=0, complex_=True):
    rng = np.random.default_rng(seed)
    real = rng.normal(size=shape)
    return real + 1j * rng.normal(size=shape) if complex_ else real


def _tensor_power_on(g, psi):
    """g^{otimes n} psi, for psi with n axes."""
    for axis in range(psi.ndim):
        psi = np.moveaxis(np.tensordot(g, psi, axes=(1, axis)), 0, axis)
    return psi


# ------------------------------------------------------------ inverse


@pytest.mark.parametrize("d, n", CASES)
def test_inverse_matches_the_matrix(d, n):
    # arbitrary blocks, not the image of a tensor computed by the forward transform
    flat = _random(d**n)
    blocks, start = {}, 0
    for lam in partitions(n, max_height=d):
        shape = (dim_weyl(lam, d), dim_specht(lam))
        blocks[lam] = flat[start : start + shape[0] * shape[1]].reshape(shape)
        start += shape[0] * shape[1]
    assert start == d**n
    psi = apply_inverse_schur_transform(blocks, d)
    assert psi.shape == (d,) * n and psi.dtype == np.complex128
    assert np.allclose(psi.reshape(-1), schur_transform_matrix(d, n).T @ flat)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("axes", [(4, 1, 5, 2), (-2, 1, -1, 2)])
def test_round_trip_with_scattered_batch_axes(axes, complex_):
    tensor = _random((3, 2, 2, 5, 2, 2), complex_=complex_)
    back = apply_inverse_schur_transform(apply_schur_transform(tensor, axes=axes), 2, axes=axes)
    assert back.shape == tensor.shape and back.dtype == tensor.dtype
    assert np.allclose(back, tensor)


def test_round_trip_at_larger_n():
    psi = _random((2,) * 12, complex_=False)
    assert np.allclose(apply_inverse_schur_transform(apply_schur_transform(psi), 2), psi)


@pytest.mark.parametrize("d, n", [(2, 5), (3, 4)])
def test_one_block_is_the_isotypic_projection(d, n):
    psi = _random((d,) * n)
    for lam, block in apply_schur_transform(psi).items():
        assert np.allclose(apply_inverse_schur_transform({lam: block}, d), apply_isotypic_proj(psi, lam))


def test_acting_on_the_specht_axis_permutes_the_factors():
    d, n = 3, 5
    psi = _random((d,) * n)
    sigma = tuple(int(i) for i in np.random.default_rng(1).permutation(n))
    blocks = {lam: b @ young_orthogonal(lam, sigma).T for lam, b in apply_schur_transform(psi).items()}
    expected = psi.reshape(-1)[_perm_index_map(sigma, d)]
    assert np.allclose(apply_inverse_schur_transform(blocks, d).reshape(-1), expected)


def test_inverse_edge_cases():
    assert apply_inverse_schur_transform({(): np.full((1, 1), 2.0)}, 3) == 2.0
    empty = apply_schur_transform(np.zeros((2, 2, 0)), axes=(0, 1))
    assert apply_inverse_schur_transform(empty, 2).shape == (2, 2, 0)
    integers = apply_inverse_schur_transform({(1, 0): [[1], [2]]}, 2)  # nested lists, zero part
    assert integers.dtype == np.float64 and integers.tolist() == [1.0, 2.0]


def test_inverse_errors():
    good = apply_schur_transform(np.ones((2, 2, 2)))
    bad_blocks = [
        {},
        {(1, 2): good[(2, 1)]},  # not a partition
        {(2, 1): good[(2, 1)], (2, 1, 0): good[(2, 1)]},  # twice the same
        {(2, 1): good[(2, 1)], (2,): np.ones((3, 1))},  # different n
        {(1, 1, 1): np.ones((0, 1))},  # more than d rows
        {(3,): good[(3,)].T},  # wrong shape
        {(3,): np.ones((4, 1, 5)), (2, 1): np.ones((2, 2, 6))},  # different batches
        {(3,): np.ones(4)},
    ]
    for blocks in bad_blocks:
        with pytest.raises(ValueError):
            apply_inverse_schur_transform(blocks, 2)
    for axes in [(0, 1), (0, 1, 1), (0, 1, 3)]:
        with pytest.raises(ValueError, match="axes"):
            apply_inverse_schur_transform(good, 2, axes=axes)
    with pytest.raises(ValueError):
        apply_inverse_schur_transform(good, 3)  # the blocks are those of d = 2


# ------------------------------------------------------------ GL_d


@pytest.mark.parametrize("d, n", CASES)
def test_gl_irrep_is_the_block_of_the_tensor_power(d, n):
    g, psi = _random((d, d), 1), _random((d,) * n, 2)
    before, after = apply_schur_transform(psi), apply_schur_transform(_tensor_power_on(g, psi))
    for lam in before:
        assert np.allclose(after[lam], gl_irrep(lam, g) @ before[lam])


@pytest.mark.parametrize("d, n", CASES)
def test_gl_irrep_is_a_representation(d, n):
    g, h = _random((d, d), 1), _random((d, d), 2)
    unitary = np.linalg.qr(g)[0]
    for lam in partitions(n, max_height=d):
        size = dim_weyl(lam, d)
        q = gl_irrep(lam, g)
        assert q.shape == (size, size)
        assert np.allclose(gl_irrep(lam, g @ h), q @ gl_irrep(lam, h))
        assert np.allclose(gl_irrep(lam, np.eye(d)), np.eye(size))
        assert np.allclose(gl_irrep(lam, g.conj().T), q.conj().T)
        assert np.isclose(np.trace(q), schur_polynomial(lam, np.linalg.eigvals(g)))
        u = gl_irrep(lam, unitary)
        assert np.allclose(u @ u.conj().T, np.eye(size))


def test_gl_irrep_special_cases():
    g = _random((3, 3), complex_=False)
    assert np.allclose(gl_irrep((1,), g), g)
    assert np.allclose(gl_irrep((1, 1, 1), g), np.linalg.det(g))
    assert np.allclose(gl_irrep((2, 2, 2), g), np.linalg.det(g) ** 2)
    assert gl_irrep((), g).tolist() == [[1.0]]
    assert gl_irrep((1, 1, 1, 1), g).shape == (0, 0)
    assert gl_irrep((2, 1), g).dtype == np.float64 and gl_irrep((2, 1), g + 0j).dtype == np.complex128
    projector = np.diag([1, 0, 0])  # singular, and an integer matrix
    assert np.isclose(np.trace(gl_irrep((2, 1), projector)), 0) and np.isclose(np.trace(gl_irrep((3,), projector)), 1)


def test_gl_irrep_errors():
    for bad in [np.ones((2, 3)), np.ones(3), np.ones((0, 0)), 1.0]:
        with pytest.raises(ValueError, match="square"):
            gl_irrep((2, 1), bad)
    with pytest.raises(ValueError, match="not a partition"):
        gl_irrep((1, 2), np.eye(2))
