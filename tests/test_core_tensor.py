"""The compiled tensor kernels agree with the numpy reference.

Each test runs a routine once with the extension and once with `_backend.core` set to None,
which sends it down the pure-Python path. Skipped when the extension is not loaded.
"""

import itertools

import numpy as np
import pytest

from schur_weyl import _backend
from schur_weyl.isotypic import _jucys_murphy_apply, _jucys_murphy_isotypic
from schur_weyl.schur_transform import (
    _jucys_murphy_projection,
    _packed_layout,
    _row_reading_tableau,
    _schur_transform_dense,
    _tableau_walk,
    _weight_spaces,
    apply_inverse_schur_transform,
    apply_schur_transform,
)
from schur_weyl.young_diagrams import _partitions_python
from schur_weyl.young_orthonormal import (
    _swap_entries,
    _young_generator_data,
    axial_distance,
    syt_basis,
    young_orthogonal,
)

if _backend.core is None:
    pytest.skip(f"compiled extension not loaded: {_backend.unavailable_reason}", allow_module_level=True)
core = _backend.core

SHAPES = [lam for n in range(1, 8) for lam in _partitions_python(n, n, n, 0)]


def _rng(seed=0):
    return np.random.default_rng(seed)


@pytest.fixture
def python_path(monkeypatch):
    """Run the code under test without the extension."""
    monkeypatch.setattr(_backend, "core", None)


# ------------------------------------------------------------ Young's orthogonal form


@pytest.mark.parametrize("lam", SHAPES + [(4, 3, 2, 1)])
def test_young_generators(lam):
    axial, partner = core.young_generators(lam)
    basis = syt_basis(lam)
    index = {T: a for a, T in enumerate(basis)}
    n = sum(lam)
    assert axial.shape == partner.shape == (n - 1, len(basis))
    for b, T in enumerate(basis):
        for k in range(1, n):
            delta = axial_distance(T, k)
            assert axial[k - 1, b] == delta
            assert partner[k - 1, b] == (b if abs(delta) == 1 else index[_swap_entries(T, k)])


def test_young_generators_of_tiny_shapes():
    for lam, f in [((), 1), ((1,), 1)]:
        axial, partner = core.young_generators(lam)
        assert axial.shape == partner.shape == (0, f)


@pytest.mark.parametrize("lam", [(3, 2), (3, 2, 1), (4, 2, 1), (2, 2, 2)])
def test_orthogonal_product_matches_numpy(lam, monkeypatch):
    n = sum(lam)
    sigmas = [tuple(_rng(seed).permutation(n)) for seed in range(5)] + [tuple(range(n - 1, -1, -1))]
    compiled = [young_orthogonal(lam, sigma) for sigma in sigmas]
    monkeypatch.setattr(_backend, "core", None)
    for sigma, matrix in zip(sigmas, compiled):
        assert np.allclose(matrix, young_orthogonal(lam, sigma), atol=1e-12)


def test_orthogonal_product_rejects_bad_input():
    diag, off = np.ones((2, 3)), np.zeros((2, 3))
    partner = np.tile(np.arange(3), (2, 1))
    assert np.array_equal(core.orthogonal_product(diag, off, partner, [0, 1]), np.eye(3))
    with pytest.raises(ValueError):
        core.orthogonal_product(diag, off, partner, [2])  # no generator s_3
    with pytest.raises(ValueError):
        core.orthogonal_product(diag, off, partner + 5, [0])
    with pytest.raises(ValueError):
        young_orthogonal((2, 1), (0, 1, 3, 2))  # sigma moves more points than lam has cells


# ------------------------------------------------------------ isotypic projection


@pytest.mark.parametrize(
    "shape,k",
    [((2,) * 6, k) for k in range(1, 6)]
    + [((3,) * 4 + (5,), k) for k in range(1, 4)]
    + [((2,) * 12, 11), ((4, 4, 4, 2, 3), 2)],
)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_jucys_murphy_apply_is_exact(shape, k, dtype):
    w = _rng().normal(size=shape).astype(dtype)
    if dtype is np.complex128:
        w += 1j * _rng(1).normal(size=shape)
    # The same terms are added in the same order as numpy does, so the results are identical.
    assert np.array_equal(core.jucys_murphy_apply(w, k), _jucys_murphy_apply(w, k))


def test_jucys_murphy_apply_rejects_bad_input():
    w = np.zeros((2, 2, 3))
    with pytest.raises(ValueError):
        core.jucys_murphy_apply(w, 0)
    with pytest.raises(ValueError):
        core.jucys_murphy_apply(w, 2)  # factor 2 has length 3, not 2
    with pytest.raises(ValueError):
        core.jucys_murphy_apply(w, 3)  # not enough axes


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_linear_combination(dtype):
    arrays = [_rng(seed).normal(size=(3, 4)).astype(dtype) for seed in range(3)]
    coefficients = [0.5, -2.0, 3.0]
    expected = sum(c * a for c, a in zip(coefficients, arrays))
    assert np.allclose(core.linear_combination(coefficients, arrays), expected)
    out = np.ones((3, 4), dtype=dtype)
    assert core.linear_combination(coefficients, arrays, out) is None
    assert np.allclose(out, 1 + expected)
    with pytest.raises(ValueError):
        core.linear_combination([1.0], arrays)
    with pytest.raises(ValueError):
        core.linear_combination([1.0], [np.zeros(5, dtype=dtype)], np.zeros(4, dtype=dtype))


@pytest.mark.parametrize("lam,d", [((3, 2), 2), ((2, 2, 1), 3), ((4, 1, 1), 3), ((3, 3, 2), 2)])
@pytest.mark.parametrize("complex_input", [False, True])
def test_jucys_murphy_isotypic_matches_numpy(lam, d, complex_input, monkeypatch):
    n = sum(lam)
    tensor = _rng().normal(size=(3,) + (d,) * n)
    if complex_input:
        tensor = tensor + 1j * _rng(1).normal(size=tensor.shape)
    tensor = np.moveaxis(tensor, 0, -1)  # a batch axis last, as a non-contiguous view
    assert not tensor.flags.c_contiguous
    compiled = _jucys_murphy_isotypic(tensor, lam)
    monkeypatch.setattr(_backend, "core", None)
    assert np.allclose(compiled, _jucys_murphy_isotypic(tensor, lam), atol=1e-12)


# ------------------------------------------------------------ Schur transform


@pytest.mark.parametrize("lam,d", [((3, 1), 2), ((2, 2, 1), 3), ((3, 2, 1), 3), ((4, 2), 3)])
def test_jucys_murphy_projection_matches_numpy(lam, d, monkeypatch):
    n = sum(lam)
    T0 = _row_reading_tableau(lam)
    _, spaces = _weight_spaces(d, n)
    for content, words in spaces.items():
        vectors = _rng().normal(size=(len(words), 3))
        compiled = _jucys_murphy_projection(vectors, T0, d, content)
        with monkeypatch.context() as patch:
            patch.setattr(_backend, "core", None)
            reference = _jucys_murphy_projection(vectors, T0, d, content)
        assert np.allclose(compiled, reference, atol=1e-12)


@pytest.mark.parametrize("d,n", [(2, 1), (2, 4), (3, 3), (3, 5), (2, 7), (4, 4)])
def test_schur_transform_matches_numpy(d, n, monkeypatch):
    compiled = _schur_transform_dense.__wrapped__(d, n)  # bypass the cache
    monkeypatch.setattr(_backend, "core", None)
    reference = _schur_transform_dense.__wrapped__(d, n)
    assert compiled.keys() == reference.keys()
    for lam in compiled:
        assert np.allclose(compiled[lam], reference[lam], atol=1e-13)


@pytest.mark.parametrize("d,n", [(2, 5), (3, 4), (3, 6)])
@pytest.mark.parametrize("batch", [(), (4,), (2, 3)])
@pytest.mark.parametrize("complex_input", [False, True])
def test_apply_schur_transform_matches_numpy(d, n, batch, complex_input, monkeypatch):
    tensor = _rng().normal(size=(d,) * n + batch)
    if complex_input:
        tensor = tensor + 1j * _rng(1).normal(size=tensor.shape)
    axes = tuple(range(n))
    compiled = apply_schur_transform(tensor, axes)
    monkeypatch.setattr(_backend, "core", None)
    reference = apply_schur_transform(tensor, axes)
    for lam in compiled:
        assert compiled[lam].dtype == reference[lam].dtype
        assert np.allclose(compiled[lam], reference[lam], atol=1e-12)


@pytest.mark.parametrize("d,n", [(2, 1), (2, 5), (3, 4), (3, 6)])
@pytest.mark.parametrize("batch", [(), (4,), (2, 3), (0,)])
@pytest.mark.parametrize("complex_input", [False, True])
def test_apply_inverse_schur_transform_matches_numpy(d, n, batch, complex_input, monkeypatch):
    blocks = {}
    for seed, lam in enumerate(_partitions_python(n, n, d, 0)):
        shape = (len(_packed_layout(lam, d)[2]), len(syt_basis(lam))) + batch
        blocks[lam] = _rng(seed).normal(size=shape)
        if complex_input:
            blocks[lam] = blocks[lam] + 1j * _rng(seed + 100).normal(size=shape)
    compiled = apply_inverse_schur_transform(blocks, d)
    # Fortran-ordered blocks are converted for the kernel
    fortran = apply_inverse_schur_transform({lam: np.asfortranarray(b) for lam, b in blocks.items()}, d)
    assert np.array_equal(fortran, compiled)
    monkeypatch.setattr(_backend, "core", None)
    reference = apply_inverse_schur_transform(blocks, d)
    assert compiled.dtype == reference.dtype and compiled.shape == reference.shape
    assert np.allclose(compiled, reference, atol=1e-12)


def test_inverse_kernel_rejects_malformed_input():
    lam, d = (2, 1), 3
    _, _, starts, moves, v0 = _packed_layout(lam, d)
    index, depth, ks, rs = _tableau_walk(lam)
    blocks = np.ones((len(starts), len(index), 2))
    assert core.schur_apply_inverse(v0, moves, index, depth, ks, rs, starts, blocks).shape == (len(v0), 2)
    leaves_column = moves.copy()
    leaves_column[0, 0] = len(v0) - 1  # a valid entry, but of the last column
    bad = [
        (v0, leaves_column, index, depth, ks, rs, starts, blocks),
        (v0, moves + len(v0), index, depth, ks, rs, starts, blocks),
        (v0, moves, index + len(index), depth, ks, rs, starts, blocks),
        (v0, moves, index, depth, ks + 5, rs, starts, blocks),
        (v0, moves, index, depth, ks, rs, starts + len(v0), blocks),
        (v0, moves, index, depth, ks, rs, starts, blocks[1:]),
        (v0, moves, index, depth, ks, rs, starts, blocks[:, :1].copy()),
        (v0, moves, index, depth, ks, rs, starts, blocks[..., 0].copy()),
    ]
    for args in bad:
        with pytest.raises(ValueError):
            core.schur_apply_inverse(*args)


def test_float32_input_takes_the_numpy_path_with_the_same_result():
    tensor = _rng().normal(size=(3,) * 4).astype(np.float32)
    blocks = apply_schur_transform(tensor)
    as_float64 = apply_schur_transform(tensor.astype(np.float64))
    for lam in blocks:
        assert np.allclose(blocks[lam], as_float64[lam])


def test_schur_kernels_reject_malformed_walks():
    lam, d = (2, 1), 2
    rows, cols, starts, moves, v0 = _packed_layout(lam, d)
    index, depth, ks, rs = _tableau_walk(lam)
    f = len(index)
    good = core.schur_dense(v0, moves, index, depth, ks, rs, rows, cols, f, d**3, len(starts))
    assert good.shape == (f, d**3, len(starts))
    bad_walks = [
        (index + f, depth, ks, rs),  # tableau index out of range
        (index, depth + 1, ks, rs),  # the root must be at depth 0
        (index, depth, ks + 5, rs),  # no such generator
        (index, depth, ks, rs * 0 + 1.0),  # |r| must be below 1
    ]
    for walk in bad_walks:
        with pytest.raises(ValueError):
            core.schur_dense(v0, moves, *walk, rows, cols, f, d**3, len(starts))
    with pytest.raises(ValueError):
        core.schur_dense(v0, moves + len(v0), index, depth, ks, rs, rows, cols, f, d**3, len(starts))
    with pytest.raises(ValueError):
        core.schur_dense(v0, moves, index, depth, ks, rs, rows + d**3, cols, f, d**3, len(starts))
    psi = np.zeros((len(v0) + 1, 1))
    with pytest.raises(ValueError):
        core.schur_apply(v0, moves, index, depth, ks, rs, starts, f, psi)


def test_tableau_walk_visits_every_tableau_once():
    for lam in [(3, 2), (3, 2, 1), (4, 2, 1)]:
        index, depth, _, _ = _tableau_walk(lam)
        assert sorted(index.tolist()) == list(range(len(syt_basis(lam))))
        assert depth[0] == 0 and all(0 < b <= a + 1 for a, b in itertools.pairwise(depth.tolist()) if b)


def test_generator_data_comes_from_the_kernel():
    axial, partner = _young_generator_data((3, 2))
    expected_axial, expected_partner = core.young_generators((3, 2))
    assert np.array_equal(axial, expected_axial) and np.array_equal(partner, expected_partner)
