"""The compiled kernels agree with the pure-Python reference, output for output and in order.

Skipped when the extension is not loaded; test_backend checks that it is whenever it should be.
"""

import itertools
from math import factorial

import numpy as np
import pytest

from schur_weyl import _backend
from schur_weyl.character import _character
from schur_weyl.dimensions import dim_specht
from schur_weyl.kronecker import _class_sizes
from schur_weyl.tableaux import (
    _kostka_matrix_python,
    _semi_standard_young_tableau_by_content_python,
    _semi_standard_young_tableau_python,
    _standard_young_tableaux_python,
    _unitriangular_inverse,
)
from schur_weyl.young_diagrams import _partitions_python

if _backend.core is None:
    pytest.skip(f"compiled extension not loaded: {_backend.unavailable_reason}", allow_module_level=True)
core = _backend.core


def _shapes(max_n):
    return [lam for n in range(max_n + 1) for lam in _partitions_python(n, n, n, 0)]


def test_partitions_with_every_bound():
    for k, max_part, min_height, max_height in itertools.product(range(-1, 11), repeat=4):
        expected = list(_partitions_python(k, max_part, max_height, min_height))
        assert list(core.partitions(k, max_part, min_height, max_height)) == expected


def test_partitions_count_and_laziness():
    assert sum(1 for _ in core.partitions(40, 40, 0, 40)) == 37338
    # The iterator is lazy: the first partition of a huge k comes at once.
    assert next(core.partitions(10**15, 10**15, 0, 10**15)) == (10**15,)


@pytest.mark.parametrize("n", range(12))
def test_character_table_and_rows(n):
    ps = list(_partitions_python(n, n, n, 0))
    expected = [[_character(lam, mu) for mu in ps] for lam in ps]
    table = core.character_table(n)
    assert table.dtype == np.int64
    assert table.tolist() == expected
    for lam, row in zip(ps, expected):
        assert core.character_row(lam).tolist() == row


def test_character_row_at_the_int64_limit():
    # The largest f^lam of S_35 is within 20% of 2^63. Its row is still exact: its norm, summed
    # with Python ints over the conjugacy classes, is n! (row orthogonality).
    n = core.MAX_CHARACTER_N
    lam = (9, 7, 6, 4, 3, 2, 2, 1, 1)
    row = [int(x) for x in core.character_row(lam)]
    assert row[-1] == dim_specht(lam) > 7 * 10**18  # the identity class comes last
    assert sum(size * chi * chi for size, chi in zip(_class_sizes(n), row)) == factorial(n)


def test_character_size_errors():
    for n in (-1, core.MAX_CHARACTER_N + 1):
        with pytest.raises(ValueError):
            core.character_table(n)
    with pytest.raises(ValueError):
        core.character_row((1, 2))
    with pytest.raises(ValueError):
        core.character_row((core.MAX_CHARACTER_N + 1,))


@pytest.mark.parametrize("n", range(14))
def test_kostka_and_inverse(n):
    ps = tuple(_partitions_python(n, n, n, 0))
    expected = _kostka_matrix_python(ps)
    table = core.kostka_matrix(n)
    assert table.tolist() == [list(row) for row in expected]
    inverse = core.unitriangular_inverse(table)
    exact = _unitriangular_inverse(expected, object)
    assert inverse is not None and exact is not None
    assert inverse.tolist() == exact.tolist()


def test_unitriangular_inverse_overflow_and_errors():
    fits = np.array([[1, 2**61], [0, 1]], dtype=np.int64)
    assert core.unitriangular_inverse(fits).tolist() == [[1, -(2**61)], [0, 1]]
    # The (0, 2) entry of the inverse is 2^64: no int64 answer, so the caller falls back.
    overflows = np.array([[1, 2**62, 0], [0, 1, 4], [0, 0, 1]], dtype=np.int64)
    assert core.unitriangular_inverse(overflows) is None
    with pytest.raises(ValueError):
        core.unitriangular_inverse(np.array([[1, 0], [1, 1]], dtype=np.int64))
    with pytest.raises(ValueError):
        core.unitriangular_inverse(np.array([[2, 0], [0, 1]], dtype=np.int64))
    with pytest.raises(ValueError):
        core.unitriangular_inverse(np.ones((2, 3), dtype=np.int64))


@pytest.mark.parametrize("lam", _shapes(8))
def test_standard_young_tableaux(lam):
    assert list(core.standard_young_tableaux(lam)) == list(_standard_young_tableaux_python(lam))


@pytest.mark.parametrize("lam", _shapes(7))
def test_semistandard_young_tableaux(lam):
    for d in range(5):
        assert list(core.semi_standard_young_tableaux(lam, d)) == list(_semi_standard_young_tableau_python(lam, d))


@pytest.mark.parametrize("lam", _shapes(6))
def test_semistandard_young_tableaux_by_content(lam):
    for d in range(4):
        for content in itertools.product(range(-1, 4), repeat=d):
            expected = list(_semi_standard_young_tableau_by_content_python(lam, content))
            assert list(core.semi_standard_young_tableaux_by_content(lam, list(content))) == expected


def test_tableaux_reject_non_partitions():
    for lam in [(1, 2), (2, 0), (-1,)]:
        with pytest.raises(ValueError):
            core.standard_young_tableaux(lam)
        with pytest.raises(ValueError):
            core.semi_standard_young_tableaux(lam, 3)


def test_public_functions_route_odd_input_to_python():
    # The kernels only take partitions in normal form with parts that fit in a C int.
    assert _backend.core_partition((2, 1)) == (2, 1)
    assert _backend.core_partition([3, 3, 1]) == (3, 3, 1)
    for odd in [(2, 0), (1, 2), (2.0, 1), (True,), 5, (2**31,)]:
        assert _backend.core_partition(odd) is None
