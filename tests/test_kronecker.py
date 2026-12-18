from fractions import Fraction
from math import prod

import pytest

from schur_weyl.character import character
from schur_weyl.dimensions import dim_specht
from schur_weyl.kronecker import kronecker_coefficient
from schur_weyl.symmetric_group import _z_for_permutation_conjugacy_class_size
from schur_weyl.young_diagrams import partition_conjugate, partitions


def reference_kronecker(*lams):
    """sum_rho prod_i chi^{lam_i}(rho) / z_rho, straight from the definition."""
    n = sum(lams[0])
    total = sum(Fraction(prod(character(lam, rho) for lam in lams), _z_for_permutation_conjugacy_class_size(rho)) for rho in partitions(n))
    assert total.denominator == 1
    return int(total)


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_matches_definition(n):
    ps = list(partitions(n))
    for a in ps:
        for b in ps:
            for c in ps:
                assert kronecker_coefficient(a, b, c) == reference_kronecker(a, b, c)


@pytest.mark.parametrize("n", [5, 7])
def test_trivial_and_sign(n):
    trivial, sign = (n,), (1,) * n
    for lam in partitions(n):
        for mu in partitions(n):
            assert kronecker_coefficient(lam, mu, trivial) == (lam == mu)
            assert kronecker_coefficient(lam, mu, sign) == (mu == partition_conjugate(lam))


@pytest.mark.parametrize("n", [6, 8])
def test_dimensions_add_up(n):
    """S^lam (x) S^mu = (+)_nu g(lam, mu, nu) S^nu, so the dimensions match."""
    ps = list(partitions(n))
    for lam in ps:
        for mu in ps:
            total = sum(kronecker_coefficient(lam, mu, nu) * dim_specht(nu) for nu in ps)
            assert total == dim_specht(lam) * dim_specht(mu)


def test_symmetric_and_exact_at_large_n():
    lams = ((10, 6, 4), (8, 7, 5), (12, 5, 2, 1))
    g = kronecker_coefficient(*lams)
    assert isinstance(g, int) and g > 0
    assert g == kronecker_coefficient(*reversed(lams))


def test_errors():
    with pytest.raises(ValueError):
        kronecker_coefficient()
    with pytest.raises(ValueError):
        kronecker_coefficient((2, 1), (2,))


def test_trailing_zeros_are_ignored():
    assert kronecker_coefficient((2, 1, 0), (2, 1), (3,)) == 1
