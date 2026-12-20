import numpy as np
import pytest

from schur_weyl.character import character
from schur_weyl.dimensions import dim_specht, dim_weyl
from schur_weyl.symmetric_functions import (
    _jacobi_trudi,
    complete_in_schur_basis,
    elementary_in_schur_basis,
    h_0_to_k,
    littlewood_richardson,
    littlewood_richardson_coefficient,
    monomial_in_schur_basis,
    monomial_symmetric,
    power_sum,
    power_sum_in_schur_basis,
    schur_polynomial,
    schur_polynomials,
)
from schur_weyl.tableaux import kostka
from schur_weyl.young_diagrams import partitions


@pytest.mark.parametrize("n", range(1, 7))
def test_power_sum_expands_over_characters(n):
    xs = list(np.random.default_rng(0).random(4))
    for mu in partitions(n):
        expansion = sum(character(lam, mu) * schur_polynomial(lam, xs) for lam in partitions(n))
        assert np.isclose(power_sum(mu, xs), expansion)


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("n", range(1, 7))
def test_schur_at_all_ones_is_weyl_dim(n, d):
    for lam in partitions(n):
        assert np.isclose(schur_polynomial(lam, [1.0] * d), dim_weyl(lam, d))


@pytest.mark.parametrize("n", range(1, 7))
def test_schur_expands_over_monomials(n):
    xs = list(np.random.default_rng(1).random(4))
    for lam in partitions(n):
        expansion = sum(kostka(lam, mu) * monomial_symmetric(mu, xs) for mu in partitions(n))
        assert np.isclose(schur_polynomial(lam, xs), expansion)


@pytest.mark.parametrize("n", range(1, 7))
def test_monomial_in_schur_basis(n):
    xs = list(np.random.default_rng(2).random(4))
    for mu in partitions(n):
        expansion = sum(c * schur_polynomial(nu, xs) for c, nu in monomial_in_schur_basis(mu))
        assert np.isclose(monomial_symmetric(mu, xs), expansion)


# ---------------------------------------------------------------------- batched evaluation


def _exact_schur(lam, xs):
    """s_lam(xs) in exact rational arithmetic, from the monomial expansion."""
    from fractions import Fraction

    xs = [Fraction(x) for x in xs]
    return sum(kostka(lam, mu) * monomial_symmetric(mu, xs) for mu in partitions(sum(lam)) if len(mu) <= len(xs))


@pytest.mark.parametrize("n", range(10))
def test_schur_polynomials_accurate_to_rounding(n):
    # The Jacobi-Trudi determinant loses ~1e-10 relative accuracy here; the branching rule must not.
    xs = list(np.random.default_rng(n).dirichlet(np.ones(5)))
    lams = list(partitions(n, max_height=5))
    for lam, value in zip(lams, schur_polynomials(lams, xs)):
        exact = float(_exact_schur(lam, xs))
        assert abs(value - exact) <= 1e-14 * abs(exact)


def test_schur_polynomials_shapes_and_mixed_sizes():
    rng = np.random.default_rng(3)
    points = rng.random((4, 5, 3))
    lams = [(2, 1), (), (3,), (1, 1, 1, 1), (1, 1, 1)]
    out = schur_polynomials(lams, points)
    assert out.shape == (4, 5, len(lams))
    for index in np.ndindex(4, 5):
        for i, lam in enumerate(lams):
            assert np.isclose(out[index][i], _jacobi_trudi(lam, list(points[index])))
    assert np.all(out[..., 1] == 1.0)
    assert np.all(out[..., 3] == 0.0)  # four rows, three variables
    assert schur_polynomials([], points).shape == (4, 5, 0)
    assert schur_polynomials([(2,)], np.zeros((2, 0))).tolist() == [[0.0], [0.0]]
    assert schur_polynomials([()], np.zeros((2, 0))).tolist() == [[1.0], [1.0]]


def test_schur_polynomials_complex_and_errors():
    # s_(2,1)(x1, x2) = x1 x2 (x1 + x2)
    assert schur_polynomials([(2, 1)], [1 + 1j, 2])[0] == (1 + 1j) * 2 * (3 + 1j)
    assert isinstance(schur_polynomial((2, 1), [1 + 1j, 2]), complex)
    with pytest.raises(ValueError):
        schur_polynomials([(1, 2)], [1.0, 2.0])
    with pytest.raises(ValueError):
        schur_polynomials([(1,)], 3.0)


def test_schur_polynomials_large_partition_on_many_points():
    # A deep partition, where determinants are hopeless: s_lam(1, ..., 1) = dim_weyl(lam, d).
    lam = (6, 5, 4, 3, 2, 1)
    assert np.isclose(schur_polynomials([lam], np.ones((3, 8)))[:, 0], dim_weyl(lam, 8), rtol=1e-14).all()


# ---------------------------------------------------------------------- bases


@pytest.mark.parametrize("n", range(7))
def test_power_sum_in_schur_basis(n):
    xs = list(np.random.default_rng(4).random(4))
    for mu in partitions(n):
        expansion = sum(c * schur_polynomial(lam, xs) for c, lam in power_sum_in_schur_basis(mu))
        assert np.isclose(power_sum(mu, xs), expansion)
    assert power_sum_in_schur_basis((1, 2)) == power_sum_in_schur_basis((2, 1))  # order of the factors is free


@pytest.mark.parametrize("n", range(7))
def test_elementary_and_complete_in_schur_basis(n):
    xs = list(np.random.default_rng(5).random(4))
    h = h_0_to_k(n, xs)
    for mu in partitions(n):
        e_mu = np.prod([monomial_symmetric((1,) * part, xs) for part in mu])
        h_mu = np.prod([h[part] for part in mu])
        assert np.isclose(e_mu, sum(c * schur_polynomial(lam, xs) for c, lam in elementary_in_schur_basis(mu)))
        assert np.isclose(h_mu, sum(c * schur_polynomial(lam, xs) for c, lam in complete_in_schur_basis(mu)))
    if n:
        assert elementary_in_schur_basis((n,)) == [(1, (1,) * n)]
        assert complete_in_schur_basis((n,)) == [(1, (n,))]


# ---------------------------------------------------------------------- Littlewood-Richardson


def test_littlewood_richardson_known_product():
    # s_21 s_21, the standard example
    assert littlewood_richardson((2, 1), (2, 1)) == [
        (1, (4, 2)),
        (1, (4, 1, 1)),
        (1, (3, 3)),
        (2, (3, 2, 1)),
        (1, (3, 1, 1, 1)),
        (1, (2, 2, 2)),
        (1, (2, 2, 1, 1)),
    ]
    assert littlewood_richardson((3, 2), ()) == [(1, (3, 2))]
    assert littlewood_richardson((), ()) == [(1, ())]


@pytest.mark.parametrize(
    "lam, mu",
    [((1,), (1,)), ((2,), (1, 1)), ((3, 1), (2,)), ((2, 2), (2, 1)), ((3, 2, 1), (2, 1)), ((4, 2), (3, 1, 1)), ((2, 2, 1), (3, 2))],
)
def test_littlewood_richardson_identities(lam, mu):
    from math import comb

    expansion = littlewood_richardson(lam, mu)
    assert expansion == littlewood_richardson(mu, lam)
    n = sum(lam) + sum(mu)
    # the induced representation: sum_nu c f^nu = binom(n, |lam|) f^lam f^mu
    assert sum(c * dim_specht(nu) for c, nu in expansion) == comb(n, sum(lam)) * dim_specht(lam) * dim_specht(mu)
    # GL_d: sum_nu c dim V_nu = dim V_lam dim V_mu
    assert sum(c * dim_weyl(nu, 4) for c, nu in expansion) == dim_weyl(lam, 4) * dim_weyl(mu, 4)
    xs = np.random.default_rng(6).random(n)
    assert np.isclose(
        schur_polynomial(lam, xs) * schur_polynomial(mu, xs), sum(c * schur_polynomial(nu, xs) for c, nu in expansion)
    )
    for c, nu in expansion:
        assert littlewood_richardson_coefficient(lam, mu, nu) == c


def test_littlewood_richardson_pieri_and_coefficient_edges():
    # Pieri: s_lam h_k is the sum of the horizontal strips, each once
    for c, _ in littlewood_richardson((3, 1), (2,)):
        assert c == 1
    assert littlewood_richardson_coefficient((2, 1), (2, 1), (6,)) == 0
    assert littlewood_richardson_coefficient((2, 1), (1,), (5,)) == 0  # wrong size
    with pytest.raises(ValueError):
        littlewood_richardson((1, 2), (1,))


def test_schur_polynomials_more_variables_than_rows():
    # The plan drops shapes that are still unreachable or can no longer reach a target; check
    # targets far shorter than the spectrum, taller than it, and of mixed sizes together.
    xs = list(np.random.default_rng(11).dirichlet(np.ones(9)))
    lams = [(), (1,), (3,), (2, 1), (2, 2), (1, 1, 1), (4, 2, 1), (2,) * 5, (1,) * 9, (1,) * 10, (6, 1, 1, 1)]
    for lam, value in zip(lams, schur_polynomials(lams, xs)):
        exact = float(_exact_schur(lam, xs)) if len(lam) <= len(xs) else 0.0
        assert abs(value - exact) <= 1e-14 * abs(exact)
