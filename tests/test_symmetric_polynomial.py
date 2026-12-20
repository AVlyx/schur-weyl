from fractions import Fraction
from functools import reduce

import numpy as np
import pytest

from schur_weyl import SymmetricPolynomial
from schur_weyl.isotypic import _perm_index_map
from schur_weyl.symmetric_functions import (
    h_0_to_k,
    monomial_symmetric,
    power_sum,
    schur_polynomial,
)
from schur_weyl.young_diagrams import partitions

SP = SymmetricPolynomial


def _point(seed=0, n=4):
    return np.random.default_rng(seed).dirichlet(np.ones(n))


def _density_matrix(d, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = X @ X.conj().T
    return rho / np.trace(rho).real


def test_construction_merges_and_orders():
    P = SP({(1, 1): 2, (2,): 1, (2, 0): 1, (): 0, (3,): 0})
    assert P.coefficients == {(2,): 2, (1, 1): 2}
    assert list(SP({(1, 1, 1): 1, (): 1, (3,): 1, (2, 1): 1}).coefficients) == [(), (3,), (2, 1), (1, 1, 1)]
    assert SP().coefficients == {} and SP().degree == 0
    with pytest.raises(ValueError):
        SP({(1, 2): 1})


@pytest.mark.parametrize("n", range(6))
def test_constructors_match_evaluation(n):
    x = _point(n)
    h = h_0_to_k(n, list(x))
    for mu in partitions(n):
        assert np.isclose(SP.from_power_sums({mu: 1})(x), power_sum(mu, list(x)))
        assert np.isclose(SP.from_monomials({mu: 1})(x), monomial_symmetric(mu, list(x)))
        assert np.isclose(SP.from_elementary({mu: 1})(x), np.prod([monomial_symmetric((1,) * p, list(x)) for p in mu]))
        assert np.isclose(SP.from_complete({mu: 1})(x), np.prod([h[p] for p in mu]))
        assert np.isclose(SP.schur(mu)(x), schur_polynomial(mu, list(x)))


def test_properties():
    P = SP({(): 1, (3, 1): 2, (1, 1, 1): -1})
    assert (P.degree, P.max_height) == (4, 3)
    assert not P.is_homogeneous()
    assert SP.schur((2, 1)).is_homogeneous() and SP.constant(3).is_homogeneous()


def test_values_and_call():
    P = SP.from_power_sums({(): 1, (2,): -1})
    points = np.random.default_rng(1).dirichlet(np.ones(3), size=(4, 5))
    values = P.values(points)
    assert values.shape == (4, 5)
    assert np.allclose(values, 1 - (points**2).sum(axis=-1))
    assert P([1.0, 0.0, 0.0]) == 0.0
    assert SP().values(points).shape == (4, 5)
    with pytest.raises(ValueError):
        P(points)
    assert isinstance(SP({(1,): 1j})([1.0, 2.0]), complex)


def test_arithmetic():
    x = _point(2)
    P = SP.from_power_sums({(2,): 1})
    Q = SP.schur((2, 1)) - 3
    assert np.isclose((P + Q)(x), P(x) + Q(x))
    assert np.isclose((P - Q)(x), P(x) - Q(x))
    assert np.isclose((2 - P)(x), 2 - P(x))
    assert np.isclose((P * Q)(x), P(x) * Q(x))
    assert np.isclose((P**3)(x), P(x) ** 3)
    assert np.isclose((P / 4)(x), P(x) / 4)
    assert np.isclose((-P)(x), -P(x))
    assert P**0 == 1 and P - P == SP() and 0 * P == SP()
    assert SP.schur((1,)) * SP.schur((1,)) == SP({(2,): 1, (1, 1): 1})


def test_exact_coefficients_stay_exact():
    P = SP({(2,): Fraction(1, 3), (1, 1): 2})
    product = P * P
    assert all(isinstance(c, (int, Fraction)) for c in product.coefficients.values())
    # s_2 s_2 and s_11 s_11 each contain s_22 once, s_2 s_11 does not
    assert product.coefficients[(2, 2)] == Fraction(1, 9) + 4
    assert np.isclose(product(_point(3)), P(_point(3)) ** 2)


def test_homogenize():
    P = SP({(): 1, (2,): -1, (1, 1): 1})
    x = _point(4)
    for m in (2, 3, 5):
        H = P.homogenize(m)
        assert H.is_homogeneous() and H.degree == m
        assert np.isclose(H(x), P(x))
    assert P.homogenize() == SP({(1, 1): 2})
    with pytest.raises(ValueError):
        P.homogenize(1)


def test_equality_hash_repr_str():
    P = SP.from_power_sums({(): 1, (2,): -1})
    assert P == SP({(): 1, (2,): -1, (1, 1): 1})
    assert hash(P) == hash(SP({(1, 1): 1, (2,): -1, (): 1}))
    assert P != SP.schur((2,)) and SP.constant(2) == 2
    assert repr(P) == "SymmetricPolynomial({(): 1, (2,): -1, (1, 1): 1})"
    assert str(P) == "1 - s2 + s11"
    assert str(-P) == "-1 + s2 - s11"
    assert str(SP()) == "0"
    assert str(SP({(10, 1): 2})) == "2*s(10, 1)"


@pytest.mark.parametrize("d", [2, 3])
def test_observable_trace_identity(d):
    rho = _density_matrix(d)
    spectrum = np.linalg.eigvalsh(rho)
    P = SP.from_power_sums({(3,): 2, (1,): 1}) - 0.5 * SP.schur((2, 1)) + SP.schur((1, 1, 1))
    for copies in (3, 4):
        O = P.observable(d, copies)
        assert np.isclose(np.trace(O @ reduce(np.kron, [rho] * copies)), P(spectrum))
    with pytest.raises(ValueError):
        P.observable(d, 2)


def test_observable_symmetries():
    d, n = 2, 3
    P = SP.from_power_sums({(2,): 1, (1, 1, 1): -2})  # mixed degrees: p_2 acts on the first two copies
    O = P.observable(d, n)
    assert np.allclose(O, O.T)
    G = reduce(np.kron, [np.random.default_rng(5).normal(size=(d, d))] * n)
    assert np.allclose(G @ O, O @ G)
    swap_first_two = np.eye(d**n)[_perm_index_map((1, 0, 2), d)]
    cycle = np.eye(d**n)[_perm_index_map((1, 2, 0), d)]
    assert np.allclose(swap_first_two @ O, O @ swap_first_two)
    assert not np.allclose(cycle @ O, O @ cycle)
    # homogenized: the same expectations, and invariant under every permutation of the copies
    H = P.homogenize(n).observable(d, n)
    assert np.allclose(cycle @ H, H @ cycle)
    rho = _density_matrix(d, seed=7)
    rho_n = reduce(np.kron, [rho] * n)
    assert np.isclose(np.trace(H @ rho_n), np.trace(O @ rho_n))


def test_apply_matches_observable():
    d = 2
    P = SP.from_power_sums({(2,): 1, (): 0.5}) + SP.schur((2, 1)) + SP.schur((1, 1, 1))  # the last is 0 for d = 2
    rng = np.random.default_rng(6)
    psi = rng.normal(size=(d, d, d)) + 1j * rng.normal(size=(d, d, d))
    assert np.allclose(P.apply(psi).reshape(-1), P.observable(d) @ psi.reshape(-1))
    # copies on scattered axes, with a batch axis in between
    batched = rng.normal(size=(d, 4, d, d))
    moved = np.moveaxis(batched, 1, -1).reshape(d**3, 4)
    expected = np.moveaxis((P.observable(d, 3) @ moved).reshape(d, d, d, 4), -1, 1)
    assert np.allclose(P.apply(batched, axes=(0, 2, 3)), expected)
    with pytest.raises(ValueError):
        P.apply(batched, axes=(0, 2))


@pytest.mark.parametrize(
    "coefficient, dtype",
    [
        (Fraction(1, 3), np.float64),
        (10**30, np.float64),  # beyond int64
        (np.float32(0.25), np.float64),
        (np.complex64(1 - 2j), np.complex128),
    ],
)
def test_operators_accept_any_coefficient_type(coefficient, dtype):
    d = 2
    P = SP({(2,): coefficient, (1, 1): 1})
    reference = SP({(2,): complex(coefficient) if np.iscomplexobj(coefficient) else float(coefficient), (1, 1): 1})
    O = P.observable(d)
    assert O.dtype == dtype
    assert np.allclose(O, reference.observable(d))
    psi = np.random.default_rng(8).normal(size=(d, d))
    applied = P.apply(psi)
    assert applied.dtype == dtype
    assert np.allclose(applied, reference.apply(psi))
    assert np.isclose(P([0.6, 0.4]), reference([0.6, 0.4]))


def test_hash_agrees_with_equality_to_numbers():
    for value in (0, 1, -3, 2.5, Fraction(1, 2), 1 + 2j):
        P = SP.constant(value)
        assert P == value and hash(P) == hash(value)
    assert len({SP.constant(1), 1, SP({(): Fraction(1)})}) == 1
    assert SP.constant(1) in {1.0} and SP() in {0: "zero"}
