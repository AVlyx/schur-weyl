"""Malformed arguments raise a ValueError instead of giving a wrong number."""

import numpy as np
import pytest

import schur_weyl as sw
from schur_weyl import symmetric_group as sg
from schur_weyl import young_orthonormal as yo
from schur_weyl.character import border_strips, character

NOT_PARTITIONS = [(1, 2), (2, 0, 1), (2, -1), (2.5, 1), ("a",), 3, None]

TAKES_A_PARTITION = {
    "partition_conjugate": sw.partition_conjugate,
    "hook_lenght": lambda lam: sw.hook_lenght(lam, 0, 0),
    "cells": sw.cells,
    "majorizes, first": lambda lam: sw.majorizes(lam, (2, 1)),
    "majorizes, second": lambda lam: sw.majorizes((2, 1), lam),
    "addable_corners": sw.addable_corners,
    "removable_corners": sw.removable_corners,
    "is_in_partition": lambda lam: sw.is_in_partition(lam, 0, 0),
    "dim_specht": sw.dim_specht,
    "dim_weyl": lambda lam: sw.dim_weyl(lam, 2),
    "standard_young_tableaux": sw.standard_young_tableaux,
    "semi_standard_young_tableau": lambda lam: sw.semi_standard_young_tableau(lam, 2),
    "semi_standard_young_tableau_by_content": lambda lam: sw.semi_standard_young_tableau_by_content(lam, (2, 1)),
    "kostka": lambda lam: sw.kostka(lam, (2, 1)),
    "border_strips": lambda lam: border_strips(lam, 1),
    "character": lambda lam: character(lam, (2, 1)),
    "kronecker_coefficient": lambda lam: sw.kronecker_coefficient(lam, lam),
    "schur_polynomial": lambda lam: sw.schur_polynomial(lam, [0.5, 0.5]),
    "monomial_in_schur_basis": sw.monomial_in_schur_basis,
    "littlewood_richardson": lambda lam: sw.littlewood_richardson(lam, (1,)),
    "isotypic_proj": lambda lam: sw.isotypic_proj(lam, 2),
    "apply_isotypic_proj": lambda lam: sw.apply_isotypic_proj(np.ones((2, 2, 2)), lam),
    "syt_basis": yo.syt_basis,
    "young_orthogonal_generator": lambda lam: yo.young_orthogonal_generator(lam, 1),
    "young_orthogonal": lambda lam: yo.young_orthogonal(lam, (0, 1, 2)),
    "jucys_murphy": lambda lam: yo.jucys_murphy(lam, 1),
    "jucys_murphy_contents": lambda lam: yo.jucys_murphy_contents(lam, 1),
}


@pytest.mark.parametrize("bad", NOT_PARTITIONS, ids=repr)
@pytest.mark.parametrize("name", TAKES_A_PARTITION)
def test_non_partitions_are_rejected(name, bad):
    with pytest.raises(ValueError, match="not a partition"):
        TAKES_A_PARTITION[name](bad)


def test_equivalent_forms_of_a_partition_are_accepted():
    for lam in [(2, 1), (2, 1, 0), (np.int64(2), np.int64(1)), (2.0, 1.0)]:
        assert sw.dim_specht(lam) == 2
        assert sw.dim_weyl(lam, np.int64(3)) == 8
        assert character(lam, (3, 0)) == -1
        assert list(sw.standard_young_tableaux(lam)) == [((1, 2), (3,)), ((1, 3), (2,))]
        assert list(sw.addable_corners(lam)) == [(0, 2), (1, 1), (2, 0)]
        assert np.array_equal(yo.young_orthogonal(lam, (1, 0, 2)), yo.young_orthogonal((2, 1), (1, 0, 2)))
    assert sw.dim_specht([2, 1]) == 2 and sw.dim_specht(np.array([2, 1])) == 2


@pytest.mark.parametrize("bad", [(0, 0, 0), (1, 2, 3), (0, 1, -1), (0.5, 1, 2), 3], ids=repr)
def test_non_permutations_are_rejected(bad):
    for call in [
        lambda: yo.young_orthogonal((2, 1), bad),
        lambda: sg.permutation_inverse(bad),
        lambda: sg.permutation_cycle_type(bad),
        lambda: sg.permutation_compose(bad, (0, 1, 2)),
        lambda: sg.permutation_compose((0, 1, 2), bad),
    ]:
        with pytest.raises(ValueError, match="not a permutation"):
            call()


def test_permutations_of_the_wrong_size_are_rejected():
    for sigma in [(1, 0), (1, 0, 2, 3), ()]:
        with pytest.raises(ValueError, match="permutation of 3 points"):
            yo.young_orthogonal((2, 1), sigma)
        with pytest.raises(ValueError, match="permutation of 3 points"):
            sg.permutation_compose((0, 1, 2), sigma)


@pytest.mark.parametrize("axes", [(0, 5), (0, -4), (0, 3), (0, 0), (0, -3), (0, 1.5), 1], ids=repr)
def test_bad_axes_are_rejected(axes):
    tensor = np.ones((2, 2, 2))
    for call in [
        lambda: sw.apply_schur_transform(tensor, axes=axes),
        lambda: sw.apply_isotypic_proj(tensor, (2,), axes=axes),
        lambda: sw.SymmetricPolynomial.schur((2,)).apply(tensor, axes=axes),
    ]:
        with pytest.raises(ValueError, match="axes"):
            call()


def test_negative_axes_count_from_the_end():
    tensor = np.random.default_rng(0).normal(size=(3, 2, 2))
    assert np.array_equal(
        sw.apply_isotypic_proj(tensor, (2,), axes=(-1, -2)), sw.apply_isotypic_proj(tensor, (2,), axes=(2, 1))
    )


def test_a_tensor_with_too_few_axes_is_rejected():
    with pytest.raises(ValueError, match="out of range"):
        sw.apply_isotypic_proj(np.ones((2, 2)), (2, 1))
    with pytest.raises(ValueError, match="expected 0 axes"):
        sw.apply_isotypic_proj(np.ones((2, 2)), (), axes=(0,))


@pytest.mark.parametrize("bad", [0, -1, 2.0, "2", None], ids=repr)
def test_bad_dimensions_are_rejected(bad):
    for call in [
        lambda: sw.schur_transform(bad, 2),
        lambda: sw.schur_transform_matrix(bad, 2),
        lambda: sw.symmetric_subspace_isometry(bad, 2),
        lambda: sw.isotypic_proj((2, 1), bad),
        lambda: sw.SymmetricPolynomial.schur((2,)).observable(bad),
    ]:
        with pytest.raises(ValueError, match="integer d >= 1"):
            call()


def test_other_bad_integers_are_rejected():
    for call in [
        lambda: sw.dim_weyl((1, 1), -1),
        lambda: sw.semi_standard_young_tableau((2, 1), -1),
        lambda: sw.schur_transform(2, -1),
        lambda: sw.schur_weyl_measure([0.5, 0.5], -1),
        lambda: border_strips((2, 1), 0),
        lambda: yo.jucys_murphy((2, 1), 0),
        lambda: yo.jucys_murphy((2, 1), 4),
        lambda: yo.jucys_murphy_contents((2, 1), 4),
        lambda: sw.hook_lenght((2, 1), 1, 1),
        lambda: sw.hook_lenght((2, 1), -1, 0),
        lambda: sw.majorizes((2, 1), (2,)),
        lambda: sw.kostka((2, 1), (4, -1)),
        lambda: character((2, 1), (4, -1)),
        lambda: sg.permutation_conjugacy_class_size((2, -1)),
    ]:
        with pytest.raises(ValueError):
            call()
    assert sw.dim_weyl((1, 1), 0) == 0
    assert not sw.is_in_partition((2, 1), -1, 0) and not sw.is_in_partition((2, 1), 0, -1)
