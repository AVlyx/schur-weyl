"""Compiled kernels of schur_weyl (internal: use the public Python API)."""

from collections.abc import Sequence
from typing import Annotated, overload

import numpy
from numpy.typing import NDArray


compiler: str = ...

MAX_CHARACTER_N: int = ...

def get_num_threads() -> int:
    """The number of threads the tensor kernels may use."""

def set_num_threads(threads: int) -> None:
    """Set the number of threads the tensor kernels may use (at least 1)."""

class PartitionIterator:
    def __iter__(self) -> object: ...

    def __next__(self) -> object: ...

def partitions(k: int, max_part: int, min_height: int, max_height: int) -> PartitionIterator:
    """
    The partitions of k with bounded parts and height, in the order of schur_weyl.partitions.
    """

class SytIterator:
    def __iter__(self) -> object: ...

    def __next__(self) -> object: ...

def standard_young_tableaux(lam: Sequence[int]) -> SytIterator:
    """
    The standard Young tableaux of shape lam, in the order of schur_weyl.standard_young_tableaux.
    """

class SsytIterator:
    def __iter__(self) -> object: ...

    def __next__(self) -> object: ...

def semi_standard_young_tableaux(lam: Sequence[int], d: int) -> SsytIterator:
    """
    The semistandard Young tableaux of shape lam with entries in 1..d, in the order of schur_weyl.semi_standard_young_tableau.
    """

def semi_standard_young_tableaux_by_content(lam: Sequence[int], content: Sequence[int]) -> SsytIterator:
    """
    The semistandard Young tableaux of shape lam and the given content, in the order of schur_weyl.semi_standard_young_tableau_by_content.
    """

def character_table(n: int) -> object:
    """
    chi^lam(mu) for all partitions lam (rows) and mu (columns) of n <= MAX_CHARACTER_N.
    """

def character_row(lam: Sequence[int]) -> NDArray[numpy.int64]:
    """chi^lam(mu) for every partition mu of |lam| <= MAX_CHARACTER_N."""

def kostka_matrix(n: int) -> object:
    """
    K_{lam, mu} for all partitions lam (rows) and mu (columns) of n, or None on overflow.
    """

def unitriangular_inverse(a: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)]) -> object:
    """
    The inverse of an upper unitriangular int64 matrix, or None if int64 might overflow.
    """

def young_generators(lam: Sequence[int]) -> tuple[NDArray[numpy.int64], NDArray[numpy.int64]]:
    """
    (axial, partner), each (n - 1, f): the axial distance of k, k + 1 in each standard tableau, and the index of the tableau with them exchanged (itself if that is not standard).
    """

def orthogonal_product(diag: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], off: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], partner: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], steps: Sequence[int]) -> NDArray[numpy.float64]:
    """
    rho(s_{steps[0]+1}) rho(s_{steps[1]+1}) ... from the generators in sparse form.
    """

@overload
def jucys_murphy_apply(w: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], k: int) -> NDArray[numpy.float64]: ...

@overload
def jucys_murphy_apply(w: Annotated[NDArray[numpy.complex128], dict(order='C', device='cpu', writable=False)], k: int) -> NDArray[numpy.complex128]:
    """X_{k+1} w = sum_{a<k} (a k) w on the leading tensor-factor axes of w."""

@overload
def linear_combination(coefficients: Sequence[float], arrays: Sequence[Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)]], out: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu')] | None = ...) -> object: ...

@overload
def linear_combination(coefficients: Sequence[float], arrays: Sequence[Annotated[NDArray[numpy.complex128], dict(order='C', device='cpu', writable=False)]], out: Annotated[NDArray[numpy.complex128], dict(order='C', device='cpu')] | None = ...) -> object:
    """
    sum_i coefficients[i] * arrays[i]: a new array, or added into `out` in place (returning None).
    """

@overload
def schur_apply(v0: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], moves: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], index: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], depth: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], k: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], r: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], starts: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], f: int, psi: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)]) -> NDArray[numpy.float64]: ...

@overload
def schur_apply(v0: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], moves: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], index: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], depth: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], k: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], r: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], starts: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], f: int, psi: Annotated[NDArray[numpy.complex128], dict(order='C', device='cpu', writable=False)]) -> NDArray[numpy.complex128]:
    """The Schur transform blocks [s, a, b] of the packed psi, for one lam."""

@overload
def schur_apply_inverse(v0: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], moves: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], index: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], depth: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], k: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], r: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], starts: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], blocks: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)]) -> NDArray[numpy.float64]: ...

@overload
def schur_apply_inverse(v0: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], moves: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], index: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], depth: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], k: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], r: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], starts: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], blocks: Annotated[NDArray[numpy.complex128], dict(order='C', device='cpu', writable=False)]) -> NDArray[numpy.complex128]:
    """
    The packed tensor [e, b] of the Schur transform blocks [s, a, b], for one lam.
    """

def jucys_murphy_projection(vectors: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], adjacent: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], n: int, steps: Sequence[tuple[int, float, float]]) -> NDArray[numpy.float64]:
    """
    Apply the steps (k, target, c): v <- (X_k v - c v) / (target - c) inside one weight space.
    """

def schur_dense(v0: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], moves: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], index: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], depth: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], k: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], r: Annotated[NDArray[numpy.float64], dict(order='C', device='cpu', writable=False)], rows: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], cols: Annotated[NDArray[numpy.int64], dict(order='C', device='cpu', writable=False)], f: int, dimension: int, columns: int) -> NDArray[numpy.float64]:
    """The dense Schur transform blocks V[a, row, column] for one lam."""
