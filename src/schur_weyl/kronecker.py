r"""Kronecker coefficients of the symmetric group.

Tensor two irreducible representations of $S_n$ and the result is no longer
irreducible. The Kronecker coefficient $g(\lambda, \mu, \nu)$ counts how many
copies of $S^\lambda$ sit inside $S^\mu \otimes S^\nu$. Since characters
multiply under tensor products, it is an inner product of characters: a finite
sum over conjugacy classes, with $z_\rho$ the centralizer size of the class
$\rho$,

$$
g(\lambda, \mu, \nu)
\;=\; \frac{1}{n!} \sum_{\sigma \in S_n} \chi^\lambda(\sigma)\, \chi^\mu(\sigma)\, \chi^\nu(\sigma)
\;=\; \sum_{\rho \vdash n} \frac{\chi^\lambda(\rho)\, \chi^\mu(\rho)\, \chi^\nu(\rho)}{z_\rho} .
$$

The same formula works for any number of partitions of the same $n$, so
`kronecker_coefficient` is variadic. With two arguments it reduces to character
orthogonality, $g(\lambda, \mu) = \delta_{\lambda\mu}$. No positive combinatorial
formula for these numbers is known in general — computing them from characters
is exactly what this does.

Examples:
    $S^{(2,1)} \otimes S^{(2,1)} = S^{(3)} \oplus S^{(2,1)} \oplus S^{(1,1,1)}$:

    >>> from schur_weyl import partitions, kronecker_coefficient
    >>> [kronecker_coefficient(lam, (2, 1), (2, 1)) for lam in partitions(3)]
    [1, 1, 1]
"""

from functools import lru_cache
from math import factorial, prod

from . import _backend
from ._validation import as_partition
from .character import _character
from .symmetric_group import (
    permutation_conjugacy_class_size,
    permutation_conjugacy_classes,
)


@lru_cache(maxsize=None)
def _class_sizes(n: int) -> tuple[int, ...]:
    """The sizes n! / z_rho of the conjugacy classes rho of S_n, in partitions(n) order."""
    return tuple(permutation_conjugacy_class_size(rho) for rho in permutation_conjugacy_classes(n))


@lru_cache(maxsize=None)
def _character_row(lam: tuple[int, ...]) -> tuple[int, ...]:
    """chi^lam on every conjugacy class of S_|lam|, in partitions(|lam|) order."""
    core = _backend.core
    if core is not None and _backend.core_partition(lam) is not None and sum(lam) <= core.MAX_CHARACTER_N:
        return tuple(core.character_row(lam).tolist())
    return tuple(_character(lam, rho) for rho in permutation_conjugacy_classes(sum(lam)))


@lru_cache(maxsize=None)
def kronecker_coefficient(*partitions_: tuple[int, ...]) -> int:
    r"""Get the kronecker coefficient for multiple partitions.

    The character sum is done in exact integer arithmetic, weighting each class by its
    size n! / z_rho, and each partition's row of characters is computed once and cached.

    Args:
        *partitions_ (tuple[tuple[int, ...]]): The partitions

    Returns:
        int: The kronecker coefficient g(\mu, \nu, ...)

    Examples:
        >>> kronecker_coefficient((2, 1), (2, 1))
        1
        >>> kronecker_coefficient((2, 1), (3,))
        0
        >>> kronecker_coefficient((3,), (2, 1), (2, 1))
        1
        >>> kronecker_coefficient((3,), (2, 1), (1, 1, 1))
        0
    """
    if not partitions_:
        raise ValueError("Provide at least one partition")
    partitions_ = tuple(as_partition(partition) for partition in partitions_)
    k: int = sum(partitions_[0])
    if not all(sum(partition) == k for partition in partitions_):
        raise ValueError("All partitions_ must belong to the same symmetric group Sn")
    rows = [_character_row(partition) for partition in partitions_]
    total = sum(size * prod(chars) for size, *chars in zip(_class_sizes(k), *rows))
    coefficient, remainder = divmod(total, factorial(k))
    assert remainder == 0, "a character inner product must be an integer"
    return coefficient
