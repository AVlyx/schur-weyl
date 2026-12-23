"""Checks on the arguments of the public functions.

Every public function that takes a partition, a permutation or tensor axes passes them through
here once, so that malformed input raises a ValueError instead of giving a wrong number. The
functions return the argument in the normal form the private code relies on: tuples of Python
ints, partitions without zero parts, axes non-negative.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable
from itertools import pairwise
from typing import Any


def _int_tuple(values: Iterable[Any]) -> tuple[int, ...] | None:
    """values as Python ints (integer-valued floats included), or None if they are not integers."""
    try:
        values = tuple(values)
        ints = tuple(int(x) for x in values)
    except (TypeError, ValueError, OverflowError):
        return None
    return ints if all(a == b for a, b in zip(ints, values)) else None


def as_partition(lam: Iterable[int]) -> tuple[int, ...]:
    """lam as a tuple without its trailing zeros, or ValueError if it is not a partition."""
    parts = _int_tuple(lam)
    if parts is None or any(x < 0 for x in parts) or any(a < b for a, b in pairwise(parts)):
        raise ValueError(f"{lam!r} is not a partition: expected non-increasing non-negative integers")
    return tuple(x for x in parts if x)


def as_composition(mu: Iterable[int]) -> tuple[int, ...]:
    """mu as a tuple, zeros kept, or ValueError if an entry is not a non-negative integer."""
    parts = _int_tuple(mu)
    if parts is None or any(x < 0 for x in parts):
        raise ValueError(f"{mu!r} is not a sequence of non-negative integers")
    return parts


def as_multiset(mu: Iterable[int]) -> tuple[int, ...]:
    """The parts of mu as a partition: sorted, without zeros. For cycle types and products of p, e
    or h, where the order does not matter."""
    return tuple(sorted((x for x in as_composition(mu) if x), reverse=True))


def as_permutation(sigma: Iterable[int], n: int | None = None) -> tuple[int, ...]:
    """sigma as a 0-indexed one-line tuple, or ValueError if it is not a permutation (of n points)."""
    images = _int_tuple(sigma)
    if images is None or sorted(images) != list(range(len(images))):
        raise ValueError(f"{sigma!r} is not a permutation: expected each of 0, ..., n-1 once")
    if n is not None and len(images) != n:
        raise ValueError(f"expected a permutation of {n} points, got {images} on {len(images)}")
    return images


def as_int(value: Any, name: str, minimum: int) -> int:
    """value as a Python int, or ValueError if it is not an integer or is below minimum."""
    try:
        result = operator.index(value)
    except TypeError:
        result = None
    if result is None or result < minimum:
        raise ValueError(f"expected an integer {name} >= {minimum}, got {value!r}")
    return result


def as_axes(axes: Iterable[int], ndim: int) -> tuple[int, ...]:
    """axes as distinct axes of an array with ndim dimensions, counted from the front."""
    given = _int_tuple(axes)
    if given is None or any(not -ndim <= a < ndim for a in given):
        raise ValueError(f"axes {axes!r} out of range for a tensor with {ndim} axes")
    result = tuple(a % ndim for a in given)
    if len(set(result)) != len(result):
        raise ValueError(f"axes must be distinct, got {axes!r}")
    return result


def as_factor_axes(axes: Iterable[int], shape: tuple[int, ...]) -> tuple[int, ...]:
    """as_axes, for axes carrying tensor factors: they must also have equal length."""
    result = as_axes(axes, len(shape))
    if len({shape[a] for a in result}) > 1:
        raise ValueError(f"axes must have equal length, got {[shape[a] for a in result]}")
    return result
