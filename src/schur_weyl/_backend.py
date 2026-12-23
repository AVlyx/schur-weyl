"""Which implementation runs the hot paths: the compiled extension `_core`, or pure Python.

The pure-Python code is the reference implementation. It has three jobs:

- It is what the compiled kernels are tested against (tests/test_core.py,
  tests/test_core_tensor.py), and CI runs the whole suite on it alone as well.
- It handles the inputs the kernels do not take: character tables beyond
  core.MAX_CHARACTER_N, tensors other than float64 and complex128, and partitions that are not
  positive, weakly decreasing C ints.
- It runs everything when the extension is not loaded: when the environment variable
  SCHUR_WEYL_PURE_PYTHON is set to anything but "" or "0" (for testing and debugging), or when
  `_core` cannot be imported, as in a source checkout that has not been built. An install from
  PyPI always has the extension: the wheels include it, and a build from the sdist fails
  without a C++ compiler rather than leaving it out.

Modules that have a compiled kernel check `core is not None` and dispatch to it:

- young_diagrams.partitions
- tableaux.standard_young_tableaux, semi_standard_young_tableau(_by_content), kostka_matrix,
  inverse_kostka_matrix
- character.character_table and kronecker._character_row, for n <= core.MAX_CHARACTER_N
- young_orthonormal: the generator data of Young's orthogonal form, and young_orthogonal
- isotypic: the Jucys-Murphy construction of P_lam (float64 and complex128 tensors)
- schur_transform: the Jucys-Murphy projection of each weight space, schur_transform and
  apply_schur_transform (float64 and complex128 tensors)

The combinatorial kernels yield the same values in the same order as the Python code, which
stays in place as the private _..._python functions; the tensor kernels agree with the numpy
code to rounding. tests/test_core.py and tests/test_core_tensor.py check the two against each
other.
"""

from __future__ import annotations

import os
import warnings
from types import ModuleType
from typing import Any

core: ModuleType | None = None
"""The compiled extension, or None when the pure-Python code is in use."""

unavailable_reason: str | None = None
"""Why `core` is None, or None when it is loaded."""

if os.environ.get("SCHUR_WEYL_PURE_PYTHON", "") not in ("", "0"):
    unavailable_reason = "disabled by the SCHUR_WEYL_PURE_PYTHON environment variable"
else:
    try:
        from . import _core as core  # pyright: ignore[reportMissingModuleSource] (compiled; typed by _core.pyi)
    except ImportError as error:
        unavailable_reason = f"the compiled extension could not be imported: {error}"


def get_num_threads() -> int:
    """The number of threads the compiled tensor kernels may use, the calling thread included.

    It defaults to the number of hardware threads, at most 8 (the kernels are limited by memory
    bandwidth and stop scaling around there), or to the environment variable
    SCHUR_WEYL_NUM_THREADS if it is set when schur_weyl is imported. The pure-Python
    implementation always runs on one thread, so this is 1 when it is in use.

    Examples:
        >>> get_num_threads() >= 1
        True
    """
    return 1 if core is None else core.get_num_threads()


def set_num_threads(threads: int) -> None:
    """Set the number of threads the compiled tensor kernels may use.

    The kernels split the work so that every result is computed in the same order whatever
    the number of threads: the outputs are identical, only the time changes. Small inputs run
    on one thread regardless. Has no effect with the pure-Python implementation.

    Args:
        threads (int): At least 1; 1 runs everything on the calling thread.

    Raises:
        ValueError: If threads is not a positive int.

    Examples:
        >>> previous = get_num_threads()
        >>> set_num_threads(1)
        >>> set_num_threads(previous)
    """
    if type(threads) is not int or threads < 1:
        raise ValueError(f"the number of threads must be a positive int, got {threads!r}")
    if core is not None:
        core.set_num_threads(threads)


def backend() -> str:
    """The implementation in use: "cpp" for the compiled extension, "python" otherwise.

    Set the environment variable SCHUR_WEYL_PURE_PYTHON=1 before importing schur_weyl to force
    the pure-Python implementation.

    Examples:
        >>> backend() in ("cpp", "python")
        True
    """
    return "python" if core is None else "cpp"


_C_INT_MAX = 2**31 - 1


def core_partition(lam: Any) -> tuple[int, ...] | None:
    """lam as a tuple the compiled kernels accept, or None if they should not get it.

    The kernels take partitions with positive, weakly decreasing parts that fit in a C int.
    The public functions put partitions in that form or reject them (see `_validation`), so
    in practice only parts too large for a C int go to the Python code.
    """
    try:
        parts = tuple(lam)
    except TypeError:
        return None
    previous = _C_INT_MAX
    for part in parts:
        if type(part) is not int or not 0 < part <= previous:
            return None
        previous = part
    return parts


def _threads_from_environment() -> None:
    value = os.environ.get("SCHUR_WEYL_NUM_THREADS", "").strip()
    if not value:
        return
    try:
        set_num_threads(int(value))
    except ValueError:
        warnings.warn(f"ignoring SCHUR_WEYL_NUM_THREADS={value!r}: expected a positive integer", stacklevel=2)


_threads_from_environment()
