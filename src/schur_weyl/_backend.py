"""Which implementation runs the hot paths: the compiled extension `_core`, or pure Python.

The pure-Python code is the reference implementation and the fallback: it is used when the
extension was not built (an install from the sdist without a compiler) or when the
environment variable SCHUR_WEYL_PURE_PYTHON is set to anything but "" or "0".  Modules that
have a compiled kernel check `core is not None` and dispatch to it:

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
        from . import _core as core
    except ImportError as error:
        unavailable_reason = f"the compiled extension could not be imported: {error}"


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
    Anything else (zero parts, unsorted parts, non-int entries) goes to the Python code, which
    keeps its own behaviour for such input.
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
