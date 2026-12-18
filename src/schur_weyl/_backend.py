"""Which implementation runs the hot paths: the compiled extension `_core`, or pure Python.

The pure-Python code is the reference implementation and the fallback: it is used when the
extension was not built (an install from the sdist without a compiler) or when the
environment variable SCHUR_WEYL_PURE_PYTHON is set to anything but "" or "0".  Modules that
have a compiled kernel check `core is not None` and dispatch to it.
"""

from __future__ import annotations

import os
from types import ModuleType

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
