import ast
import os
from pathlib import Path

import pytest

from schur_weyl import _backend, backend


def test_backend_matches_the_environment():
    """CI sets SCHUR_WEYL_REQUIRE_CORE=1 where the extension must have been built and loaded."""
    if os.environ.get("SCHUR_WEYL_PURE_PYTHON", "") not in ("", "0"):
        assert backend() == "python"
        assert _backend.core is None
    elif os.environ.get("SCHUR_WEYL_REQUIRE_CORE") == "1":
        assert backend() == "cpp", _backend.unavailable_reason


def test_backend_is_consistent():
    assert (backend() == "cpp") == (_backend.core is not None)
    assert (_backend.unavailable_reason is None) == (_backend.core is not None)
    if _backend.core is not None:
        assert isinstance(_backend.core.compiler, str)


@pytest.mark.skipif(_backend.core is None, reason="compiled extension not loaded")
def test_stub_lists_every_name_of_the_extension():
    # _core.pyi tells type checkers what the compiled module holds. Regenerate it after changing
    # the bindings: python -m nanobind.stubgen -q --exclude-values -m schur_weyl._core -o src/schur_weyl/_core.pyi
    stub = ast.parse((Path(_backend.__file__).parent / "_core.pyi").read_text(encoding="utf-8"))
    declared = set()
    for node in stub.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            declared.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            declared.add(node.target.id)
    public = {name for name in dir(_backend.core) if not name.startswith("_")}
    assert declared == public
