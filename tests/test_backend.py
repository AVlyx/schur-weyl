import os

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
