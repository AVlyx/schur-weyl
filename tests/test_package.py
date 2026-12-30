"""The names and files the package promises."""

from importlib.metadata import version
from importlib.resources import files

import schur_weyl
from schur_weyl.young_orthonormal import young_orthogonal


def test_version():
    assert schur_weyl.__version__ == version("schur-weyl")


def test_typed_marker_is_shipped():
    assert files("schur_weyl").joinpath("py.typed").is_file()


def test_young_orthogonal_is_exported():
    assert schur_weyl.young_orthogonal is young_orthogonal
