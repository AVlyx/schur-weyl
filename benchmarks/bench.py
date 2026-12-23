"""Timings for the expensive routines of schur_weyl.

Run from the repository root, with the package installed (pip install -e ".[dev]"):

    python benchmarks/bench.py            # every benchmark
    python benchmarks/bench.py kronecker  # only those whose name contains "kronecker"

Every benchmark starts from cold caches, so the numbers include the work that
lru_cache would otherwise hide on a second call.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from schur_weyl import (
    apply_inverse_schur_transform,
    apply_isotypic_proj,
    apply_schur_transform,
    gl_irrep,
    inverse_kostka_matrix,
    isotypic_proj,
    kostka_matrix,
    kronecker_coefficient,
    partitions,
    schur_transform,
    schur_transform_matrix,
    standard_young_tableaux,
)
from schur_weyl.character import character_table
from schur_weyl.young_orthonormal import young_orthogonal


def _clear_caches() -> None:
    """Clear every lru_cache in the package, so each benchmark starts cold."""
    import functools

    for name, module in list(sys.modules.items()):
        if not name.startswith("schur_weyl"):
            continue
        for obj in vars(module).values():
            if isinstance(obj, functools._lru_cache_wrapper):
                obj.cache_clear()


def _tensor(d: int, n: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(d,) * n)


BENCHMARKS = {
    "partitions(50)": lambda: sum(1 for _ in partitions(50)),
    "character_table(18)": lambda: character_table(18),
    "kronecker all triples n=9": lambda: [
        kronecker_coefficient(a, b, c) for a in partitions(9) for b in partitions(9) for c in partitions(9)
    ],
    "kronecker one triple n=20": lambda: kronecker_coefficient((10, 6, 4), (8, 7, 5), (12, 5, 2, 1)),
    "standard_young_tableaux((5,4,3,2,1))": lambda: sum(1 for _ in standard_young_tableaux((5, 4, 3, 2, 1))),
    "kostka_matrix(25)": lambda: kostka_matrix(25),
    "inverse_kostka_matrix(25)": lambda: inverse_kostka_matrix(25),
    "young_orthogonal((4,3,2,1), longest)": lambda: young_orthogonal((4, 3, 2, 1), tuple(range(9, -1, -1))),
    "young_orthogonal((5,3,2,1), longest)": lambda: young_orthogonal((5, 3, 2, 1), tuple(range(10, -1, -1))),
    "isotypic_proj((4,3,1), d=2)": lambda: isotypic_proj((4, 3, 1), 2),
    "apply_isotypic_proj d=3 n=7": lambda: apply_isotypic_proj(_tensor(3, 7), (4, 2, 1)),
    "apply_isotypic_proj d=2 n=9": lambda: apply_isotypic_proj(_tensor(2, 9), (5, 3, 1)),
    "apply_isotypic_proj d=2 n=12": lambda: apply_isotypic_proj(_tensor(2, 12), (7, 5)),
    "apply_isotypic_proj d=3 n=12": lambda: apply_isotypic_proj(_tensor(3, 12), (6, 4, 2)),
    "apply_isotypic_proj d=2 n=20": lambda: apply_isotypic_proj(_tensor(2, 20), (12, 8)),
    "schur_transform(3,8)": lambda: schur_transform(3, 8),
    "schur_transform_matrix(3,8) @ psi": lambda: schur_transform_matrix(3, 8) @ _tensor(3, 8).reshape(-1),
    "apply_schur_transform d=3 n=8": lambda: apply_schur_transform(_tensor(3, 8)),
    "apply_schur_transform d=3 n=9": lambda: apply_schur_transform(_tensor(3, 9)),
    "apply_schur_transform d=4 n=7": lambda: apply_schur_transform(_tensor(4, 7)),
    "apply_schur_transform d=2 n=14": lambda: apply_schur_transform(_tensor(2, 14)),
    "schur round trip d=3 n=8": lambda: apply_inverse_schur_transform(apply_schur_transform(_tensor(3, 8)), 3),
    "schur round trip d=2 n=14": lambda: apply_inverse_schur_transform(apply_schur_transform(_tensor(2, 14)), 2),
    "gl_irrep((4,3,1), 3x3)": lambda: gl_irrep((4, 3, 1), np.arange(9.0).reshape(3, 3)),
}


def main(argv: list[str]) -> None:
    for name, run in BENCHMARKS.items():
        if argv and not any(word in name for word in argv):
            continue
        _clear_caches()
        start = time.perf_counter()
        run()
        print(f"{name:45s} {time.perf_counter() - start:9.3f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
