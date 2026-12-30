r"""Partitions, Young tableaux, symmetric-group characters and Schur–Weyl duality,
built from scratch on `numpy` and the standard library — no
representation-theory or combinatorics dependencies.

Schur–Weyl duality splits $(\mathbb{C}^d)^{\otimes n}$ under the commuting
actions of $S_n$ (permuting the tensor factors) and $GL_d$ (acting diagonally)
into blocks indexed by partitions $\lambda \vdash n$ with $\ell(\lambda) \le d$:

$$
(\mathbb{C}^d)^{\otimes n} \;\cong\; \bigoplus_{\lambda} S^\lambda \otimes V_\lambda^d .
$$

This package gives you both sides of that sum — the combinatorics of $\lambda$,
and the linear algebra that projects onto each block.

It is written for researchers who need these objects numerically, above all in
quantum information, where permutation symmetry of many copies of a state is
everywhere: spectrum estimation and tomography, the symmetric subspace, and
semidefinite programs reduced by symmetry. Computer algebra systems have the
combinatorics but do not act on tensors; quantum-information toolkits have the
symmetric and antisymmetric projectors but not the other blocks. This package
does both, with the tableaux that label the representations indexing the
operators too.

# Install

```bash
pip install schur-weyl
```

Requires Python ≥ 3.10. The only runtime dependency is `numpy`. A compiled C++
extension, included in the wheels on PyPI, speeds up the expensive routines.
The pure-Python implementation gives the same results: it is the reference the
extension is tested against, and it handles the inputs the extension does not
take. `backend()` says whether the extension is loaded.
`set_num_threads()` sets how many threads it may use on large inputs.
For local development, install it editable with the `dev` extra, which adds
`pytest`, `ruff` and `scipy` and compiles the extension:

```bash
pip install -e ".[dev]"
```

# Quick start

Partitions are plain tuples, tableaux are tuples of tuples, and permutations are
0-indexed one-line tuples, so everything composes with ordinary Python. The one
class, `SymmetricPolynomial`, holds a polynomial by its coefficients in the Schur
basis.

```python
from schur_weyl import partitions, dim_specht, dim_weyl, isotypic_proj, schur_weyl_measure
from schur_weyl.character import character

[*partitions(4)]
# [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]

dim_specht((2, 1))            # 2   -- the standard rep of S_3
dim_weyl((2, 1), d=3)         # 8

character((2, 1), (3,))       # -1  -- Murnaghan-Nakayama

schur_weyl_measure([0.7, 0.3], k=4)
# {(4,): 0.4141, (3, 1): 0.4977, (2, 2): 0.0882, ...}

P = isotypic_proj((2, 1), d=2)   # np.ndarray, P @ P == P

from schur_weyl import SymmetricPolynomial, littlewood_richardson

littlewood_richardson((1,), (1,))  # [(1, (2,)), (1, (1, 1))]: s_1 s_1 = s_2 + s_11
S_L = SymmetricPolynomial.from_power_sums({(): 1, (2,): -1})   # 1 - tr(rho^2)
S_L([0.5, 0.5])                    # 0.5
O = S_L.observable(d=2)            # tr(O rho^(x2)) = 1 - tr(rho^2)
```

Every function carries a docstring with worked examples, run as doctests. The
test suite checks closed-form identities — $\sum_\lambda (f^\lambda)^2 = n!$,
character orthogonality, $P_\lambda^2 = P_\lambda$ — rather than fixed outputs.

`schur-weyl` is developed at
[AVlyx/schur-weyl](https://github.com/AVlyx/schur-weyl), released on
[PyPI](https://pypi.org/project/schur-weyl/), and licensed under the MIT
License.
"""

from importlib.metadata import PackageNotFoundError, version

from ._backend import backend, get_num_threads, set_num_threads
from .young_diagrams import partitions, partition_conjugate, hook_length, cells, majorizes, addable_corners, removable_corners, is_in_partition
from .dimensions import dim_specht, dim_weyl
from .tableaux import (
    standard_young_tableaux,
    semi_standard_young_tableau_by_content,
    semi_standard_young_tableau,
    kostka,
    kostka_matrix,
    inverse_kostka_matrix,
    reverse_reading_word,
)
from .symmetric_functions import (
    schur_polynomial,
    schur_polynomials,
    power_sum,
    monomial_symmetric,
    monomial_in_schur_basis,
    power_sum_in_schur_basis,
    elementary_in_schur_basis,
    complete_in_schur_basis,
    littlewood_richardson,
    littlewood_richardson_coefficient,
)
from .symmetric_polynomial import SymmetricPolynomial
from .character import character_table
from .sw_measure import schur_weyl_measure
from .isotypic import isotypic_proj, apply_isotypic_proj
from .kronecker import kronecker_coefficient
from .young_orthonormal import young_orthogonal
from .schur_transform import schur_transform, schur_transform_matrix, apply_schur_transform, apply_inverse_schur_transform, gl_irrep, symmetric_subspace_isometry

try:
    __version__ = version("schur-weyl")
except PackageNotFoundError:  # imported from a source tree that is not installed
    __version__ = "unknown"

del PackageNotFoundError, version
