# schur-weyl

[![Documentation](https://img.shields.io/badge/docs-zensical-blue?style=for-the-badge&logo=materialformkdocs&logoColor=white)](https://avlyx.github.io/schur-weyl/)
[![PyPI](https://img.shields.io/badge/pypi-package-blue?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/schur-weyl/)

Tools from Schur–Weyl duality, built from scratch on top of `numpy` and the Python standard library — no representation-theory or combinatorics dependencies.

Schur–Weyl duality decomposes $(\mathbb{C}^d)^{\otimes n}$ under the commuting actions of $S_n$ (permuting tensor factors) and $GL_d$ (acting diagonally) into isotypic blocks indexed by partitions $\lambda \vdash n$ with $\ell(\lambda) \le d$:

$$(\mathbb{C}^d)^{\otimes n} \cong \bigoplus_{\lambda} S^\lambda \otimes V_\lambda^d$$

This package implements the combinatorics and linear algebra needed to work with that decomposition directly: partitions and Young tableaux, dimension formulas, symmetric-group characters via Murnaghan–Nakayama, Schur polynomials, Kronecker coefficients, isotypic projectors on tensor space, the Schur–Weyl measure, Young's orthogonal form for the irreducible representations of $S_n$, and the Schur transform.

It is written for researchers who need these objects numerically, above all in quantum information, where permutation symmetry of many copies of a state is everywhere: spectrum estimation and tomography, the symmetric subspace, and semidefinite programs reduced by symmetry. Computer algebra systems such as SageMath have the combinatorics but do not act on tensors; quantum-information toolkits have the symmetric and antisymmetric projectors but not the other blocks. This package does both, with the tableaux that label the representations indexing the operators too.

📖 **[Documentation](https://avlyx.github.io/schur-weyl/)** — one page per module, with the math behind it and worked examples.

## Installation

Requires Python ≥ 3.10.

```bash
pip install schur-weyl
```

The package itself only depends on `numpy`. The wheels on PyPI (64-bit Linux, macOS and Windows, CPython 3.10 and later) include a compiled C++ extension for the expensive routines, so installing needs no compiler. Where no wheel fits your platform, pip builds the extension from source, which needs a C++17 compiler: without one the install fails. Every routine also has a pure-Python implementation. It is the reference the extension is tested against, and it handles the inputs the extension does not take (listed below). `schur_weyl.backend()` says whether the extension is loaded, and setting the environment variable `SCHUR_WEYL_PURE_PYTHON=1` before importing runs everything in pure Python instead, which is meant for testing and debugging. Sparse output (`schur_transform(d, n, sparse=True)`, `symmetric_subspace_isometry(d, k, sparse=True)`) additionally needs scipy: `pip install "schur-weyl[sparse]"`.

The extension currently covers partition and tableau enumeration, character tables and the character rows behind Kronecker coefficients (both up to $n = 35$), Kostka matrices with their inverses, Young's orthogonal form, and the tensor work in `apply_isotypic_proj`, `schur_transform`, `apply_schur_transform` and `apply_inverse_schur_transform` (for float64 and complex128 tensors). Everything else runs in pure Python, such as larger character tables and other dtypes. The combinatorics run 10–200× faster than in pure Python (`kostka_matrix(25)`: 0.19 s instead of 5.4 s), `young_orthogonal` about 16×, `apply_schur_transform` 3–4× and `apply_isotypic_proj` about 2× on large tensors, where memory bandwidth is the limit.

The tensor routines and `young_orthogonal` also use several threads on large inputs: by default as many as the machine has, at most 8. `schur_weyl.set_num_threads(n)` changes that (and `get_num_threads()` reads it), as does the environment variable `SCHUR_WEYL_NUM_THREADS` set before importing. The work is split so that every number is computed in the same order whatever the thread count, so the results are identical, not just close. On 8 threads `young_orthogonal` gets another 3× and `apply_schur_transform` 2–3× on large tensors; `apply_isotypic_proj` gains about 1.5×, being limited by memory bandwidth.

For local development (cloning the repo, running the test suite), install it editable with the `dev` extra instead, which pulls in `pytest`, `ruff` and `scipy` and compiles the extension:

```bash
pip install -e ".[dev]"
```

Rerun it after changing the C++ code in [`src/cpp/`](src/cpp). If you change the bindings in `core.cpp`, also regenerate the type stub that editors and type checkers read, `src/schur_weyl/_core.pyi` (a test checks that it lists every name): `python -m nanobind.stubgen -q --exclude-values -m schur_weyl._core -o src/schur_weyl/_core.pyi`. On Windows the extension must be built with MSVC (Visual Studio with the C++ workload). If CMake picks another compiler, such as the MinGW one that ships with Strawberry Perl, the build stops and asks you to choose a Visual Studio generator:

```powershell
$env:CMAKE_GENERATOR = "Visual Studio 17 2022"
pip install -e ".[dev]"
```

## Modules

| Module | Contents |
|---|---|
| [`young_diagrams`](src/schur_weyl/young_diagrams.py) | Partitions, conjugation, hook lengths, content, dominance order, addable/removable corners |
| [`dimensions`](src/schur_weyl/dimensions.py) | $f^\lambda$ (Specht module dimension, hook-length formula) and $\dim V_\lambda^d$ (Weyl module dimension, content formula) |
| [`tableaux`](src/schur_weyl/tableaux.py) | Standard and semistandard Young tableaux, Kostka numbers, full Kostka matrices and their inverses, reading words |
| [`symmetric_group`](src/schur_weyl/symmetric_group.py) | Permutations as 0-indexed one-line tuples: composition, inverse, cycle type, conjugacy class sizes |
| [`character`](src/schur_weyl/character.py) | Irreducible characters $\chi^\lambda(\mu)$ of $S_n$ via the Murnaghan–Nakayama rule; full character tables |
| [`symmetric_functions`](src/schur_weyl/symmetric_functions.py) | Schur polynomials, evaluated for many partitions and points at once with the branching rule (no cancellation for non-negative variables, so accurate at any size); power-sum and monomial symmetric functions; the monomial, power-sum, elementary and complete bases expanded in the Schur basis; Littlewood–Richardson coefficients |
| [`symmetric_polynomial`](src/schur_weyl/symmetric_polynomial.py) | `SymmetricPolynomial`: a polynomial held by its coefficients in the Schur basis, with conversions from the other bases, batched evaluation, products (Littlewood–Richardson), and the operator $O_P = \sum_\lambda \frac{c_\lambda}{f^\lambda} \Pi^\lambda \otimes \mathbb{1}$ with $\mathrm{tr}(O_P\, \sigma^{\otimes n}) = P(\mathrm{spec}\,\sigma)$, as a matrix or applied to a tensor |
| [`kronecker`](src/schur_weyl/kronecker.py) | Kronecker coefficients $g(\lambda, \mu, \nu, \dots)$ — the multiplicity of $S^\lambda$ in a tensor product of Specht modules — as a character sum over conjugacy classes |
| [`isotypic`](src/schur_weyl/isotypic.py) | Isotypic projectors $P_\lambda$ acting on $(\mathbb{C}^d)^{\otimes n}$, built from class sums of the permutation action or, beyond small $n$, from Jucys–Murphy elements (polynomial in $n$ instead of $n!$); `apply_isotypic_proj` applies $P_\lambda$ along chosen axes of a tensor without materialising the matrix |
| [`sw_measure`](src/schur_weyl/sw_measure.py) | The Schur–Weyl measure $\Pr[\lambda] = f^\lambda\, s_\lambda(\mathrm{spec}\,\rho)$ for i.i.d. copies of a state $\rho$ |
| [`young_orthonormal`](src/schur_weyl/young_orthonormal.py) | Young's orthogonal form: explicit irrep matrices $\rho^\lambda(\sigma)$ indexed by standard tableaux, and the Jucys–Murphy elements |
| [`schur_transform`](src/schur_weyl/schur_transform.py) | The Schur transform: a real orthogonal $U$ with $U P(\sigma) U^T = \bigoplus_\lambda \mathbb{1} \otimes \rho^\lambda(\sigma)$ in Young's orthogonal form and $U g^{\otimes n} U^T = \bigoplus_\lambda q_\lambda(g) \otimes \mathbb{1}$, also given as one isometry $V_{\lambda,T}$ per standard tableau (dense, or scipy sparse); `apply_schur_transform` computes $U\psi$ without building $U$, and `apply_inverse_schur_transform` goes back; `gl_irrep` gives the irrep matrices $q_\lambda(g)$ of $GL_d$ in the same basis; `symmetric_subspace_isometry` gives the $\lambda = (k)$ block directly |

## Usage

```python
import numpy as np

from schur_weyl import (
    partitions, dim_specht, dim_weyl, kostka,
    kronecker_coefficient, isotypic_proj, apply_isotypic_proj,
    schur_weyl_measure, littlewood_richardson, SymmetricPolynomial,
    apply_schur_transform, apply_inverse_schur_transform, gl_irrep,
)
from schur_weyl.character import character

# partitions are plain tuples
[*partitions(4)]            # -> [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]

# dimension formulas
dim_specht((2, 1))          # -> 2, the standard rep of S_3
dim_weyl((2, 1), d=3)       # -> 8

# characters
character((2, 1), (3,))     # -> -1

# Kostka numbers: semistandard tableaux of shape lam and content mu
kostka((2, 1), (1, 1, 1))   # -> 2

# the Schur-Weyl measure for k i.i.d. copies of a state with the given spectrum
schur_weyl_measure(spectrum=[0.7, 0.3], k=4)
# -> {(4,): 0.4141, (3, 1): 0.4977, (2, 2): 0.0882, (2, 1, 1): 0.0, (1, 1, 1, 1): 0.0}

# Kronecker coefficients: the multiplicity of S^lam inside a tensor product
# of Specht modules, g(lam, mu, nu, ...), for any number of partitions of n
kronecker_coefficient((3,), (2, 1), (2, 1))       # -> 1
kronecker_coefficient((3,), (2, 1), (1, 1, 1))    # -> 0

# the isotypic projector on (C^d)^(tensor n), as a dense d^n x d^n matrix
P = isotypic_proj((2, 1), d=2)   # np.ndarray, P @ P == P

# ... or apply it along chosen axes of a tensor, without ever building
# that matrix. Axes outside `axes` are carried along untouched.
T = np.random.default_rng(0).normal(size=(4, 2, 2, 2, 5))
apply_isotypic_proj(T, (2, 1), axes=(1, 2, 3))    # -> same shape as T

# Littlewood-Richardson: s_lam s_mu = sum_nu c^nu_{lam,mu} s_nu
littlewood_richardson((2, 1), (1,))   # -> [(1, (3, 1)), (1, (2, 2)), (1, (2, 1, 1))]

# symmetric polynomials in the Schur basis, and their operators on tensor space
S_L = SymmetricPolynomial.from_power_sums({(): 1, (2,): -1})   # 1 - tr(rho^2)
S_L.coefficients                      # -> {(): 1, (2,): -1, (1, 1): 1}
S_L([0.5, 0.5])                       # -> 0.5
O = S_L.observable(d=2)               # tr(O rho^(x2)) = 1 - tr(rho^2) for every qubit state rho

# the Schur transform: to the blocks, act on them, and back
psi = np.random.default_rng(0).normal(size=(2, 2, 2))
g = np.array([[1.0, 2.0], [3.0, 4.0]])
blocks = apply_schur_transform(psi)                                # {(3,): 4 x 1, (2, 1): 2 x 2}
blocks = {lam: gl_irrep(lam, g) @ b for lam, b in blocks.items()}  # g on every factor
apply_inverse_schur_transform(blocks, d=2)                         # -> (g x g x g) psi
```

## Testing

```bash
pytest                                     # the test suite
pytest --doctest-modules src/schur_weyl    # the examples in the docstrings
```

Tests live in [`tests/`](tests) and mirror the module layout; most assert closed-form identities (e.g. $\sum_\lambda (f^\lambda)^2 = n!$, character-table orthogonality, $P_\lambda^2 = P_\lambda$, the Jucys–Murphy elements acting diagonally with the contents as eigenvalues) rather than fixed expected outputs. CI runs them on every push, on Python 3.10–3.14 (and on Windows and macOS): against the compiled extension, again on one thread, and with `SCHUR_WEYL_PURE_PYTHON=1`. It also installs the package from its sdist, and runs the tests against a build with AddressSanitizer and UBSan.

## Documentation

The documentation site is built with [Zensical](https://zensical.org) and deployed to GitHub Pages on every push to `main`. Its pages are generated from the docstrings: each module page is the module docstring followed by its functions, and the files in [`docs/`](docs) only say which module goes on which page — so to change a page, edit the docstring. To preview it locally:

```bash
pip install -e ".[docs]"
zensical serve
```

## Contributing

Bug reports, questions and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing

If you use `schur-weyl` in your research, please cite the paper it was developed for:

```bibtex
@misc{vancleemput2026entanglement,
  title         = {Entanglement measures and {LOCC} conversion criteria from {Schur}--{Weyl} duality},
  author        = {van Cleemput, Anton and G{\"u}hne, Otfried and Rico, Albert},
  year          = {2026},
  eprint        = {2610.37785},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2610.37785},
}
```

## License

MIT — see [LICENSE](LICENSE).
