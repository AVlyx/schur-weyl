# Changelog

Versions follow [semantic versioning](https://semver.org).

## 2.0.0 - 2026-12-30

### Added

- `apply_inverse_schur_transform`: from the blocks of the Schur transform back to the tensor,
  with a compiled, multithreaded kernel.
- `gl_irrep`: the matrices of the irreducible representations of $GL_d$, in the basis of the
  Schur transform.
- `young_orthogonal` can be imported from `schur_weyl` directly.
- `schur_weyl.__version__`.
- `py.typed`: type checkers now use the annotations of the installed package.
- `CITATION.cff` and this changelog.

### Changed

- Malformed partitions, permutations, tensor axes and dimensions raise a `ValueError`. Many of
  them used to give a wrong result silently: out-of-range axes wrapped around, for example.
  Trailing zeros in a partition are still accepted, but not zeros between its parts.
- `majorizes` raises a `ValueError` for partitions of different sizes.
- `power_sum` and `monomial_symmetric` ignore zero parts, as the rest of the module does.

### Removed

- The misspelled name `hook_lenght`: the function is now `hook_length`.

## 1.1.1 - 2026-12-20

- `schur_polynomials` skips the shapes that cannot contribute, which makes it faster for few
  variables.
- `SymmetricPolynomial` accepts coefficients of any numeric type (such as `Fraction` or NumPy
  scalars) in evaluation and operators, and constants hash like the number they equal.
- `schur_transform` keeps one cached result per `(d, n)`, however it is called.

## 1.1.0 - 2026-12-20

- `SymmetricPolynomial`: symmetric polynomials in the Schur basis, with their operators on
  tensor space.
- `schur_polynomials`, for many partitions and points at once, without cancellation for
  non-negative variables.
- `littlewood_richardson`, `littlewood_richardson_coefficient`, and the expansions
  `power_sum_in_schur_basis`, `elementary_in_schur_basis` and `complete_in_schur_basis`.
- `symmetric_subspace_isometry`, and sparse output for `schur_transform` (`sparse=True`, with
  the new `sparse` extra).

## 1.0.0 - 2026-12-18

- A compiled C++ extension for the expensive routines, shipped in the wheels, with
  `backend()`, `set_num_threads()` and `get_num_threads()`. Building from source now needs a
  C++17 compiler.
- `apply_schur_transform`, which transforms a tensor without building the matrix.
- The isotypic projectors use the Jucys–Murphy elements beyond small $n$.
- The documentation site.
- Python 3.9 is no longer supported.

## 0.4.0 - 2026-10-01

- `schur_transform` and `schur_transform_matrix`.

## 0.3.0 - 2026-09-30

- `kostka_matrix`, `inverse_kostka_matrix`, `monomial_symmetric` and `monomial_in_schur_basis`.

## 0.2.1 - 2026-09-07

- `partitions` takes `min_height` and `height`; `kronecker_coefficient` is cached.

## 0.2.0 - 2026-09-03

- `kronecker_coefficient` and `apply_isotypic_proj`.

## 0.1.1 - 2026-08-29

- Fixed type annotations that failed on Python versions before 3.13.

## 0.1.0 - 2026-08-29

- First release.
