# Contributing to schur-weyl

Questions, bug reports and contributions are all welcome.

## Getting help and reporting bugs

Open an [issue](https://github.com/AVlyx/schur-weyl/issues). For a bug, include:

- what you ran, as a short snippet that reproduces it;
- what you expected, and what happened instead (the full traceback, if there is one);
- the version (`schur_weyl.__version__`), `schur_weyl.backend()`, your
  Python version and your platform.

If a result looks wrong, try it again with `SCHUR_WEYL_PURE_PYTHON=1` set before importing:
if the two implementations disagree, that is a bug in itself and worth saying.

Questions about using the package, and ideas for new features, also go in an issue.

## Contributing code or documentation

1. Fork the repository and create a branch.
2. Install it editable with the development tools, which compiles the C++ extension
   (a C++17 compiler is needed; see the README for Windows):

   ```bash
   pip install -e ".[dev]"
   ```

3. Make your change, with tests. Tests live in `tests/` and mirror the module layout; prefer
   checking an identity (an orthogonality relation, a dimension count, a projector squaring
   to itself) over comparing against stored output.
   Add a line to the "Unreleased" section of `CHANGELOG.md` if users will notice the change.
4. Run the checks:

   ```bash
   pytest
   pytest --doctest-modules src/schur_weyl
   SCHUR_WEYL_PURE_PYTHON=1 pytest
   ruff check --select E9,F63,F7,F82 .
   ```

5. Open a pull request that says what the change does and why.

Some ground rules:

- **The pure-Python code is the reference.** A new compiled kernel must return the same
  values as the Python code (in the same order, for enumerations), and come with a test
  in `tests/test_core.py` or `tests/test_core_tensor.py` that checks the two against each
  other. If you change the bindings in `src/cpp/core.cpp`, regenerate the type stub as the
  README describes.
- **The documentation is the docstrings.** Each page of the documentation site is a
  module docstring followed by its functions, so a change to the documentation is a change
  to a docstring. Examples in docstrings are run as tests.
- **NumPy stays the only runtime dependency.** Anything else goes in an optional extra.

## Code of conduct

Be respectful and constructive. Harassment or personal attacks are not tolerated, in
issues, pull requests or anywhere else in the project.
