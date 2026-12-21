---
title: 'schur-weyl: Schur–Weyl duality on tensor space in Python'
tags:
  - Python
  - C++
  - representation theory
  - symmetric group
  - Schur–Weyl duality
  - quantum information
authors:
  - name: Anton Van Cleemput
    orcid: 0000-0000-0000-0000  # TODO: your ORCID
    corresponding: true
    affiliation: 1
affiliations:
  - name: TODO, your institution  # TODO: name, and its ROR id as `ror:`
    index: 1
date: 21 December 2026  # TODO: update on submission
bibliography: paper.bib
---

<!--
  Draft for submission to the Journal of Open Source Software (JOSS), no earlier than
  27 February 2027 (six months after the repository went public on 27 August 2026).
  JOSS asks for 750-1750 words. Every TODO must be resolved before submitting.
-->

# Summary

Schur–Weyl duality describes how the tensor power $(\mathbb{C}^d)^{\otimes n}$ splits
under two commuting group actions: the symmetric group $S_n$, which permutes the tensor
factors, and the general linear group $GL_d$, which acts on every factor at once. The
space decomposes into blocks indexed by partitions $\lambda$ of $n$ with at most $d$ parts,

$$
(\mathbb{C}^d)^{\otimes n} \cong \bigoplus_{\lambda} S^\lambda \otimes V_\lambda^d ,
$$

where $S^\lambda$ and $V_\lambda^d$ are irreducible representations of $S_n$ and $GL_d$.
`schur-weyl` is a Python package that implements both sides of this decomposition: the
combinatorics that label and count the blocks (partitions, Young tableaux, Kostka numbers,
characters of $S_n$, Kronecker and Littlewood–Richardson coefficients, Schur polynomials),
and the linear algebra that acts on tensors block by block (isotypic projectors, Young's
orthogonal form, and the Schur transform, an explicit orthogonal change of basis that
makes the decomposition above concrete). It depends only on NumPy [@harris2020numpy], and
its expensive routines run in compiled C++ kernels shipped in the wheels on PyPI.

# Statement of need

Schur–Weyl duality is a standard tool in quantum information theory
[@harrow2005thesis; @harrow2013church]. Permutation symmetry of $n$ copies of a state
underlies spectrum estimation [@keyl2001estimating] and sample-optimal state tomography
[@haah2017sample; @odonnell2016efficient], ties the spectra of quantum marginals to
Kronecker coefficients [@christandl2006spectra], and is how the size of semidefinite
programs over many copies of a system is reduced. Each of these needs, in a numerical
setting, the combinatorial data of the partitions *and* the operators that realise them
on tensor space, with the two consistently indexed.

`schur-weyl` provides both in one library. Typical uses are building the projector onto
an isotypic block, or an observable $O_P$ whose expectation on $\rho^{\otimes n}$ equals
a given symmetric polynomial $P$ of the spectrum of $\rho$; applying such operators to
a tensor, or to some legs of a larger tensor network, without forming a $d^n \times d^n$
matrix; evaluating the Schur–Weyl distribution $\Pr[\lambda] = f^\lambda
s_\lambda(\mathrm{spec}\,\rho)$ of weak Schur sampling; and moving a problem into the
Schur basis, where operators that commute with the permutation action become block
diagonal. The target audience is researchers in quantum information and mathematical
physics who need these objects numerically, and anyone who wants tested reference
implementations of symmetric-group combinatorics in plain Python.

# State of the field

The combinatorics are available in computer algebra systems. SageMath [@sagemath]
implements symmetric functions, tableaux and characters, GAP [@gap] computes character
tables, `lrcalc` [@lrcalc] computes Littlewood–Richardson coefficients, and SymPy
[@meurer2017sympy] covers permutations and partitions. These systems are built for exact,
symbolic computation, and SageMath in particular is a large dependency to add to a
numerical Python environment; none of them acts on tensor space.

On the quantum information side, QETLAB [@qetlab] and its Python counterpart `toqito`
[@russo2021toqito] provide permutation operators and the projectors onto the symmetric and
antisymmetric subspaces, built as sums over all $n!$ permutations. Other isotypic blocks,
Young's orthogonal form and the Schur transform are outside their scope. Efficient quantum
circuits for the Schur transform are known [@bacon2006efficient; @krovi2019efficient],
but they address a different problem: implementing the transform on a quantum computer,
not computing it classically.

We built a new package rather than contributing to these projects because the missing
piece is the link between the two sides, which needs its own data model: the tableaux that
index the irreducible representations must be the same objects that index the columns of
the operators. `schur-weyl` keeps that link in one place, while `toqito` or other
toolkits can depend on it for the representation theory. <!-- TODO: say here if you have
discussed this with the toqito maintainers. -->

# Software design

**Data model.** Partitions are tuples of integers, tableaux are tuples of tuples,
permutations are tuples in one-line notation, and operators are NumPy arrays (or SciPy
sparse matrices, on request). Apart from `SymmetricPolynomial`, there are no classes to
learn, results compose with ordinary Python, and pure functions of small inputs are
cached.

**Avoiding the $n!$ sums.** The isotypic projector is a class sum over $S_n$. For all but
the smallest $n$, `schur-weyl` instead builds it from the Jucys–Murphy elements
$X_k = \sum_{i<k} (i\,k)$ [@okounkov1996new], projecting along the chain
$S_1 \subset S_2 \subset \dots \subset S_n$ with a polynomial in each $X_k$: the number of
passes over the tensor is polynomial in $n$, and the cheaper of the two constructions is
chosen. The Schur transform is built the same way, deterministically and in real
arithmetic, without an eigensolver: it projects onto a joint eigenspace of the
Jucys–Murphy elements for one tableau and reaches the other tableaux with adjacent
transpositions, exactly as in Young's orthogonal form [@sagan2001symmetric], so that the
$S_n$ factor of the transform agrees with `young_orthogonal`. Its blocks are stored by
weight space, which keeps them sparse. Schur polynomials are evaluated with the branching
rule, which has no cancellation for non-negative variables such as a spectrum, so the
values are accurate to rounding at any degree.

**Two implementations.** Every routine has a pure-Python implementation. The expensive
ones (enumerating partitions and tableaux, character tables, Kostka matrices, Young's
orthogonal form, and the tensor kernels) also have C++17 kernels, bound with nanobind
[@nanobind] and shipped as compiled wheels. The combinatorial kernels return the same
values in the same order as the Python code, and the tensor kernels agree with it to
rounding; the Python code serves as the reference the kernels are tested against and
handles the inputs the kernels do not take. The kernels are 10–200 times faster than
the Python code on the combinatorics, about 16 times on Young's orthogonal form, and 2–4
times on the tensor routines, whose speed is bound by memory bandwidth. They are multithreaded, but split their
work so that every number is computed in the same order whatever the thread count: results
are identical, not merely close, across machines and thread settings.

**Testing.** The test suite checks identities rather than stored outputs: for instance
$\sum_\lambda (f^\lambda)^2 = n!$, the orthogonality of character tables,
$P_\lambda^2 = P_\lambda$, and the Jucys–Murphy elements acting diagonally with the
contents of the tableaux as eigenvalues. Continuous integration runs it on Linux, macOS
and Windows for Python 3.10–3.14, against the compiled kernels, on a single thread, in
pure Python, and against a build instrumented with AddressSanitizer and
UndefinedBehaviorSanitizer.

**Limits.** The operators act on $(\mathbb{C}^d)^{\otimes n}$, whose dimension $d^n$ grows
exponentially; the package aims at the sizes that numerical work in quantum information
reaches, and makes them cheap, rather than at asymptotic regimes.

# Research impact statement

`schur-weyl` was developed for, and used in, the computations of
@vancleemput2026entanglement, which derives lower bounds on entanglement measures and
criteria for the conversion of states by local operations and classical communication
from a semidefinite programming hierarchy built on Schur–Weyl duality. The reference
implementation of that paper, `entanglement-bounds` [@entanglementbounds], depends on
`schur-weyl` for its symmetric polynomials and their operators, the Schur transform and
the symmetric-subspace isometries that reduce the size of its semidefinite programs. A
companion package written for the same project, `bound-entangled` [@boundentangled],
collects families of bound entangled states from the literature as test cases.
<!-- TODO: add any other use you know of (citations, users, downloads, issues opened by
others). JOSS weighs realised use most. -->

# AI usage disclosure

<!-- TODO: JOSS requires this section to be complete and accurate, and treats an inaccurate
disclosure as an ethical breach. Replace every bracket with the facts, and only keep the
final assertion if it is true. -->

Generative AI was used in the development of this software, its documentation and this
paper. [Tools and model versions, e.g. Claude Code with Claude Opus X.Y, Month Year to Month
Year.] In the software, it was used for [e.g. writing most of the Python and C++ code from
the author's specifications, the C++ port of the Python reference, tests and continuous
integration]. In the documentation, for [drafting docstrings and the README]. In this
paper, for [drafting the text, which the author then revised].

The author chose the scope of the package, its data model and its algorithms (among them
the Jucys–Murphy construction of the projectors and of the Schur transform, the
pure-Python reference with compiled kernels, and the deterministic multithreading), and
reviewed, edited and validated all AI-assisted output. Correctness rests on checks that do
not depend on the code generator: the identity-based test suite, the agreement of two
independent implementations, and the use of the package in the computations of
@vancleemput2026entanglement.

# Acknowledgements

<!-- TODO: funding (required by JOSS if any), and thanks. -->
[Funding, and thanks.]

# References
