r"""Symmetric polynomials written in the Schur basis, with arithmetic.

A `SymmetricPolynomial` stores the coefficients $c_\lambda$ of

$$
P = \sum_\lambda c_\lambda\, s_\lambda ,
$$

possibly mixing degrees (the empty partition is the constant term). It converts from
the monomial, power-sum, elementary and complete bases, evaluates at many points at once
with the branching rule of
[`schur_polynomials`][schur_weyl.symmetric_functions.schur_polynomials], multiplies
with the Littlewood–Richardson rule, and turns into an operator by Schur–Weyl duality:
since $\mathrm{tr}(\Pi^\lambda \sigma^{\otimes n}) = f^\lambda s_\lambda(\mathrm{spec}\,\sigma)$,
with $\Pi^\lambda$ the isotypic projector and $f^\lambda$ the dimension of the Specht module,

$$
O_P = \sum_\lambda \frac{c_\lambda}{f^\lambda}\, \Pi^\lambda \otimes \mathbb{1}^{\otimes (n - |\lambda|)}
\quad\text{has}\quad
\mathrm{tr}(O_P\, \sigma^{\otimes n}) = P(\mathrm{spec}\,\sigma)
$$

for every density matrix $\sigma$ (the terms of lower degree are padded with identities,
which is exact because $\mathrm{tr}\,\sigma = 1$). `observable` builds $O_P$ and `apply`
applies it to a tensor without building it.

Coefficients keep the type they are given in (int, Fraction, float, ...), so integer
arithmetic stays exact.

Examples:
    >>> from schur_weyl import SymmetricPolynomial
    >>> P = SymmetricPolynomial.from_power_sums({(): 1, (2,): -1})    # 1 - tr(rho^2)
    >>> P
    SymmetricPolynomial({(): 1, (2,): -1, (1, 1): 1})
    >>> P([0.5, 0.5])
    0.5
    >>> SymmetricPolynomial.schur((1,)) * SymmetricPolynomial.schur((1,))
    SymmetricPolynomial({(2,): 1, (1, 1): 1})
"""

from collections.abc import Iterable, Mapping
from numbers import Number
from typing import Any

import numpy as np

from ._validation import as_factor_axes, as_int, as_partition
from .dimensions import dim_specht
from .isotypic import apply_isotypic_proj, isotypic_proj
from .symmetric_functions import (
    complete_in_schur_basis,
    elementary_in_schur_basis,
    littlewood_richardson,
    monomial_in_schur_basis,
    power_sum_in_schur_basis,
    schur_polynomials,
)
from .young_diagrams import _addable_corners

Partition = tuple[int, ...]
Coefficients = Mapping[tuple[int, ...], Any]
"""Coefficients by partition. They may be any numbers (int, Fraction, float, complex, ...)."""


def _order(lam: Partition) -> tuple:
    """Degree first, then the order of `partitions` (reverse lexicographic)."""
    return (sum(lam), tuple(-x for x in lam))


def _expand(coefficients: Coefficients, expansion) -> dict[Partition, Any]:
    """sum_mu a_mu b_mu, with b_mu = expansion(mu) a list of (coefficient, lam) pairs in the Schur basis."""
    out: dict[Partition, Any] = {}
    for mu, a in coefficients.items():
        for c, lam in expansion(mu):
            out[lam] = out.get(lam, 0) + a * c
    return out


class SymmetricPolynomial:
    r"""A symmetric polynomial $P = \sum_\lambda c_\lambda s_\lambda$ in the Schur basis.

    Args:
        coefficients: map from partitions $\lambda$ to coefficients $c_\lambda$. Sizes may be
            mixed; ``()`` is the constant term. Zero coefficients are dropped and equal
            partitions (after removing zero parts) are added up.

    Examples:
        >>> P = SymmetricPolynomial({(2,): 1, (1, 1): -1})    # p_2
        >>> P.degree
        2
        >>> P([0.75, 0.25])
        0.625
    """

    __slots__ = ("_coefficients",)

    def __init__(self, coefficients: Coefficients | None = None):
        merged: dict[Partition, Any] = {}
        for lam, c in (coefficients or {}).items():
            lam = as_partition(lam)
            merged[lam] = merged.get(lam, 0) + c
        self._coefficients = {lam: merged[lam] for lam in sorted(merged, key=_order) if merged[lam] != 0}

    # ------------------------------------------------------------------ constructors
    @classmethod
    def schur(cls, lam: Iterable[int]) -> "SymmetricPolynomial":
        r"""The Schur polynomial $s_\lambda$."""
        return cls({tuple(lam): 1})

    @classmethod
    def constant(cls, c: Any) -> "SymmetricPolynomial":
        """The constant polynomial c."""
        return cls({(): c})

    @classmethod
    def from_monomials(cls, coefficients: Coefficients) -> "SymmetricPolynomial":
        r"""$\sum_\mu a_\mu m_\mu$, with $m_\mu$ the monomial symmetric polynomials (inverse Kostka numbers).

        Examples:
            >>> SymmetricPolynomial.from_monomials({(2,): 1})      # sum_i x_i^2
            SymmetricPolynomial({(2,): 1, (1, 1): -1})
        """
        return cls(_expand({as_partition(mu): a for mu, a in coefficients.items()}, monomial_in_schur_basis))

    @classmethod
    def from_power_sums(cls, coefficients: Coefficients) -> "SymmetricPolynomial":
        r"""$\sum_\mu a_\mu p_\mu$, with $p_\mu = \prod_i p_{\mu_i}$ the power sums (characters).

        Examples:
            >>> SymmetricPolynomial.from_power_sums({(3,): 1})     # tr(rho^3)
            SymmetricPolynomial({(3,): 1, (2, 1): -1, (1, 1, 1): 1})
        """
        return cls(_expand(dict(coefficients), power_sum_in_schur_basis))

    @classmethod
    def from_elementary(cls, coefficients: Coefficients) -> "SymmetricPolynomial":
        r"""$\sum_\mu a_\mu e_\mu$, with $e_\mu = \prod_i e_{\mu_i}$ the elementary symmetric polynomials.

        Examples:
            >>> SymmetricPolynomial.from_elementary({(2,): 1})     # e_2 = s_(1,1)
            SymmetricPolynomial({(1, 1): 1})
        """
        return cls(_expand(dict(coefficients), elementary_in_schur_basis))

    @classmethod
    def from_complete(cls, coefficients: Coefficients) -> "SymmetricPolynomial":
        r"""$\sum_\mu a_\mu h_\mu$, with $h_\mu = \prod_i h_{\mu_i}$ the complete homogeneous polynomials.

        Examples:
            >>> SymmetricPolynomial.from_complete({(1, 1): 1})     # h_1^2
            SymmetricPolynomial({(2,): 1, (1, 1): 1})
        """
        return cls(_expand(dict(coefficients), complete_in_schur_basis))

    # ------------------------------------------------------------------ properties
    @property
    def coefficients(self) -> dict[Partition, Any]:
        r"""The coefficients $c_\lambda$, as a new dict ordered by degree, then as in `partitions`."""
        return dict(self._coefficients)

    @property
    def degree(self) -> int:
        r"""The largest $|\lambda|$ with a nonzero coefficient (0 for constants and for zero)."""
        return max((sum(lam) for lam in self._coefficients), default=0)

    @property
    def max_height(self) -> int:
        r"""The largest number of rows $\ell(\lambda)$ with a nonzero coefficient.

        $P$ only depends on the first that many variables being nonzero: $s_\lambda$ vanishes
        when fewer than $\ell(\lambda)$ variables are nonzero.
        """
        return max((len(lam) for lam in self._coefficients), default=0)

    def is_homogeneous(self) -> bool:
        """Whether all the terms have the same degree (zero and constants are homogeneous)."""
        return len({sum(lam) for lam in self._coefficients}) <= 1

    # ------------------------------------------------------------------ evaluation
    def __call__(self, xs) -> float | complex:
        r"""$P(x)$ at one point (a 1-d sequence of any length; it is not normalized).

        Examples:
            >>> SymmetricPolynomial({(): 1, (2,): -1, (1, 1): 1})([1, 0, 0])
            0.0
        """
        points = np.asarray(xs)
        if points.ndim != 1:
            raise ValueError("expected one point, a 1-d sequence; use values() for several")
        value = self.values(points)
        return complex(value) if np.iscomplexobj(value) else float(value)

    def values(self, points) -> np.ndarray:
        r"""$P$ at many points: the last axis of ``points`` holds the variables.

        Returns an array of shape ``points.shape[:-1]``.

        Examples:
            >>> import numpy as np
            >>> P = SymmetricPolynomial({(): 1, (2,): -1, (1, 1): 1})
            >>> P.values(np.array([[1, 0], [0.5, 0.5]]))
            array([0. , 0.5])
        """
        points = np.asarray(points)
        if not self._coefficients:
            return np.zeros(points.shape[:-1], dtype=np.result_type(points.dtype, np.float64))
        lams = list(self._coefficients)
        return schur_polynomials(lams, points) @ np.array(list(self._numeric().values()))

    # ------------------------------------------------------------------ degree
    def homogenize(self, degree: int | None = None) -> "SymmetricPolynomial":
        r"""The homogeneous polynomial of the given degree equal to $P$ where $\sum_i x_i = 1$.

        Each term is multiplied by $s_{(1)}^{\,m - |\lambda|} = (\sum_i x_i)^{m - |\lambda|}$,
        expanded with the Pieri rule one box at a time.

        Args:
            degree: the target degree $m \ge$ ``self.degree``; defaults to ``self.degree``.

        Examples:
            >>> SymmetricPolynomial({(): 1, (2,): -1, (1, 1): 1}).homogenize()
            SymmetricPolynomial({(1, 1): 2})
        """
        m = self.degree if degree is None else as_int(degree, "degree", 0)
        if m < self.degree:
            raise ValueError(f"cannot homogenize a polynomial of degree {self.degree} to degree {m}")
        out: dict[Partition, Any] = {}
        for lam, c in self._coefficients.items():
            terms = {lam: c}
            for _ in range(m - sum(lam)):
                grown: dict[Partition, Any] = {}
                for mu, a in terms.items():
                    for row, _ in _addable_corners(mu):
                        nu = list(mu) + [0]
                        nu[row] += 1
                        nu = tuple(x for x in nu if x)
                        grown[nu] = grown.get(nu, 0) + a
                terms = grown
            for mu, a in terms.items():
                out[mu] = out.get(mu, 0) + a
        return SymmetricPolynomial(out)

    # ------------------------------------------------------------------ operators
    def observable(self, d: int, copies: int | None = None) -> np.ndarray:
        r"""The operator $O_P$ on $(\mathbb{C}^d)^{\otimes n}$, with $\mathrm{tr}(O_P\,\sigma^{\otimes n}) = P(\mathrm{spec}\,\sigma)$.

        $O_P = \sum_\lambda \frac{c_\lambda}{f^\lambda} \Pi^\lambda \otimes \mathbb{1}^{\otimes (n - |\lambda|)}$
        (see the module doc), a dense $d^n \times d^n$ matrix, real symmetric for real
        coefficients. It commutes with every $g^{\otimes n}$. It commutes with the
        permutations of all $n$ copies only if $P$ is homogeneous of degree $n$: a term of
        lower degree acts on the first $|\lambda|$ copies only. ``self.homogenize(n)`` has the
        same value on every $\sigma^{\otimes n}$ and a fully permutation-invariant operator.
        Partitions with more than $d$ rows contribute nothing.

        Args:
            d: the local dimension.
            copies: the number of copies $n \ge$ ``self.degree``; defaults to ``self.degree``.

        Examples:
            >>> import numpy as np
            >>> O = SymmetricPolynomial.schur((1, 1)).observable(2)
            >>> rho = np.diag([0.75, 0.25])
            >>> round(float(np.trace(O @ np.kron(rho, rho))), 12)    # s_(1,1) = det(rho)
            0.1875
        """
        d = as_int(d, "d", 1)
        n = self.degree if copies is None else as_int(copies, "copies", 0)
        if n < self.degree:
            raise ValueError(f"a polynomial of degree {self.degree} needs at least {self.degree} copies")
        out = np.zeros((d**n, d**n), dtype=self._dtype())
        for lam, c in self._numeric().items():
            if len(lam) > d:
                continue  # Pi^lam = 0 on (C^d)^{otimes |lam|}
            block = np.ones((1, 1)) if lam == () else isotypic_proj(lam, d) / dim_specht(lam)
            out += np.kron(c * block, np.eye(d ** (n - sum(lam))))
        return out

    def apply(self, tensor: np.ndarray, axes: tuple[int, ...] | None = None) -> np.ndarray:
        r"""Apply $O_P$ along the chosen axes of a tensor, without building it.

        Each term applies $\Pi^\lambda / f^\lambda$ with
        [`apply_isotypic_proj`][schur_weyl.isotypic.apply_isotypic_proj] to the first
        $|\lambda|$ of ``axes``, and the identity to the others.

        Args:
            tensor: the tensor; the axes carrying copies must all have the same length d.
            axes: the n axes carrying the copies, at least ``self.degree`` of them, in order.
                Defaults to the first ``self.degree`` axes.

        Returns:
            np.ndarray: $O_P$ applied to the tensor, of the same shape.

        Examples:
            >>> import numpy as np
            >>> P = SymmetricPolynomial.from_power_sums({(2,): 1})
            >>> psi = np.random.default_rng(0).normal(size=(3, 3))
            >>> bool(np.allclose(P.apply(psi).reshape(-1), P.observable(3) @ psi.reshape(-1)))
            True
        """
        tensor = np.asarray(tensor)
        axes = as_factor_axes(range(self.degree) if axes is None else axes, tensor.shape)
        if len(axes) < self.degree:
            raise ValueError(f"a polynomial of degree {self.degree} needs at least {self.degree} axes, got {axes}")
        d = tensor.shape[axes[0]] if axes else 1
        out = np.zeros(tensor.shape, dtype=np.result_type(tensor.dtype, self._dtype()))
        for lam, c in self._numeric().items():
            if len(lam) > d:
                continue
            if lam == ():
                out += c * tensor
            else:
                out += (c / dim_specht(lam)) * apply_isotypic_proj(tensor, lam, axes=axes[: sum(lam)])
        return out

    def _dtype(self) -> np.dtype:
        """complex128 if a coefficient is complex (of any type, numpy's included), else float64."""
        return np.dtype(np.complex128 if any(np.iscomplexobj(c) for c in self._coefficients.values()) else np.float64)

    def _numeric(self) -> dict[Partition, Any]:
        """The coefficients as Python floats, or complexes if any is complex, for numpy arithmetic.

        Exact types (Fraction, big int) would otherwise make object arrays, and numpy scalars of
        other precisions (float32, complex64) would set the result dtype.
        """
        convert = complex if self._dtype() == np.complex128 else float
        return {lam: convert(c) for lam, c in self._coefficients.items()}

    # ------------------------------------------------------------------ arithmetic
    @staticmethod
    def _coerce(other) -> "SymmetricPolynomial | None":
        if isinstance(other, SymmetricPolynomial):
            return other
        if isinstance(other, Number):
            return SymmetricPolynomial.constant(other)
        return None

    def __add__(self, other) -> "SymmetricPolynomial":
        other = self._coerce(other)
        if other is None:
            return NotImplemented
        out = dict(self._coefficients)
        for lam, c in other._coefficients.items():
            out[lam] = out.get(lam, 0) + c
        return SymmetricPolynomial(out)

    __radd__ = __add__

    def __neg__(self) -> "SymmetricPolynomial":
        return SymmetricPolynomial({lam: -c for lam, c in self._coefficients.items()})

    def __sub__(self, other) -> "SymmetricPolynomial":
        other = self._coerce(other)
        if other is None:
            return NotImplemented
        return self + (-other)

    def __rsub__(self, other) -> "SymmetricPolynomial":
        return (-self) + other

    def __mul__(self, other) -> "SymmetricPolynomial":
        r"""Product with a scalar, or with another polynomial by the Littlewood–Richardson rule."""
        if isinstance(other, Number):
            return SymmetricPolynomial({lam: c * other for lam, c in self._coefficients.items()})
        if not isinstance(other, SymmetricPolynomial):
            return NotImplemented
        out: dict[Partition, Any] = {}
        for lam, a in self._coefficients.items():
            for mu, b in other._coefficients.items():
                for c, nu in littlewood_richardson(lam, mu):
                    out[nu] = out.get(nu, 0) + a * b * c
        return SymmetricPolynomial(out)

    __rmul__ = __mul__

    def __pow__(self, exponent: int) -> "SymmetricPolynomial":
        if type(exponent) is not int or exponent < 0:
            return NotImplemented
        result = SymmetricPolynomial.constant(1)
        for _ in range(exponent):
            result = result * self
        return result

    def __truediv__(self, scalar) -> "SymmetricPolynomial":
        if not isinstance(scalar, Number):
            return NotImplemented
        return SymmetricPolynomial({lam: c / scalar for lam, c in self._coefficients.items()})

    def __eq__(self, other) -> bool:
        other = self._coerce(other)
        if other is None:
            return NotImplemented
        return self._coefficients == other._coefficients

    def __hash__(self) -> int:
        # A constant equals its value (P == 1), so it must hash like it; 0 for the zero polynomial.
        if not self._coefficients:
            return hash(0)
        if list(self._coefficients) == [()]:
            return hash(self._coefficients[()])
        return hash(tuple(self._coefficients.items()))

    def __repr__(self) -> str:
        return f"SymmetricPolynomial({self._coefficients})"

    def __str__(self) -> str:
        if not self._coefficients:
            return "0"
        terms = []
        for lam, c in self._coefficients.items():
            name = "s" + "".join(map(str, lam)) if max(lam, default=0) < 10 else "s" + str(lam)
            if lam == ():
                terms.append(f"+ {c}" if not str(c).startswith("-") else f"- {str(c)[1:]}")
            elif c == 1:
                terms.append(f"+ {name}")
            elif c == -1:
                terms.append(f"- {name}")
            else:
                text = str(c)
                terms.append(f"- {text[1:]}*{name}" if text.startswith("-") else f"+ {text}*{name}")
        text = " ".join(terms)
        return text[2:] if text.startswith("+ ") else "-" + text[2:]
