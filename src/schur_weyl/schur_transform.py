r"""The Schur transform: an explicit unitary realising Schur–Weyl duality.

The Schur transform is a real orthogonal $d^n \times d^n$ matrix $U$ that
block-diagonalizes the permutation action $P(\sigma)$ and the diagonal action
$g^{\otimes n}$ at the same time,

$$
U P(\sigma) U^{\mathsf T} = \bigoplus_\lambda \mathbb{1}_{\dim V_\lambda^d} \otimes \rho^\lambda(\sigma),
\qquad
U g^{\otimes n} U^{\mathsf T} = \bigoplus_\lambda q_\lambda(g) \otimes \mathbb{1}_{f^\lambda},
$$

with $\rho^\lambda$ the irreducible representations of $S_n$ in Young's
orthogonal form ([`young_orthogonal`][schur_weyl.young_orthonormal.young_orthogonal])
and $q_\lambda$ those of $GL_d$. `schur_transform(d, n)` gives the same
transform as one isometry $V_{\lambda, T}$ per partition $\lambda$ and standard
tableau $T$; `schur_transform_matrix(d, n)` stacks them into $U$. Both hold
$d^{2n}$ numbers; to transform a tensor, `apply_schur_transform` computes
$U\psi$, split by $\lambda$, from one isometry per partition, and
`apply_inverse_schur_transform` goes back, from the blocks to the tensor.
`gl_irrep(lam, g)` is the matrix $q_\lambda(g)$, in the same basis. The
construction is deterministic and real, with no eigensolver: it projects onto a
joint eigenspace of the Jucys–Murphy elements for one tableau, and reaches the
others with adjacent transpositions, exactly as in Young's orthogonal form, so
the bases are aligned.

Examples:
    >>> import numpy as np
    >>> from schur_weyl import schur_transform, schur_transform_matrix
    >>> {lam: block.shape for lam, block in schur_transform(2, 2).items()}
    {(2,): (1, 4, 3), (1, 1): (1, 4, 1)}
    >>> U = schur_transform_matrix(2, 3)
    >>> bool(np.allclose(U @ U.T, np.eye(8)))
    True

# Construction

In plain-text notation, the transform is

    U : (C^d)^{otimes n} -> (+)_lam  V_lam^d (x) S^lam,

with the S_n factor in Young's orthogonal basis (`young_orthonormal`).

For every lam |- n with len(lam) <= d and every standard tableau T of shape lam
there is an isometry V_{lam,T} : C^{dim_weyl(lam, d)} -> (C^d)^{otimes n} with

    P(sigma) V_{lam,T} = sum_{T'} rho^lam(sigma)[T', T] V_{lam,T'}       (S_n acts on the tableau index)
    V_{lam,T}^dagger g^{otimes n} V_{lam,T'} = delta_{T,T'} q_lam(g)     (GL_d acts on the columns)

where P(sigma) is the permutation action of `isotypic._perm_index_map` (the tensor factor at
position i moves to position sigma(i)) and rho^lam = `young_orthogonal`.

Construction (deterministic, no eigensolver, everything real):
  1. T0 is the row-reading tableau of lam (1..lam_1 in the first row, and so on).  The joint
     eigenspace of the Jucys-Murphy elements X_j = sum_{i<j} P((i j)) with eigenvalues cont_T0(j)
     is projected onto with the product  prod_j prod_c (X_j - c) / (cont_T0(j) - c),  c running over
     the contents of the other addable corners of the shape of T0 restricted to 1..j-1.
  2. For each SSYT S of shape lam with entries in 1..d (in `semi_standard_young_tableau` order),
     w_S is the word with letter S(i, j) at position T0(i, j), i.e. the row reading word of S.
     The columns of V_{lam,T0} are the Gram-Schmidt orthonormalisation of P_T0 e_{w_S}.
     Sign convention: <e_{w_S}, column S of V_{lam,T0}> > 0.  Column S is a weight vector of
     weight content(S) under the diagonal torus: it lives on the words of content content(S).
     Columns of different weights are orthogonal, so the projection and the Gram-Schmidt are
     done one weight space at a time, and every V_{lam,T} is stored block sparse.
  3. The other tableaux are reached by adjacent transpositions s_k:
        V_{s_k T} = (P(s_k) V_T - r V_T) / sqrt(1 - r^2),   r = 1 / axial_distance(T, k),
     which is exactly the column of Young's orthogonal form, so the bases are aligned.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from functools import lru_cache
from itertools import combinations_with_replacement, pairwise
from math import prod
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from . import _backend
from ._validation import as_axes, as_factor_axes, as_int, as_partition
from .dimensions import dim_specht, dim_weyl
from .tableaux import semi_standard_young_tableau
from .young_diagrams import _addable_corners, partitions
from .young_orthonormal import _young_generator_data, syt_basis

if TYPE_CHECKING:
    from scipy.sparse import csr_array


def _row_reading_tableau(lam: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """The SYT filled with 1..n row by row."""
    out, start = [], 1
    for part in lam:
        out.append(tuple(range(start, start + part)))
        start += part
    return tuple(out)


# ------------------------------------------------------------ weight spaces


def _strides(d: int, n: int) -> np.ndarray:
    """The word w_0 w_1 ... w_{n-1} (letters 0..d-1) is basis vector sum_p w_p * strides[p]."""
    return d ** np.arange(n - 1, -1, -1)


@lru_cache(maxsize=None)
def _weight_spaces(d: int, n: int) -> tuple[np.ndarray, dict[tuple[int, ...], np.ndarray]]:
    """(digits, spaces): digits[w, p] is the letter at position p of the word w, and spaces maps
    each content (count of each letter) to the sorted indices of the words with that content.

    Permuting the positions keeps the content, so every P(sigma) maps each weight space to itself.
    """
    words = np.arange(d**n)
    digits = ((words[:, None] // _strides(d, n)) % d).astype(np.int8)
    counts = np.stack([(digits == letter).sum(axis=1) for letter in range(d)], axis=1)
    key = counts @ (n + 1) ** np.arange(d)
    order = np.argsort(key, kind="stable")  # stable: the words of one content stay sorted
    spaces = {}
    for chunk in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        chunk.flags.writeable = False
        spaces[tuple(int(c) for c in counts[chunk[0]])] = chunk
    digits.flags.writeable = False
    return digits, spaces


def _swap_positions(d: int, n: int, words: np.ndarray, p: int, q: int) -> np.ndarray:
    """The words with the letters at positions p and q exchanged: P((p q)) e_w = e_{swap(w)}."""
    digits, _ = _weight_spaces(d, n)
    strides = _strides(d, n)
    dp = digits[words, p].astype(np.int64)
    dq = digits[words, q].astype(np.int64)
    return words + (dq - dp) * (strides[p] - strides[q])


@lru_cache(maxsize=None)
def _adjacent_moves(d: int, n: int, content: tuple[int, ...]) -> dict[int, np.ndarray]:
    """{k: m} with m[i] the position, in the sorted weight space of `content`, of word i with
    the letters at positions k-1 and k exchanged (1 <= k < n)."""
    words = _weight_spaces(d, n)[1][content]
    moves = {k: np.searchsorted(words, _swap_positions(d, n, words, k - 1, k)) for k in range(1, n)}
    for m in moves.values():
        m.flags.writeable = False
    return moves


@lru_cache(maxsize=None)
def _projection_steps(T0) -> tuple[tuple[int, int, int], ...]:
    """The steps (k, target, c) projecting onto the joint Jucys-Murphy eigenspace of T0.

    X_k acts on the T0 eigenspace of X_1..X_{k-1} with one eigenvalue per addable corner of the
    shape of T0 restricted to 1..k-1; v <- (X_k v - c v) / (target - c) kills the eigenvalue c
    of each corner but the one holding k, whose content is target.
    """
    n = sum(len(row) for row in T0)
    pos = {v: (i, j) for i, row in enumerate(T0) for j, v in enumerate(row)}
    shape: list[int] = []  # the shape of T0 restricted to the entries 1..k-1
    steps = []
    for k in range(1, n + 1):
        i, j = pos[k]
        target = j - i
        for ci, cj in _addable_corners(tuple(shape)):
            if cj - ci != target:
                steps.append((k, target, cj - ci))
        if i == len(shape):
            shape.append(0)
        shape[i] += 1
    return tuple(steps)


@lru_cache(maxsize=None)
def _adjacent_move_array(d: int, n: int, content: tuple[int, ...]) -> np.ndarray:
    """`_adjacent_moves(d, n, content)` stacked: row k - 1 is the map of s_k, shape (n - 1, words)."""
    words = _weight_spaces(d, n)[1][content]
    moves = _adjacent_moves(d, n, content)
    stacked = np.empty((max(n - 1, 0), len(words)), dtype=np.int64)
    for k in range(1, n):
        stacked[k - 1] = moves[k]
    stacked.flags.writeable = False
    return stacked


def _jucys_murphy_projection(vectors: np.ndarray, T0, d: int, content: tuple[int, ...]) -> np.ndarray:
    """Project the columns of `vectors` onto the joint Jucys-Murphy eigenspace of T0.

    The rows of `vectors` are the sorted words of the weight space of `content`, which every
    X_k preserves.
    """
    n = sum(len(row) for row in T0)
    steps = _projection_steps(T0)
    core = _backend.core
    if core is not None:
        adjacent = _adjacent_move_array(d, n, content)
        return core.jucys_murphy_projection(np.ascontiguousarray(vectors, dtype=np.float64), adjacent, n, steps)
    words = _weight_spaces(d, n)[1][content]
    moves_k = None
    moves: list[np.ndarray] = []  # set on the first step, as moves_k starts as None
    for k, target, c in steps:
        if k != moves_k:
            moves = [np.searchsorted(words, _swap_positions(d, n, words, a, k - 1)) for a in range(k - 1)]
            moves_k = k
        xv = sum((vectors[m] for m in moves), np.zeros_like(vectors))
        vectors = (xv - c * vectors) / (target - c)
    return vectors


@lru_cache(maxsize=None)
def _packed_layout(lam: tuple[int, ...], d: int):
    """The nonzero pattern shared by every V_{lam,T}, and V_{lam,T0} in it.

    Column s of V_{lam,T} lies in the weight space of content(S_s), S_s the s-th SSYT: the
    T0 column does (see the module doc), and the steps to the other tableaux permute positions,
    which keeps the weight.  So V_{lam,T} is stored packed: entry e is row rows[e], column
    cols[e], the entries sorted by column, and by row inside a column; starts[s] is the first
    entry of column s.  moves[k - 1] is the entry permutation of P(s_k): (P(s_k) V)[packed] =
    V[packed][moves[k - 1]].  v0 is V_{lam,T0} packed: per weight, the SSYT words projected onto
    the T0 Jucys-Murphy eigenspace and orthonormalised (Gram-Schmidt, as a sign-fixed QR).
    All arrays are read-only.
    """
    n = sum(lam)
    _, spaces = _weight_spaces(d, n)
    T0 = _row_reading_tableau(lam)
    positions = [v - 1 for row in T0 for v in row]
    strides = _strides(d, n)

    by_content: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    ssyts = list(semi_standard_young_tableau(lam, d))
    for col, S in enumerate(ssyts):
        letters = [letter - 1 for row in S for letter in row]
        word = np.zeros(n, dtype=np.int64)
        word[positions] = letters
        content = tuple(letters.count(letter) for letter in range(d))
        by_content.setdefault(content, []).append((col, int(word @ strides)))

    column_values: list[np.ndarray] = [np.empty(0)] * len(ssyts)
    column_content: list[tuple[int, ...]] = [()] * len(ssyts)
    for content, entries in by_content.items():
        words = spaces[content]
        vectors = np.zeros((len(words), len(entries)))
        vectors[np.searchsorted(words, [w for _, w in entries]), np.arange(len(entries))] = 1.0
        q, r = np.linalg.qr(_jucys_murphy_projection(vectors, T0, d, content))
        diag = np.diag(r)
        if np.abs(diag).min(initial=np.inf) < 1e-9:
            raise RuntimeError(f"projected SSYT words are not independent for lam={lam}, d={d}")
        q = q * np.sign(diag)
        for j, (col, _) in enumerate(entries):
            column_values[col] = q[:, j]
            column_content[col] = content

    lengths = [len(spaces[c]) for c in column_content]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    rows = np.concatenate([spaces[c] for c in column_content]).astype(np.int64, copy=False)
    cols = np.repeat(np.arange(len(ssyts), dtype=np.int64), lengths)
    v0 = np.concatenate(column_values)
    moves = np.empty((max(n - 1, 0), len(rows)), dtype=np.int64)
    for k in range(1, n):
        moves[k - 1] = starts[cols] + np.concatenate([_adjacent_moves(d, n, c)[k] for c in column_content])
    for array in (rows, cols, starts, v0, moves):
        array.flags.writeable = False
    return rows, cols, starts, moves, v0


@lru_cache(maxsize=None)
def _tableau_walk(lam: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A depth-first walk through a tree of the standard tableaux of shape lam.

    The tree is breadth-first from the row-reading tableau T0: each tableau S = s_k T is reached
    from the first tableau T that leads to it, trying k = 1, ..., n-1 in order.  The walk lists
    the nodes depth first, as read-only arrays (index, depth, k, r): node i is
    syt_basis(lam)[index[i]] at depth depth[i], the root first.  Its parent is the last node
    before it at depth depth[i] - 1, and k[i], r[i] = 1 / axial_distance(parent, k) give
        V_node = (P(s_k) V_parent - r V_parent) / sqrt(1 - r^2).
    """
    n = sum(lam)
    axial, partner = _young_generator_data(lam)
    root = syt_basis(lam).index(_row_reading_tableau(lam))
    children: dict[int, list[tuple[int, int, float]]] = {}
    seen = {root}
    queue = deque([root])
    while queue:
        T = queue.popleft()
        for k in range(1, n):
            S = int(partner[k - 1, T])
            if S in seen:  # includes S == T: k and k+1 share a row or column of T
                continue
            children.setdefault(T, []).append((S, k, 1.0 / int(axial[k - 1, T])))
            seen.add(S)
            queue.append(S)

    walk: list[tuple[int, int, int, float]] = []
    stack = [(root, 0, 0, 0.0)]
    while stack:
        node = stack.pop()
        walk.append(node)
        for S, k, r in children.get(node[0], ()):
            stack.append((S, node[1] + 1, k, r))
    index, depth, ks = (np.array([node[i] for node in walk], dtype=np.int64) for i in range(3))
    rs = np.array([node[3] for node in walk], dtype=np.float64)
    for array in (index, depth, ks, rs):
        array.flags.writeable = False
    return index, depth, ks, rs


def _packed_isometries(lam: tuple[int, ...], d: int):
    """Yield (a, V_{lam,T_a} packed as in `_packed_layout`) for every standard tableau T_a.

    Along `_tableau_walk`, so only the tableaux on the current path are held in memory.  Each
    step is V_S = (P(s_k) V_T - r V_T) / sqrt(1 - r^2).
    """
    _, _, _, moves, v0 = _packed_layout(lam, d)
    path: list[np.ndarray] = []
    for a, depth, k, r in zip(*(column.tolist() for column in _tableau_walk(lam))):
        if depth == 0:
            v = v0
        else:
            parent = path[depth - 1]
            v = (parent[moves[k - 1]] - r * parent) / np.sqrt(1.0 - r * r)
        del path[depth:]
        path.append(v)
        yield a, v


_SPARSE_TOL = 1e-12
"""Entries below this magnitude are left out of sparse output. They are rounding residue of
entries that vanish exactly: the nonzero entries of the isometries are far larger."""


def _scipy_sparse():
    try:
        import scipy.sparse
    except ImportError as error:
        raise ImportError("sparse output needs scipy: pip install scipy, or schur-weyl[sparse]") from error
    return scipy.sparse


def _read_only(matrix):
    """The sparse matrix, with its arrays made read-only (it is shared through a cache)."""
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.flags.writeable = False
    return matrix


@overload
def schur_transform(d: int, n: int, sparse: Literal[False] = False) -> dict[tuple[int, ...], np.ndarray]: ...
@overload
def schur_transform(d: int, n: int, sparse: Literal[True]) -> dict[tuple[int, ...], tuple[csr_array, ...]]: ...
def schur_transform(d: int, n: int, sparse: bool = False) -> dict[tuple[int, ...], Any]:
    """The Schur transform of (C^d)^{otimes n}, as one isometry per (lam, standard tableau).

    Args:
        d (int): The local dimension
        n (int): The number of tensor factors
        sparse (bool): Return scipy sparse matrices instead of dense arrays (needs scipy).
            The isometries are sparse: column s lives on the words of content
            content(S_s) only. Entries below 1e-12, the rounding residue of entries that
            vanish exactly, are left out.

    Returns:
        dict[tuple[int, ...], np.ndarray]: for each lam |- n with len(lam) <= d, a read-only
            array V of shape (dim_specht(lam), d**n, dim_weyl(lam, d)) with V[a] = V_{lam,T_a},
            T_a = syt_basis(lam)[a] the tableau indexing row/column a of `young_orthogonal`.
            Column s of every V[a] corresponds to semi_standard_young_tableau(lam, d)[s].
            With sparse=True, V is instead a tuple of dim_specht(lam) read-only
            scipy.sparse.csr_array of shape (d**n, dim_weyl(lam, d)), V[a] = V_{lam,T_a}.

    Examples:
        >>> import numpy as np
        >>> V = schur_transform(2, 2)
        >>> {lam: block.shape for lam, block in V.items()}
        {(2,): (1, 4, 3), (1, 1): (1, 4, 1)}
        >>> np.round(V[(1, 1)][0, :, 0] * np.sqrt(2), 12) + 0.0   # the singlet
        array([ 0.,  1., -1.,  0.])
    """
    d, n = as_int(d, "d", 1), as_int(n, "n", 0)
    # The caches are keyed by (d, n) alone, however the function is called.
    return _schur_transform_sparse(d, n) if sparse else _schur_transform_dense(d, n)


def _clear_schur_transform_caches() -> None:
    """Empty the caches of schur_transform, dense and sparse."""
    _schur_transform_dense.cache_clear()
    _schur_transform_sparse.cache_clear()


# schur_transform was an lru_cache wrapper up to 1.1.0; keep its cache_clear().
setattr(schur_transform, "cache_clear", _clear_schur_transform_caches)  # noqa: B010


@lru_cache(maxsize=None)
def _schur_transform_dense(d: int, n: int) -> dict[tuple[int, ...], np.ndarray]:
    core = _backend.core
    out: dict[tuple[int, ...], np.ndarray] = {}
    for lam in partitions(n, max_height=d):
        rows, cols, starts, moves, v0 = _packed_layout(lam, d)
        f = len(syt_basis(lam))
        if core is not None:
            blocks = core.schur_dense(v0, moves, *_tableau_walk(lam), rows, cols, f, d**n, len(starts))
        else:
            blocks = np.zeros((f, d**n, len(starts)))
            for a, v in _packed_isometries(lam, d):
                blocks[a][rows, cols] = v
        blocks.flags.writeable = False
        out[lam] = blocks
    return out


@lru_cache(maxsize=None)
def _schur_transform_sparse(d: int, n: int) -> dict[tuple[int, ...], tuple[csr_array, ...]]:
    sp = _scipy_sparse()
    out = {}
    for lam in partitions(n, max_height=d):
        rows, cols, starts, _, _ = _packed_layout(lam, d)
        blocks: list[Any] = [None] * len(syt_basis(lam))
        for a, v in _packed_isometries(lam, d):
            keep = np.abs(v) >= _SPARSE_TOL
            matrix = sp.csr_array((v[keep], (rows[keep], cols[keep])), shape=(d**n, len(starts)))
            blocks[a] = _read_only(matrix)
        out[lam] = tuple(blocks)
    return out


@overload
def symmetric_subspace_isometry(d: int, k: int, sparse: Literal[False] = False) -> np.ndarray: ...
@overload
def symmetric_subspace_isometry(d: int, k: int, sparse: Literal[True]) -> csr_array: ...
def symmetric_subspace_isometry(d: int, k: int, sparse: bool = False) -> np.ndarray | csr_array:
    r"""The isometry V from the symmetric subspace Sym^k(C^d) into (C^d)^{otimes k}.

    Column s is the normalized symmetrization of the basis word i_1 <= ... <= i_k, the s-th
    tuple in lexicographic order (as itertools.combinations_with_replacement(range(d), k)
    lists them): the sum of the distinct rearrangements of the word, divided by the square
    root of their number. V is real, V^T V = 1, and V V^T is the projector onto the
    symmetric subspace, isotypic_proj((k,), d). It is the lam = (k) block of the Schur
    transform, `schur_transform(d, k)[(k,)][0]`, computed directly and exactly.

    Args:
        d (int): The local dimension
        k (int): The number of tensor factors
        sparse (bool): Return a scipy.sparse.csr_array (needs scipy); it has d**k nonzeros.

    Returns:
        np.ndarray: shape (d**k, comb(d + k - 1, k)), or a csr_array of that shape

    Examples:
        >>> import numpy as np
        >>> V = symmetric_subspace_isometry(2, 2)
        >>> np.round(V * np.sqrt(2), 12)        # columns |00>, (|01> + |10>)/sqrt(2), |11>
        array([[1.41421356, 0.        , 0.        ],
               [0.        , 1.        , 0.        ],
               [0.        , 1.        , 0.        ],
               [0.        , 0.        , 1.41421356]])
    """
    d, k = as_int(d, "d", 1), as_int(k, "k", 0)
    sorted_words = list(combinations_with_replacement(range(d), k))
    tuples = np.array(sorted_words, dtype=np.int64).reshape(len(sorted_words), k)
    words = np.indices((d,) * k, dtype=np.int64).reshape(k, d**k).T
    weights = d ** np.arange(k - 1, -1, -1, dtype=np.int64)
    # tuples are sorted, so their codes increase; each word goes to the tuple of its sorted letters
    column = np.searchsorted(tuples @ weights, np.sort(words, axis=1) @ weights)
    values = 1.0 / np.sqrt(np.bincount(column, minlength=len(tuples))[column])
    shape = (d**k, len(tuples))
    if sparse:
        return _scipy_sparse().csr_array((values, (np.arange(d**k), column)), shape=shape)
    out = np.zeros(shape)
    out[np.arange(d**k), column] = values
    return out


def schur_transform_matrix(d: int, n: int) -> np.ndarray:
    """The full Schur transform as a real orthogonal d^n x d^n matrix U.

    The rows are grouped by lam in `partitions(n)` order; inside a block, row (s, a) =
    s * dim_specht(lam) + a is column s of V_{lam,T_a}.  Hence

        U P(sigma) U^T = (+)_lam  1_{dim_weyl(lam, d)} (x) young_orthogonal(lam, sigma)
        U g^{otimes n} U^T = (+)_lam  q_lam(g) (x) 1_{dim_specht(lam)}

    Examples:
        >>> import numpy as np
        >>> U = schur_transform_matrix(2, 3)
        >>> bool(np.allclose(U @ U.T, np.eye(8)))
        True
    """
    rows = [np.transpose(V, (2, 0, 1)).reshape(-1, d**n) for V in schur_transform(d, n).values()]
    return np.concatenate(rows, axis=0)


def apply_schur_transform(tensor: np.ndarray, axes: tuple[int, ...] | None = None) -> dict[tuple[int, ...], np.ndarray]:
    """Apply the Schur transform U to a tensor, without building U.

    The coordinates are those of `schur_transform_matrix`, split by lam: entry [s, a] of the
    lam block is <column s of V_{lam,T_a}, psi>, so the flattened blocks, concatenated in order,
    are U @ psi.  Each V_{lam,T} is block sparse, one block per weight space, and is only
    held packed, along the current path of a depth-first walk through the standard tableaux,
    so the memory used is a few copies of the tensor, against d^{2n} for U.

    Args:
        tensor (np.ndarray): The tensor; the axes named in `axes` are the n tensor factors, in
            slot order, and must all have the same length d.  Every other axis is a batch axis.
        axes (tuple[int, ...] | None): The tensor-factor axes. Defaults to all the axes.

    Returns:
        dict[tuple[int, ...], np.ndarray]: for each lam |- n with len(lam) <= d, an array of shape
            (dim_weyl(lam, d), dim_specht(lam)) + the batch shape, the batch axes in their
            original order.

    Examples:
        >>> import numpy as np
        >>> psi = np.random.default_rng(0).normal(size=(2, 2, 2))
        >>> blocks = apply_schur_transform(psi)
        >>> {lam: block.shape for lam, block in blocks.items()}
        {(3,): (4, 1), (2, 1): (2, 2)}
        >>> flat = np.concatenate([block.reshape(-1) for block in blocks.values()])
        >>> bool(np.allclose(flat, schur_transform_matrix(2, 3) @ psi.reshape(-1)))
        True

        With a batch axis (here the last one), each column is transformed separately:

        >>> batch = np.random.default_rng(1).normal(size=(3, 3, 5))
        >>> apply_schur_transform(batch, axes=(0, 1))[(1, 1)].shape
        (3, 1, 5)
    """
    tensor = np.asarray(tensor)
    axes = as_factor_axes(range(tensor.ndim) if axes is None else axes, tensor.shape)
    if not axes:
        raise ValueError("expected at least one tensor-factor axis")
    n, d = len(axes), tensor.shape[axes[0]]
    batch_shape = tuple(length for a, length in enumerate(tensor.shape) if a not in axes)
    dtype = np.result_type(tensor.dtype, np.float64)
    psi = np.moveaxis(tensor, axes, range(n)).reshape(d**n, -1).astype(dtype, copy=False)

    core = _backend.core if dtype in (np.dtype(np.float64), np.dtype(np.complex128)) else None
    out: dict[tuple[int, ...], np.ndarray] = {}
    for lam in partitions(n, max_height=d):
        rows, _, starts, moves, v0 = _packed_layout(lam, d)
        packed_psi = psi[rows]
        f = len(syt_basis(lam))
        if core is not None:
            block = core.schur_apply(v0, moves, *_tableau_walk(lam), starts, f, packed_psi)
            out[lam] = block.reshape(block.shape[:2] + batch_shape)
            continue
        block = np.empty((len(starts), f, psi.shape[1]), dtype=dtype)
        for a, v in _packed_isometries(lam, d):
            # column s of V_T dotted with psi: a sum over the entries of column s
            block[:, a] = np.add.reduceat(v[:, None] * packed_psi, starts, axis=0)
        out[lam] = block.reshape(block.shape[:2] + batch_shape)
    return out


def apply_inverse_schur_transform(
    blocks: Mapping[tuple[int, ...], np.ndarray], d: int, axes: tuple[int, ...] | None = None
) -> np.ndarray:
    """Apply the inverse Schur transform U^T to blocks, without building U.

    Undoes `apply_schur_transform`: with the same axes, it gives the tensor back.  The blocks may
    be changed in between, which is how to apply an operator that is block diagonal in the
    Schur basis: q_lam (x) 1 acts on the first axis of the lam block, 1 (x) rho^lam on the
    second.  Blocks left out count as zero, so passing one block alone gives the component of
    the tensor in that isotypic subspace.

    Args:
        blocks (Mapping[tuple[int, ...], np.ndarray]): for each lam, all partitions of the same n
            with at most d rows, an array of shape (dim_weyl(lam, d), dim_specht(lam)) + the batch
            shape, the same batch shape for all.  At least one block.
        d (int): The local dimension
        axes (tuple[int, ...] | None): Where the n tensor factors go in the result, in slot order.
            The batch axes fill the other places, in order.  Defaults to the first n axes.

    Returns:
        np.ndarray: The tensor, with n axes of length d and the batch axes

    Examples:
        >>> import numpy as np
        >>> from schur_weyl import apply_isotypic_proj
        >>> psi = np.random.default_rng(0).normal(size=(2, 2, 2))
        >>> blocks = apply_schur_transform(psi)
        >>> bool(np.allclose(apply_inverse_schur_transform(blocks, d=2), psi))
        True

        One block alone is an isotypic projection:

        >>> part = apply_inverse_schur_transform({(2, 1): blocks[(2, 1)]}, d=2)
        >>> bool(np.allclose(part, apply_isotypic_proj(psi, (2, 1))))
        True
    """
    d = as_int(d, "d", 1)
    if not blocks:
        raise ValueError("expected at least one block")
    arrays = {as_partition(lam): np.asarray(block) for lam, block in blocks.items()}
    if len(arrays) != len(blocks):
        raise ValueError(f"the same partition is given twice in {list(blocks)}")
    if len({sum(lam) for lam in arrays}) != 1:
        raise ValueError(f"the blocks must belong to partitions of the same n, got {list(arrays)}")
    n = sum(next(iter(arrays)))
    batch_shape = next(iter(arrays.values())).shape[2:]
    for lam, block in arrays.items():
        if len(lam) > d:
            raise ValueError(f"{lam} has more than d={d} rows: it has no block")
        expected = (dim_weyl(lam, d), dim_specht(lam)) + batch_shape
        if block.shape != expected:
            raise ValueError(f"expected a block of shape {expected} for lam={lam}, got {block.shape}")
    axes = as_axes(range(n) if axes is None else axes, n + len(batch_shape))
    if len(axes) != n:
        raise ValueError(f"expected {n} axes for partitions of {n}, got {len(axes)}")

    dtype = np.result_type(np.float64, *(block.dtype for block in arrays.values()))
    batch = prod(batch_shape)
    core = _backend.core if dtype in (np.dtype(np.float64), np.dtype(np.complex128)) else None
    psi = np.zeros((d**n, batch), dtype=dtype)
    for lam, block in arrays.items():
        rows, cols, starts, moves, v0 = _packed_layout(lam, d)
        block = block.reshape(block.shape[:2] + (batch,))
        if core is not None:
            contiguous = np.ascontiguousarray(block, dtype=dtype)
            packed = core.schur_apply_inverse(v0, moves, *_tableau_walk(lam), starts, contiguous)
        else:
            packed = np.zeros((len(rows), batch), dtype=dtype)
            for a, v in _packed_isometries(lam, d):
                packed += v[:, None] * block[:, a][cols]
        # the rows of one column are distinct, so each column can be added with plain indexing
        for first, last in pairwise([*starts.tolist(), len(rows)]):
            psi[rows[first:last]] += packed[first:last]
    return np.ascontiguousarray(np.moveaxis(psi.reshape((d,) * n + batch_shape), range(n), axes))


def gl_irrep(lam: tuple[int, ...], g: np.ndarray) -> np.ndarray:
    r"""The matrix $q_\lambda(g)$ of the irreducible representation $V_\lambda^d$ of $GL_d$.

    The counterpart of [`young_orthogonal`][schur_weyl.young_orthonormal.young_orthogonal] on the
    other side of the duality, in the basis of the Schur transform: row and column s belong to
    semi_standard_young_tableau(lam, d)[s], and

        U g^{otimes n} U^T = (+)_lam  gl_irrep(lam, g) (x) 1_{dim_specht(lam)}

    with U = schur_transform_matrix(d, n).  The entries are homogeneous polynomials of degree
    n = |lam| in those of g, so g need not be invertible.  q_lam(g h) = q_lam(g) q_lam(h),
    q_lam(g^dagger) = q_lam(g)^dagger (so q_lam(g) is unitary when g is), and its trace is the
    Schur polynomial s_lam at the eigenvalues of g.

    It is computed as V^T g^{otimes n} V from the isometry V of one tableau, with g applied to
    one tensor factor at a time: this takes d^n dim_weyl(lam, d) numbers, not d^{2n}.

    Args:
        lam (tuple[int, ...]): The partition
        g (np.ndarray): A d x d matrix, real or complex

    Returns:
        np.ndarray: shape (dim_weyl(lam, d), dim_weyl(lam, d)), which is (0, 0) if lam has more
            than d rows

    Examples:
        >>> import numpy as np
        >>> g = np.array([[1.0, 2.0], [3.0, 4.0]])
        >>> gl_irrep((1,), g)                     # the defining representation
        array([[1., 2.],
               [3., 4.]])
        >>> np.round(gl_irrep((1, 1), g), 12)     # the determinant
        array([[-2.]])
    """
    lam, g = as_partition(lam), np.asarray(g)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or not g.size:
        raise ValueError(f"expected a square matrix g, got shape {g.shape}")
    d, n = g.shape[0], sum(lam)
    dtype = np.result_type(g.dtype, np.float64)
    if len(lam) > d:
        return np.zeros((0, 0), dtype=dtype)
    rows, cols, starts, _, v0 = _packed_layout(lam, d)
    columns = len(starts)
    image = np.zeros((d**n, columns), dtype=dtype)
    image[rows, cols] = v0
    for i in range(n):  # g on factor i
        image = g @ image.reshape(d**i, d, d ** (n - 1 - i) * columns)
    image = image.reshape(d**n, columns)
    return np.add.reduceat(v0[:, None] * image[rows], starts, axis=0)
