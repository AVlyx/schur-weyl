// Kernels on tensors of (C^d)^{otimes n}: Jucys-Murphy elements and the Schur transform walk.
//
// Tensors are C-contiguous. T is double or std::complex<double>; the kernels are instantiated
// for both in tensor.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sw {

// out = X_{k+1} w = sum_{a < k} (a k) w for k >= 1, where w has d^(k+1) rows of `inner`
// contiguous entries: the row index holds the letters of tensor factors 0..k, factor 0 most
// significant, and the transposition (a k) exchanges the letters of factors a and k.
template <class T>
void jucys_murphy_apply(const T* w, T* out, int64_t d, int k, size_t inner);

// out += sum_i coefficients[i] * arrays[i], every array of length `size`.
template <class T>
void linear_combination(const std::vector<double>& coefficients, const std::vector<const T*>& arrays,
                        T* out, size_t size);

// Projects the m columns of `vectors` (row-major, one row per word) onto a joint eigenspace of the
// Jucys-Murphy elements, in place. The rows are the words of one weight space, which every X_k
// preserves; adjacent[(p - 1) * num_words + i] is the row of word i with the letters at positions
// p - 1 and p exchanged (positions 0-indexed, 1 <= p < n). Each step (k, target, c) replaces v by
// (X_k v - c v) / (target - c), killing the eigenvalue c of X_k = sum_{a < k} (a k) on positions
// 0..k-1 (1-indexed k).
struct ProjectionStep {
    int k;
    double target;
    double killed;
};
void jucys_murphy_projection(double* vectors, size_t m, const int64_t* adjacent, size_t num_words,
                             int n, const std::vector<ProjectionStep>& steps);

// The standard tableaux in a depth-first order of the tree that reaches each one from the
// row-reading tableau by one adjacent transposition: node i is tableau index[i] at depth depth[i]
// (the root, at depth 0, comes first). A node at depth D > 0 has as parent the last node before
// it at depth D - 1, reached by s_k with k = k[i] and r = r[i] = 1 / axial distance; then
// V_node = (P(s_k) V_parent - r V_parent) / sqrt(1 - r^2).
struct TableauWalk {
    size_t nodes = 0;
    const int64_t* index = nullptr;
    const int64_t* depth = nullptr;
    const int64_t* k = nullptr;
    const double* r = nullptr;
};

// The packed isometries V_{lam,T} (see schur_weyl.schur_transform): each has `entries` entries,
// starting from v0 for the root; moves[(k - 1) * entries + e] is the entry that P(s_k) sends to e.
struct PackedIsometries {
    size_t entries = 0;
    const double* v0 = nullptr;
    const int64_t* moves = nullptr;
    size_t num_moves = 0;
};

// out[s, a, b] = sum over the entries e of column s (starts[s] <= e < starts[s + 1], the last
// column running to the end) of V_{T_a}[e] * psi[e, b]: out is (num_columns, f, batch).
template <class T>
void schur_apply(const PackedIsometries& isometries, const TableauWalk& walk, const int64_t* starts,
                 size_t num_columns, size_t f, const T* psi, size_t batch, T* out);

// The transpose of schur_apply: out[e, b] = sum_a V_{T_a}[e] * blocks[s, a, b], with s the column
// holding entry e: blocks is (num_columns, f, batch) and out is (entries, batch). The moves must
// keep every entry in its column, as those of the Schur transform do.
template <class T>
void schur_apply_inverse(const PackedIsometries& isometries, const TableauWalk& walk, const int64_t* starts,
                         size_t num_columns, size_t f, const T* blocks, size_t batch, T* out);

// out[a, rows[e], cols[e]] = V_{T_a}[e]: out is (f, dimension, num_columns), zero elsewhere.
void schur_dense(const PackedIsometries& isometries, const TableauWalk& walk, const int64_t* rows,
                 const int64_t* cols, size_t f, size_t dimension, size_t num_columns, double* out);

}  // namespace sw
