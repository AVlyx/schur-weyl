#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace sw {

// ------------------------------------------------------------------ Jucys-Murphy

namespace {

// out (=|+=) (a k) w on the rows [first, last), a union of whole blocks of d * span rows, where span
// = d^(k - a) is the number of rows per letter of factor a (factor k, the last, has stride 1).
// Row (block, la, mid, lk) reads row (block, lk, mid, la): the letters of factors a and k swap.
template <class T>
void add_transposition(const T* w, T* out, int64_t d, int64_t span, int64_t first, int64_t last,
                       size_t inner, bool assign) {
    const int64_t mids = span / d;
    for (int64_t block = first; block < last; block += d * span) {
        for (int64_t mid = 0; mid < mids; ++mid) {
            const int64_t base = block + mid * d;
            for (int64_t la = 0; la < d; ++la) {
                for (int64_t lk = 0; lk < d; ++lk) {
                    T* target = out + static_cast<size_t>(base + la * span + lk) * inner;
                    const T* from = w + static_cast<size_t>(base + lk * span + la) * inner;
                    if (inner == 1) {
                        *target = assign ? *from : *target + *from;
                    } else if (assign) {
                        std::copy(from, from + inner, target);
                    } else {
                        for (size_t i = 0; i < inner; ++i) target[i] += from[i];
                    }
                }
            }
        }
    }
}

}  // namespace

template <class T>
void jucys_murphy_apply(const T* w, T* out, int64_t d, int k, size_t inner) {
    if (k < 1) throw std::invalid_argument("X_{k+1} needs k >= 1");
    std::vector<int64_t> span(k + 1);  // rows per letter of factor j
    int64_t rows = 1;
    for (int j = k; j >= 0; --j) {
        span[j] = rows;
        rows *= d;
    }
    // (a k) only moves rows within blocks of d * span[a] rows. The transpositions whose blocks fit
    // in cache are applied block by block, all of them while the block is in cache; the others,
    // the first few a, get a streaming pass each. Every entry still adds its terms in the order
    // a = 0, 1, ..., k - 1.
    const int64_t cache_rows = std::max<int64_t>(1, static_cast<int64_t>(32768 / std::max<size_t>(inner, 1)));
    int split = 0;
    while (split < k && d * span[split] > cache_rows) ++split;
    for (int a = 0; a < split; ++a) add_transposition(w, out, d, span[a], 0, rows, inner, a == 0);
    if (split < k) {
        const int64_t tile = d * span[split];
        for (int64_t first = 0; first < rows; first += tile) {
            for (int a = split; a < k; ++a) {
                add_transposition(w, out, d, span[a], first, first + tile, inner, a == 0);
            }
        }
    }
}

template <class T>
void linear_combination(const std::vector<double>& coefficients, const std::vector<const T*>& arrays,
                        T* out, size_t size) {
    // In chunks, so that every array's chunk stays in cache while it is read.
    constexpr size_t kChunk = 2048;
    for (size_t first = 0; first < size; first += kChunk) {
        const size_t last = std::min(size, first + kChunk);
        for (size_t i = 0; i < arrays.size(); ++i) {
            const double c = coefficients[i];
            const T* from = arrays[i];
            for (size_t j = first; j < last; ++j) out[j] += c * from[j];
        }
    }
}

void jucys_murphy_projection(double* vectors, size_t m, const int64_t* adjacent, size_t num_words,
                             int n, const std::vector<ProjectionStep>& steps) {
    for (size_t e = 0; e < static_cast<size_t>(std::max(n - 1, 0)) * num_words; ++e) {
        if (adjacent[e] < 0 || static_cast<size_t>(adjacent[e]) >= num_words) {
            throw std::invalid_argument("adjacent move out of range");
        }
    }
    // moves[a][i]: where word i goes when the letters at positions a and q = k - 1 are exchanged,
    // for the current k. (a q) = (a a+1) (a+1 q) (a a+1), so each map is two lookups in the
    // adjacent maps away from the next one.
    std::vector<std::vector<size_t>> moves;
    int moves_k = -1;
    std::vector<double> applied(num_words * m);
    for (const ProjectionStep& step : steps) {
        if (step.k < 1 || step.k > n) throw std::invalid_argument("projection step out of range");
        if (step.k != moves_k) {
            moves_k = step.k;
            const int q = step.k - 1;
            moves.assign(q, std::vector<size_t>(num_words));
            for (int a = q - 1; a >= 0; --a) {
                const int64_t* swap = adjacent + static_cast<size_t>(a) * num_words;
                for (size_t i = 0; i < num_words; ++i) {
                    const size_t neighbour = static_cast<size_t>(swap[i]);
                    moves[a][i] = a == q - 1 ? neighbour
                                             : static_cast<size_t>(swap[moves[a + 1][neighbour]]);
                }
            }
        }
        for (size_t i = 0; i < num_words; ++i) {
            double* target = &applied[i * m];
            if (m == 1) {
                double sum = 0.0;
                for (const auto& move : moves) sum += vectors[move[i]];
                *target = sum;
            } else {
                std::fill(target, target + m, 0.0);
                for (const auto& move : moves) {
                    const double* from = vectors + move[i] * m;
                    for (size_t j = 0; j < m; ++j) target[j] += from[j];
                }
            }
        }
        const double scale = step.target - step.killed;
        for (size_t e = 0; e < num_words * m; ++e) {
            vectors[e] = (applied[e] - step.killed * vectors[e]) / scale;
        }
    }
}

// ------------------------------------------------------------------ Schur transform walk

namespace {

void check_walk(const PackedIsometries& isometries, const TableauWalk& walk, size_t f) {
    for (size_t i = 0; i < walk.nodes; ++i) {
        const bool root = i == 0;
        if (walk.index[i] < 0 || static_cast<size_t>(walk.index[i]) >= f ||
            (root ? walk.depth[i] != 0
                  : walk.depth[i] < 1 || walk.depth[i] > walk.depth[i - 1] + 1) ||
            (!root && (walk.k[i] < 1 || static_cast<size_t>(walk.k[i]) > isometries.num_moves ||
                       !(std::fabs(walk.r[i]) < 1.0)))) {
            throw std::invalid_argument("malformed tableau walk");
        }
    }
    for (size_t e = 0; e < isometries.num_moves * isometries.entries; ++e) {
        if (isometries.moves[e] < 0 || static_cast<size_t>(isometries.moves[e]) >= isometries.entries) {
            throw std::invalid_argument("move out of range");
        }
    }
}

// Calls visit(a, V_{T_a}) for every node of the walk, keeping only the current path.
template <class Visit>
void walk_isometries(const PackedIsometries& isometries, const TableauWalk& walk, Visit visit) {
    const size_t entries = isometries.entries;
    std::vector<std::vector<double>> path;
    for (size_t i = 0; i < walk.nodes; ++i) {
        const size_t depth = static_cast<size_t>(walk.depth[i]);
        if (path.size() <= depth) path.resize(depth + 1, std::vector<double>(entries));
        double* v = path[depth].data();
        if (depth == 0) {
            std::copy(isometries.v0, isometries.v0 + entries, v);
        } else {
            const double* parent = path[depth - 1].data();
            const int64_t* move = isometries.moves + static_cast<size_t>(walk.k[i] - 1) * entries;
            const double r = walk.r[i];
            const double norm = std::sqrt(1.0 - r * r);
            for (size_t e = 0; e < entries; ++e) v[e] = (parent[move[e]] - r * parent[e]) / norm;
        }
        visit(static_cast<size_t>(walk.index[i]), v);
    }
}

}  // namespace

template <class T>
void schur_apply(const PackedIsometries& isometries, const TableauWalk& walk, const int64_t* starts,
                 size_t num_columns, size_t f, const T* psi, size_t batch, T* out) {
    check_walk(isometries, walk, f);
    const size_t entries = isometries.entries;
    for (size_t s = 0; s < num_columns; ++s) {
        const int64_t end = s + 1 < num_columns ? starts[s + 1] : static_cast<int64_t>(entries);
        if (starts[s] < 0 || starts[s] > end || static_cast<size_t>(end) > entries) {
            throw std::invalid_argument("column starts out of range");
        }
    }
    walk_isometries(isometries, walk, [&](size_t a, const double* v) {
        for (size_t s = 0; s < num_columns; ++s) {
            const size_t end = s + 1 < num_columns ? static_cast<size_t>(starts[s + 1]) : entries;
            T* target = out + (s * f + a) * batch;
            if (batch == 1) {  // accumulate in a register
                T sum(0);
                for (size_t e = static_cast<size_t>(starts[s]); e < end; ++e) sum += v[e] * psi[e];
                *target = sum;
                continue;
            }
            std::fill(target, target + batch, T(0));
            for (size_t e = static_cast<size_t>(starts[s]); e < end; ++e) {
                const double x = v[e];
                const T* row = psi + e * batch;
                for (size_t b = 0; b < batch; ++b) target[b] += x * row[b];
            }
        }
    });
}

void schur_dense(const PackedIsometries& isometries, const TableauWalk& walk, const int64_t* rows,
                 const int64_t* cols, size_t f, size_t dimension, size_t num_columns, double* out) {
    check_walk(isometries, walk, f);
    for (size_t e = 0; e < isometries.entries; ++e) {
        if (rows[e] < 0 || static_cast<size_t>(rows[e]) >= dimension || cols[e] < 0 ||
            static_cast<size_t>(cols[e]) >= num_columns) {
            throw std::invalid_argument("entry position out of range");
        }
    }
    walk_isometries(isometries, walk, [&](size_t a, const double* v) {
        double* block = out + a * dimension * num_columns;
        for (size_t e = 0; e < isometries.entries; ++e) {
            block[static_cast<size_t>(rows[e]) * num_columns + static_cast<size_t>(cols[e])] = v[e];
        }
    });
}

// ------------------------------------------------------------------ instantiations

using Complex = std::complex<double>;

template void jucys_murphy_apply<double>(const double*, double*, int64_t, int, size_t);
template void jucys_murphy_apply<Complex>(const Complex*, Complex*, int64_t, int, size_t);
template void linear_combination<double>(const std::vector<double>&, const std::vector<const double*>&,
                                         double*, size_t);
template void linear_combination<Complex>(const std::vector<double>&, const std::vector<const Complex*>&,
                                          Complex*, size_t);
template void schur_apply<double>(const PackedIsometries&, const TableauWalk&, const int64_t*, size_t,
                                  size_t, const double*, size_t, double*);
template void schur_apply<Complex>(const PackedIsometries&, const TableauWalk&, const int64_t*, size_t,
                                   size_t, const Complex*, size_t, Complex*);

}  // namespace sw
