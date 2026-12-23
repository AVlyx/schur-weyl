#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

#include "parallel.hpp"

namespace sw {

// ------------------------------------------------------------------ Jucys-Murphy

namespace {

// out (=|+=) (a k) w on the rows [first, last), a union of whole blocks of d * span rows, where span
// = d^(k - a) is the number of rows per letter of factor a (factor k, the last, has stride 1).
// Row (block, la, mid, lk) reads row (block, lk, mid, la): the letters of factors a and k swap.
template <class T>
void add_transposition(const T* w, T* out, int64_t d, int64_t span, int64_t first, int64_t last,
                       size_t inner, bool assign, int64_t first_mid = 0, int64_t last_mid = -1) {
    if (last_mid < 0) last_mid = span / d;
    for (int64_t block = first; block < last; block += d * span) {
        for (int64_t mid = first_mid; mid < last_mid; ++mid) {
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

// add_transposition over a range of units: unit u is (block, mid) = (u / mids, u % mids), the
// d * d rows (block, la, mid, lk) for all letters la, lk. Units are independent of each other.
template <class T>
void add_transposition_units(const T* w, T* out, int64_t d, int64_t span, size_t first_unit,
                             size_t last_unit, size_t inner, bool assign) {
    const size_t mids = static_cast<size_t>(span / d);
    size_t block = first_unit / mids, mid = first_unit % mids;
    for (size_t u = first_unit; u < last_unit; ++u) {
        const int64_t row = static_cast<int64_t>(block) * d * span;
        add_transposition(w, out, d, span, row, row + d * span, inner, assign, static_cast<int64_t>(mid),
                          static_cast<int64_t>(mid) + 1);
        if (++mid == mids) {
            mid = 0;
            ++block;
        }
    }
}

// Elements a parallel chunk should cover at least, so that threads pay off.
constexpr size_t kMinChunkElements = 32768;

// out[begin:end] += sum_i coefficients[i] * arrays[i][begin:end], in chunks so that every array's
// chunk stays in cache while it is read. A plain function: MSVC vectorises it worse in a lambda.
template <class T>
void combine_range(const double* coefficients, const T* const* arrays, size_t count, T* out, size_t begin,
                   size_t end) {
    constexpr size_t kChunk = 2048;
    for (size_t first = begin; first < end; first += kChunk) {
        const size_t last = std::min(end, first + kChunk);
        for (size_t i = 0; i < count; ++i) {
            const double c = coefficients[i];
            const T* from = arrays[i];
            for (size_t j = first; j < last; ++j) out[j] += c * from[j];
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
    // a = 0, 1, ..., k - 1. Threads split the units of a pass, or the tiles.
    inner = std::max<size_t>(inner, 1);
    const int64_t cache_rows = std::max<int64_t>(1, static_cast<int64_t>(32768 / inner));
    int split = 0;
    while (split < k && d * span[split] > cache_rows) ++split;
    const size_t units = static_cast<size_t>(rows / (d * d));
    const size_t min_units = std::max<size_t>(1, kMinChunkElements / (static_cast<size_t>(d * d) * inner));
    for (int a = 0; a < split; ++a) {
        parallel_for(units, min_units, [&](size_t first, size_t last) {
            add_transposition_units(w, out, d, span[a], first, last, inner, a == 0);
        });
    }
    if (split < k) {
        const int64_t tile = d * span[split];
        parallel_for(static_cast<size_t>(rows / tile), 1, [&](size_t first, size_t last) {
            for (size_t t = first; t < last; ++t) {
                const int64_t row = static_cast<int64_t>(t) * tile;
                for (int a = split; a < k; ++a) add_transposition(w, out, d, span[a], row, row + tile, inner, a == 0);
            }
        });
    }
}

template <class T>
void linear_combination(const std::vector<double>& coefficients, const std::vector<const T*>& arrays,
                        T* out, size_t size) {
    parallel_for(size, 2 * kMinChunkElements, [&](size_t begin, size_t end) {
        combine_range(coefficients.data(), arrays.data(), arrays.size(), out, begin, end);
    });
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

void check_starts(const int64_t* starts, size_t num_columns, size_t entries) {
    for (size_t s = 0; s < num_columns; ++s) {
        const int64_t end = s + 1 < num_columns ? starts[s + 1] : static_cast<int64_t>(entries);
        if (starts[s] < 0 || starts[s] > end || static_cast<size_t>(end) > entries) {
            throw std::invalid_argument("column starts out of range");
        }
    }
}

// V of node i, from the vector of its parent, into path[depth[i]].
void step_isometry(const PackedIsometries& isometries, const TableauWalk& walk, size_t i,
                   std::vector<std::vector<double>>& path) {
    const size_t entries = isometries.entries;
    const size_t depth = static_cast<size_t>(walk.depth[i]);
    if (path.size() <= depth) path.resize(depth + 1, std::vector<double>(entries));
    double* v = path[depth].data();
    if (depth == 0) {
        std::copy(isometries.v0, isometries.v0 + entries, v);
        return;
    }
    const double* parent = path[depth - 1].data();
    const int64_t* move = isometries.moves + static_cast<size_t>(walk.k[i] - 1) * entries;
    const double r = walk.r[i];
    const double norm = std::sqrt(1.0 - r * r);
    for (size_t e = 0; e < entries; ++e) v[e] = (parent[move[e]] - r * parent[e]) / norm;
}

// Calls visit(a, V_{T_a}) for every node of the walk. Threads take contiguous ranges of nodes;
// a range first rebuilds the vectors of its first node's ancestors (the last node before it at
// each smaller depth), then keeps only the current path. Ranges start at shallow nodes, the
// shallowest near each even split point, so that rebuilding costs little. Each vector is
// computed from the same parent as in a serial walk, so the results do not depend on the split.
template <class Visit>
void walk_isometries(const PackedIsometries& isometries, const TableauWalk& walk, Visit visit) {
    const size_t nodes = walk.nodes;
    const size_t min_nodes = std::max<size_t>(2, 8 * kMinChunkElements / std::max<size_t>(isometries.entries, 1));
    const size_t ranges = std::max<size_t>(1, std::min(nodes / min_nodes, static_cast<size_t>(num_threads()) * 2));
    std::vector<size_t> bounds{0};
    for (size_t c = 1; c < ranges; ++c) {
        const size_t ideal = c * nodes / ranges, window = nodes / (4 * ranges);
        size_t best = ideal;
        for (size_t i = ideal - std::min(ideal, window); i <= std::min(nodes - 1, ideal + window); ++i) {
            if (walk.depth[i] < walk.depth[best]) best = i;
        }
        if (best > bounds.back()) bounds.push_back(best);
    }
    bounds.push_back(nodes);
    parallel_for(bounds.size() - 1, 1, [&](size_t first_range, size_t last_range) {
        for (size_t range = first_range; range < last_range; ++range) {
            const size_t first = bounds[range], last = bounds[range + 1];
            std::vector<size_t> ancestors;
            for (size_t i = first, depth = static_cast<size_t>(walk.depth[first]); depth > 0 && i-- > 0;) {
                if (static_cast<size_t>(walk.depth[i]) == depth - 1) {
                    ancestors.push_back(i);
                    --depth;
                }
            }
            std::vector<std::vector<double>> path;
            for (size_t j = ancestors.size(); j-- > 0;) step_isometry(isometries, walk, ancestors[j], path);
            for (size_t i = first; i < last; ++i) {
                step_isometry(isometries, walk, i, path);
                visit(static_cast<size_t>(walk.index[i]), path[static_cast<size_t>(walk.depth[i])].data());
            }
        }
    });
}

}  // namespace

template <class T>
void schur_apply(const PackedIsometries& isometries, const TableauWalk& walk, const int64_t* starts,
                 size_t num_columns, size_t f, const T* psi, size_t batch, T* out) {
    check_walk(isometries, walk, f);
    const size_t entries = isometries.entries;
    check_starts(starts, num_columns, entries);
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

template <class T>
void schur_apply_inverse(const PackedIsometries& isometries, const TableauWalk& walk, const int64_t* starts,
                         size_t num_columns, size_t f, const T* blocks, size_t batch, T* out) {
    check_walk(isometries, walk, f);
    const size_t entries = isometries.entries;
    check_starts(starts, num_columns, entries);
    const auto end_of = [&](size_t s) {
        return s + 1 < num_columns ? static_cast<size_t>(starts[s + 1]) : entries;
    };
    for (size_t k = 0; k < isometries.num_moves; ++k) {
        const int64_t* move = isometries.moves + k * entries;
        for (size_t s = 0; s < num_columns; ++s) {
            const int64_t begin = starts[s], end = static_cast<int64_t>(end_of(s));
            for (int64_t e = begin; e < end; ++e) {
                if (move[e] < begin || move[e] >= end) throw std::invalid_argument("move leaves its column");
            }
        }
    }
    std::fill(out, out + entries * batch, T(0));
    if (batch == 0 || num_columns == 0) return;

    // Every tableau adds to every entry, so threads cannot split the walk without changing the
    // order of the sums. The moves stay inside a column, though, so the walk can be done for one
    // column at a time, and threads split the columns.
    const size_t column_work = std::max<size_t>(1, entries * walk.nodes * batch / num_columns);
    const size_t min_columns = std::max<size_t>(1, 4 * kMinChunkElements / column_work);
    parallel_for(num_columns, min_columns, [&](size_t first_column, size_t last_column) {
        std::vector<std::vector<double>> path;
        for (size_t s = first_column; s < last_column; ++s) {
            const size_t begin = static_cast<size_t>(starts[s]), length = end_of(s) - begin;
            T* target = out + begin * batch;
            for (size_t i = 0; i < walk.nodes; ++i) {
                const size_t depth = static_cast<size_t>(walk.depth[i]);
                if (path.size() <= depth) path.resize(depth + 1);
                if (path[depth].size() < length) path[depth].resize(length);
                double* v = path[depth].data();
                if (depth == 0) {
                    std::copy(isometries.v0 + begin, isometries.v0 + begin + length, v);
                } else {
                    const double* parent = path[depth - 1].data();
                    const int64_t* move = isometries.moves + static_cast<size_t>(walk.k[i] - 1) * entries + begin;
                    const double r = walk.r[i];
                    const double norm = std::sqrt(1.0 - r * r);
                    const int64_t offset = static_cast<int64_t>(begin);
                    for (size_t e = 0; e < length; ++e) v[e] = (parent[move[e] - offset] - r * parent[e]) / norm;
                }
                const T* row = blocks + (s * f + static_cast<size_t>(walk.index[i])) * batch;
                if (batch == 1) {
                    const T value = *row;
                    for (size_t e = 0; e < length; ++e) target[e] += v[e] * value;
                    continue;
                }
                for (size_t e = 0; e < length; ++e) {
                    const double x = v[e];
                    T* sums = target + e * batch;
                    for (size_t b = 0; b < batch; ++b) sums[b] += x * row[b];
                }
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
template void schur_apply_inverse<double>(const PackedIsometries&, const TableauWalk&, const int64_t*, size_t,
                                          size_t, const double*, size_t, double*);
template void schur_apply_inverse<Complex>(const PackedIsometries&, const TableauWalk&, const int64_t*, size_t,
                                           size_t, const Complex*, size_t, Complex*);

}  // namespace sw
