#include "combinatorics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sw {

namespace {

// Walks the partitions mu of n in order, keeping one vector per prefix mu[:t] on a stack:
// consecutive partitions share prefixes, so each prefix is extended only once. step(vector,
// size, k, out) turns the vector of a prefix into that of the prefix extended by the part k,
// returning the new size, or -1 to abort; leaf(b, vector) receives the vector of mus[b].
template <class Step, class Leaf>
bool walk_prefixes(const std::vector<Partition>& mus, std::vector<int64_t> root, int root_size,
                   Step step, Leaf leaf) {
    std::vector<std::vector<int64_t>> stack;
    std::vector<int> sizes;
    stack.push_back(std::move(root));
    sizes.push_back(root_size);
    const Partition* previous = nullptr;
    for (size_t b = 0; b < mus.size(); ++b) {
        const Partition& mu = mus[b];
        size_t t = 0;
        if (previous) {
            while (t < previous->size() && t < mu.size() && (*previous)[t] == mu[t]) ++t;
        }
        stack.resize(t + 1);
        sizes.resize(t + 1);
        for (; t < mu.size(); ++t) {
            std::vector<int64_t> next;
            const int size = step(stack.back(), sizes.back(), mu[t], next);
            if (size < 0) return false;
            stack.push_back(std::move(next));
            sizes.push_back(size);
        }
        leaf(b, stack.back());
        previous = &mu;
    }
    return true;
}

void check_character_size(int n) {
    if (n < 0 || n > kMaxCharacterN) {
        throw std::invalid_argument("characters are computed in int64 for 0 <= n <= 35 only");
    }
}

}  // namespace

SquareMatrix character_table(int n) {
    check_character_size(n);
    PartitionIndex index(n);
    StripCache strips(index);
    const auto& mus = index.of(n);
    SquareMatrix table{mus.size(), std::vector<int64_t>(mus.size() * mus.size())};

    // The vector of a prefix holds chi^nu(prefix) for every partition nu of its size. Adding a
    // part k: chi^lam(prefix + k) = sum over border strips of size k of (-1)^height chi^nu(prefix),
    // nu = lam minus the strip.
    auto step = [&](const std::vector<int64_t>& old, int size, int k, std::vector<int64_t>& out) {
        const int m = size + k;
        const StripMoves& moves = strips.border_strips(m, k);
        out.assign(index.of(m).size(), 0);
        for (size_t a = 0; a < out.size(); ++a) {
            int64_t sum = 0;
            for (int64_t e = moves.start[a]; e < moves.start[a + 1]; ++e) {
                sum += moves.sign[e] * old[moves.target[e]];
            }
            out[a] = sum;
        }
        return m;
    };
    auto leaf = [&](size_t b, const std::vector<int64_t>& column) {
        for (size_t a = 0; a < column.size(); ++a) table.data[a * table.size + b] = column[a];
    };
    walk_prefixes(mus, {1}, 0, step, leaf);
    return table;
}

std::vector<int64_t> character_row(const Partition& lam) {
    check_partition(lam);
    int n = 0;
    for (int part : lam) n += part;
    check_character_size(n);
    PartitionIndex index(n);
    StripCache strips(index);
    const auto& mus = index.of(n);
    std::vector<int64_t> row(mus.size());

    // The vector of a prefix holds, for each partition nu of n - |prefix|, the signed number of
    // ways to peel border strips of the prefix's sizes off lam and be left with nu. Peeling the
    // whole of mu leaves the empty partition, with chi^lam(mu) ways.
    std::vector<int64_t> root(mus.size(), 0);
    root[index.rank(lam)] = 1;
    auto step = [&](const std::vector<int64_t>& old, int size, int k, std::vector<int64_t>& out) {
        const StripMoves& moves = strips.border_strips(size, k);
        out.assign(index.of(size - k).size(), 0);
        for (size_t a = 0; a < old.size(); ++a) {
            if (old[a] == 0) continue;
            for (int64_t e = moves.start[a]; e < moves.start[a + 1]; ++e) {
                out[moves.target[e]] += moves.sign[e] * old[a];
            }
        }
        return size - k;
    };
    auto leaf = [&](size_t b, const std::vector<int64_t>& rest) { row[b] = rest[0]; };
    walk_prefixes(mus, std::move(root), n, step, leaf);
    return row;
}

std::optional<SquareMatrix> kostka_matrix(int n) {
    PartitionIndex index(n);
    StripCache strips(index);
    const auto& mus = index.of(n);
    SquareMatrix table{mus.size(), std::vector<int64_t>(mus.size() * mus.size(), 0)};

    // Pieri: h_mu = sum_lam K_{lam, mu} s_lam. The vector of a prefix counts, for each partition
    // of its size, the ways to build it from horizontal strips of the prefix's part sizes.
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    auto step = [&](const std::vector<int64_t>& old, int size, int k, std::vector<int64_t>& out) {
        const StripMoves& moves = strips.horizontal_strips(size, k);
        out.assign(index.of(size + k).size(), 0);
        for (size_t a = 0; a < old.size(); ++a) {
            const int64_t count = old[a];
            if (count == 0) continue;
            for (int64_t e = moves.start[a]; e < moves.start[a + 1]; ++e) {
                int64_t& entry = out[moves.target[e]];
                if (entry > kMax - count) return -1;
                entry += count;
            }
        }
        return size + k;
    };
    auto leaf = [&](size_t b, const std::vector<int64_t>& column) {
        for (size_t a = 0; a < column.size(); ++a) table.data[a * table.size + b] = column[a];
    };
    if (!walk_prefixes(mus, {1}, 0, step, leaf)) return std::nullopt;
    return table;
}

std::optional<SquareMatrix> unitriangular_inverse(const int64_t* a, size_t p) {
    for (size_t r = 0; r < p; ++r) {
        for (size_t c = 0; c <= r; ++c) {
            if (a[r * p + c] != (r == c ? 1 : 0)) {
                throw std::invalid_argument("the matrix is not upper unitriangular");
            }
        }
    }
    // Column c of X = A^-1 solves X A = I: X[:, c] = e_c - sum_{b < c} A[b, c] X[:, b], and
    // X[:, b] is zero below row b. Columns are stored contiguously.
    const double limit = 4611686018427387904.0;  // 2^62: leaves room for the last addition
    std::vector<int64_t> columns(p * p, 0);
    std::vector<double> max_abs(p, 0.0);
    std::vector<double> bound_rows;
    for (size_t c = 0; c < p; ++c) {
        int64_t* column = &columns[c * p];
        column[c] = 1;

        // Every partial sum of row r is at most 1 + sum_b |A[b, c]| |X[r, b]|. Check a cheap
        // bound first and the row-by-row one only if that fails.
        double bound = 1.0;
        for (size_t b = 0; b < c; ++b) bound += std::fabs(static_cast<double>(a[b * p + c])) * max_abs[b];
        if (bound >= limit) {
            bound_rows.assign(c, 1.0);
            for (size_t b = 0; b < c; ++b) {
                const double coefficient = std::fabs(static_cast<double>(a[b * p + c]));
                if (coefficient == 0.0) continue;
                const int64_t* source = &columns[b * p];
                for (size_t r = 0; r <= b; ++r) {
                    bound_rows[r] += coefficient * std::fabs(static_cast<double>(source[r]));
                }
            }
            if (*std::max_element(bound_rows.begin(), bound_rows.end()) >= limit) return std::nullopt;
        }

        for (size_t b = 0; b < c; ++b) {
            const int64_t coefficient = a[b * p + c];
            if (coefficient == 0) continue;
            const int64_t* source = &columns[b * p];
            for (size_t r = 0; r <= b; ++r) column[r] -= coefficient * source[r];
        }
        double largest = 0.0;
        for (size_t r = 0; r <= c; ++r) largest = std::max(largest, std::fabs(static_cast<double>(column[r])));
        max_abs[c] = largest;
    }

    SquareMatrix inverse{p, std::vector<int64_t>(p * p)};
    for (size_t c = 0; c < p; ++c) {
        for (size_t r = 0; r < p; ++r) inverse.data[r * p + c] = columns[c * p + r];
    }
    return inverse;
}

}  // namespace sw
