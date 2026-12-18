// Whole tables of symmetric-group combinatorics: characters and Kostka numbers.
//
// Rows and columns are indexed by the partitions of n in reverse lexicographic order, the
// order of schur_weyl.partitions(n). Matrices are row-major.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "partitions.hpp"

namespace sw {

// Every partial sum in the character kernels counts rim hook tableaux of some shape lam, so it
// is at most f^lam; the largest f^lam fits in int64 up to n = 35 (7.8e18 < 2^63).
constexpr int kMaxCharacterN = 35;

struct SquareMatrix {
    size_t size = 0;
    std::vector<int64_t> data;
};

// chi^lam(mu) for all partitions lam (rows) and cycle types mu (columns) of n <= kMaxCharacterN.
SquareMatrix character_table(int n);

// chi^lam(mu) for every cycle type mu of |lam| <= kMaxCharacterN.
std::vector<int64_t> character_row(const Partition& lam);

// K_{lam, mu} for all partitions lam (rows) and mu (columns) of n, or nullopt if one overflows.
std::optional<SquareMatrix> kostka_matrix(int n);

// The inverse of an upper unitriangular p x p matrix, or nullopt if int64 might overflow.
std::optional<SquareMatrix> unitriangular_inverse(const int64_t* a, size_t p);

}  // namespace sw
