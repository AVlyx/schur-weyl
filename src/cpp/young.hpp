// Young's orthogonal form: the generators rho^lam(s_k) and products of them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "partitions.hpp"

namespace sw {

// For the adjacent transposition s_k (k = 1..n-1) and the standard tableau T_a (in the order of
// SytEnumerator): axial[(k - 1) * f + a] is cont(k + 1) - cont(k) in T_a, and partner[...] is the
// index of s_k T_a, or a itself when s_k T_a is not standard (axial distance +-1).
struct YoungGenerators {
    size_t f = 0;
    std::vector<int64_t> axial;
    std::vector<int64_t> partner;
};

YoungGenerators young_generators(const Partition& lam);

// rho(s_{steps[0] + 1}) rho(s_{steps[1] + 1}) ..., an f x f row-major matrix. Generator i is given
// by row i of the (num_generators x f) arrays: column b of rho(s_{i + 1}) is
// diag[b] e_b + off[b] e_partner[b].
std::vector<double> orthogonal_product(size_t f, size_t num_generators, const double* diag,
                                       const double* off, const int64_t* partner,
                                       const std::vector<int64_t>& steps);

}  // namespace sw
