// Partitions: lazy enumeration, ranking, and the strip moves between partitions of different
// sizes that the character and Kostka kernels are built from.
//
// Partitions are listed in reverse lexicographic order, the order of the Python generator
// schur_weyl.partitions, so an index into one of these lists is an index into its output.
#pragma once

#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace sw {

using Partition = std::vector<int>;

// The partitions of k with parts <= max_part and between min_height and max_height parts, one
// at a time, in reverse lexicographic order.
class PartitionEnumerator {
public:
    PartitionEnumerator(int64_t k, int64_t max_part, int64_t min_height, int64_t max_height);

    // Moves to the next partition; false once they are exhausted.
    bool next();
    const std::vector<int64_t>& current() const { return parts_; }

private:
    // Whether `remaining` splits into parts <= cap that bring the length from `length` into
    // [min_height, max_height].
    bool feasible(int64_t length, int64_t cap, int64_t remaining) const;
    // Appends the lexicographically largest such split.
    void fill(int64_t cap, int64_t remaining);

    int64_t k_, max_part_, min_height_, max_height_;
    std::vector<int64_t> parts_;
    bool started_ = false;
    bool done_ = false;
};

// Throws std::invalid_argument unless lam has positive, weakly decreasing parts.
void check_partition(const Partition& lam);

// The partitions of every size 0..n, each list in reverse lexicographic order, with ranks.
class PartitionIndex {
public:
    explicit PartitionIndex(int n);

    const std::vector<Partition>& of(int m) const { return lists_[m]; }
    // The position of lam in of(|lam|).
    int32_t rank(const Partition& lam) const;

private:
    // The number of partitions of m with parts <= max_part.
    int64_t bounded_count(int m, int max_part) const;

    std::vector<std::vector<int64_t>> counts_;
    std::vector<std::vector<Partition>> lists_;
};

// A sparse map from the partitions of one size to those of another: partition a goes to
// target[e], with sign[e], for e in [start[a], start[a + 1]).
struct StripMoves {
    std::vector<int64_t> start;
    std::vector<int32_t> target;
    std::vector<int8_t> sign;
};

// The strip moves between the partitions of a PartitionIndex, computed once per (size, length).
class StripCache {
public:
    explicit StripCache(const PartitionIndex& index) : index_(index) {}

    // Border strips of size k removed from each partition of m, to partitions of m - k, with
    // sign (-1)^height: one step of the Murnaghan-Nakayama rule.
    const StripMoves& border_strips(int m, int k);
    // Horizontal strips of size k added to each partition of m, to partitions of m + k, all with
    // sign +1: one step of the Pieri rule.
    const StripMoves& horizontal_strips(int m, int k);

private:
    const PartitionIndex& index_;
    std::map<std::pair<int, int>, StripMoves> border_;
    std::map<std::pair<int, int>, StripMoves> horizontal_;
};

}  // namespace sw
