// Standard and semistandard Young tableaux, one at a time, in the order of the Python
// generators in schur_weyl.tableaux.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "partitions.hpp"

namespace sw {

// The standard Young tableaux of shape lam. Each one is built by placing n, n-1, ..., 2 into a
// removable corner of what is left (the corners taken bottom row first), and 1 at (0, 0).
class SytEnumerator {
public:
    explicit SytEnumerator(const Partition& lam);

    bool next();
    // Row i of the current tableau.
    const std::vector<std::vector<int>>& rows() const { return rows_; }

private:
    void apply(int row);  // put the next entry in the corner ending `row`
    void undo(int row);
    void descend();       // take the first corner at every remaining level

    struct Level {
        std::vector<int> corners;  // rows of the removable corners
        size_t choice = 0;
    };

    std::vector<std::vector<int>> rows_;
    Partition shape_;  // the cells still to fill
    int left_ = 0;     // their number
    std::vector<Level> levels_;
    bool started_ = false;
    bool done_ = false;
};

// The semistandard Young tableaux of shape lam with entries in 1..d, or, given a content, those
// with content[v - 1] entries equal to v (and d = content.size()). Cells are filled bottom row
// first, left to right, each trying its values in increasing order.
class SsytEnumerator {
public:
    SsytEnumerator(const Partition& lam, int64_t d, std::optional<std::vector<int64_t>> content);

    bool next();
    const Partition& shape() const { return lam_; }
    // The entry of cell (i, j) is values()[row_offset(i) + j].
    const std::vector<int>& values() const { return values_; }
    size_t row_offset(size_t i) const { return offsets_[i]; }

private:
    struct Cell {
        int lowest;  // smallest entry the row alone allows: i + 1 for row i
        int left;    // flat index of the cell to the left, or -1
        int below;   // flat index of the cell below, or -1
    };

    bool available(int64_t value) const;

    Partition lam_;
    int64_t d_;
    std::optional<std::vector<int64_t>> remaining_;
    std::vector<size_t> offsets_;
    std::vector<Cell> cells_;
    std::vector<int> values_;
    bool started_ = false;
    bool done_ = false;
};

}  // namespace sw
