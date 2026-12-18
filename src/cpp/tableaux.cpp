#include "tableaux.hpp"

#include <limits>
#include <stdexcept>

namespace sw {

// ------------------------------------------------------------------ standard

SytEnumerator::SytEnumerator(const Partition& lam) : shape_(lam) {
    check_partition(lam);
    for (int part : lam) {
        rows_.emplace_back(part, 0);
        left_ += part;
    }
    if (!rows_.empty()) rows_[0][0] = 1;
}

void SytEnumerator::apply(int row) {
    rows_[row][shape_[row] - 1] = left_;
    --left_;
    if (--shape_[row] == 0) shape_.pop_back();  // only the last row can empty
}

void SytEnumerator::undo(int row) {
    ++left_;
    if (row == static_cast<int>(shape_.size())) {
        shape_.push_back(1);
    } else {
        ++shape_[row];
    }
}

void SytEnumerator::descend() {
    while (left_ > 1) {
        Level level;
        const int length = static_cast<int>(shape_.size());
        level.corners.push_back(length - 1);
        for (int i = length - 2; i >= 0; --i) {
            if (shape_[i] != shape_[i + 1]) level.corners.push_back(i);
        }
        apply(level.corners[0]);
        levels_.push_back(std::move(level));
    }
}

bool SytEnumerator::next() {
    if (done_) return false;
    if (!started_) {
        started_ = true;
        descend();
        return true;
    }
    while (!levels_.empty()) {
        Level& level = levels_.back();
        undo(level.corners[level.choice]);
        if (++level.choice < level.corners.size()) {
            apply(level.corners[level.choice]);
            descend();
            return true;
        }
        levels_.pop_back();
    }
    done_ = true;
    return false;
}

// ------------------------------------------------------------------ semistandard

SsytEnumerator::SsytEnumerator(const Partition& lam, int64_t d,
                               std::optional<std::vector<int64_t>> content)
    : lam_(lam), d_(d), remaining_(std::move(content)) {
    check_partition(lam);
    const size_t length = lam.size();
    offsets_.assign(length, 0);
    size_t total = 0;
    for (size_t i = length; i-- > 0;) {
        offsets_[i] = total;
        total += lam[i];
    }
    for (size_t i = length; i-- > 0;) {
        for (int j = 0; j < lam[i]; ++j) {
            Cell cell;
            cell.lowest = static_cast<int>(i) + 1;
            cell.left = j > 0 ? static_cast<int>(offsets_[i]) + j - 1 : -1;
            cell.below = (i + 1 < length && j < lam[i + 1]) ? static_cast<int>(offsets_[i + 1]) + j : -1;
            cells_.push_back(cell);
        }
    }
    values_.assign(total, 0);
    if (remaining_) {
        d_ = static_cast<int64_t>(remaining_->size());
        int64_t size = 0;
        for (int64_t count : *remaining_) size += count;
        done_ = size != static_cast<int64_t>(total);  // the content must fill the shape exactly
    }
    if (d_ > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("the alphabet size must fit in a C int");
    }
}

bool SsytEnumerator::available(int64_t value) const {
    return !remaining_ || (*remaining_)[value - 1] > 0;
}

bool SsytEnumerator::next() {
    if (done_) return false;
    const size_t total = cells_.size();
    size_t position = 0;
    bool fresh = true;
    if (!started_) {
        started_ = true;
        if (total == 0) return true;  // the empty tableau
    } else {
        if (total == 0) {
            done_ = true;
            return false;
        }
        position = total - 1;
        fresh = false;
    }
    while (true) {
        const Cell& cell = cells_[position];
        const int lowest = cell.left >= 0 ? values_[cell.left] : cell.lowest;
        const int64_t highest = cell.below >= 0 ? values_[cell.below] - 1 : d_;
        int64_t value = lowest;
        if (!fresh) {
            value = values_[position];
            if (remaining_) ++(*remaining_)[value - 1];
            ++value;
        }
        while (value <= highest && !available(value)) ++value;
        if (value <= highest) {
            values_[position] = static_cast<int>(value);
            if (remaining_) --(*remaining_)[value - 1];
            if (position + 1 == total) return true;
            ++position;
            fresh = true;
        } else {
            if (position == 0) {
                done_ = true;
                return false;
            }
            --position;
            fresh = false;
        }
    }
}

}  // namespace sw
