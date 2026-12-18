#include "partitions.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace sw {

// ------------------------------------------------------------------ enumeration

PartitionEnumerator::PartitionEnumerator(int64_t k, int64_t max_part, int64_t min_height,
                                         int64_t max_height)
    : k_(k),
      max_part_(std::min(max_part, k)),
      min_height_(std::max<int64_t>(min_height, 0)),
      max_height_(std::min(max_height, k)) {}

bool PartitionEnumerator::feasible(int64_t length, int64_t cap, int64_t remaining) const {
    if (remaining == 0) return length >= min_height_ && length <= max_height_;
    if (cap < 1) return false;
    const int64_t lo = std::max<int64_t>(min_height_ - length, 1);  // parts still needed
    const int64_t hi = max_height_ - length;                        // parts still allowed
    return lo <= hi && remaining >= lo && (remaining + cap - 1) / cap <= hi;
}

void PartitionEnumerator::fill(int64_t cap, int64_t remaining) {
    // Take each part as large as possible while the rest can still meet min_height; feasible()
    // already checked that max_height can be met.
    while (remaining > 0) {
        const int64_t lo = std::max<int64_t>(min_height_ - static_cast<int64_t>(parts_.size()), 1);
        const int64_t part = std::min(cap, remaining - lo + 1);
        parts_.push_back(part);
        remaining -= part;
        cap = part;
    }
}

bool PartitionEnumerator::next() {
    if (done_) return false;
    if (!started_) {
        started_ = true;
        if (k_ == 0) {  // the empty partition, as long as no parts are required
            done_ = min_height_ > 0;
            return !done_;
        }
        if (k_ < 0 || !feasible(0, max_part_, k_)) {
            done_ = true;
            return false;
        }
        fill(max_part_, k_);
        return true;
    }
    // The next partition keeps the longest possible prefix: lower the rightmost part that can
    // be lowered by one, then complete it as largely as possible.
    int64_t suffix = 0;
    for (size_t i = parts_.size(); i-- > 0;) {
        suffix += parts_[i];
        const int64_t part = parts_[i] - 1;
        const int64_t remaining = suffix - part;
        if (feasible(static_cast<int64_t>(i) + 1, part, remaining) && part >= 1) {
            parts_.resize(i + 1);
            parts_[i] = part;
            fill(part, remaining);
            return true;
        }
    }
    done_ = true;
    return false;
}

void check_partition(const Partition& lam) {
    for (size_t i = 0; i < lam.size(); ++i) {
        if (lam[i] <= 0 || (i > 0 && lam[i] > lam[i - 1])) {
            throw std::invalid_argument("not a partition: parts must be positive and weakly decreasing");
        }
    }
}

// ------------------------------------------------------------------ index

PartitionIndex::PartitionIndex(int n) {
    if (n < 0) throw std::invalid_argument("partition size must be non-negative");
    counts_.resize(n + 1);
    lists_.resize(n + 1);
    counts_[0] = {1};
    for (int m = 1; m <= n; ++m) {
        counts_[m].assign(m + 1, 0);
        for (int j = 1; j <= m; ++j) {
            counts_[m][j] = counts_[m][j - 1] + counts_[m - j][std::min(j, m - j)];
        }
    }
    for (int m = 0; m <= n; ++m) {
        PartitionEnumerator partitions(m, m, 0, m);
        lists_[m].reserve(static_cast<size_t>(counts_[m][m]));
        while (partitions.next()) {
            const auto& parts = partitions.current();
            lists_[m].emplace_back(parts.begin(), parts.end());
        }
    }
}

int64_t PartitionIndex::bounded_count(int m, int max_part) const {
    return counts_[m][std::min(max_part, m)];
}

int32_t PartitionIndex::rank(const Partition& lam) const {
    // Count the partitions before lam: at each part, those that agree so far and are larger here.
    int remaining = 0;
    for (int part : lam) remaining += part;
    int cap = remaining;
    int64_t position = 0;
    for (int part : lam) {
        position += bounded_count(remaining, cap) - bounded_count(remaining, part);
        remaining -= part;
        cap = part;
    }
    return static_cast<int32_t>(position);
}

// ------------------------------------------------------------------ strips

const StripMoves& StripCache::border_strips(int m, int k) {
    auto found = border_.find({m, k});
    if (found != border_.end()) return found->second;

    // With beta numbers beta_i = lam_i + (L - 1 - i), removing a border strip of size k moves one
    // beta_i to the free value beta_i - k; its height is the number of beta values jumped over.
    StripMoves moves;
    const auto& lams = index_.of(m);
    moves.start.reserve(lams.size() + 1);
    moves.start.push_back(0);
    std::vector<int> beta, moved;
    Partition nu;
    for (const Partition& lam : lams) {
        const int length = static_cast<int>(lam.size());
        beta.resize(length);
        for (int i = 0; i < length; ++i) beta[i] = lam[i] + (length - 1 - i);
        for (int i = 0; i < length; ++i) {
            const int target = beta[i] - k;
            if (target < 0 || std::find(beta.begin(), beta.end(), target) != beta.end()) continue;
            int height = 0;
            for (int b : beta) height += (target < b && b < beta[i]);
            moved = beta;
            moved[i] = target;
            std::sort(moved.begin(), moved.end(), std::greater<int>());
            nu.resize(length);
            for (int j = 0; j < length; ++j) nu[j] = moved[j] - (length - 1 - j);
            while (!nu.empty() && nu.back() == 0) nu.pop_back();
            moves.target.push_back(index_.rank(nu));
            moves.sign.push_back(height % 2 ? -1 : 1);
        }
        moves.start.push_back(static_cast<int64_t>(moves.target.size()));
    }
    return border_.emplace(std::make_pair(m, k), std::move(moves)).first->second;
}

namespace {

// Every lam with nu[i] <= lam[i] <= nu[i - 1] and |lam| = |nu| + remaining, from row i on.
void add_horizontal_strips(const Partition& padded, size_t i, int remaining, Partition& lam,
                           Partition& scratch, const PartitionIndex& index,
                           std::vector<int32_t>& out) {
    if (i == padded.size()) {
        if (remaining != 0) return;
        scratch = lam;
        while (!scratch.empty() && scratch.back() == 0) scratch.pop_back();
        out.push_back(index.rank(scratch));
        return;
    }
    const int ceiling = i > 0 ? padded[i - 1] - padded[i] : remaining;
    for (int added = 0; added <= std::min(remaining, ceiling); ++added) {
        lam[i] = padded[i] + added;
        add_horizontal_strips(padded, i + 1, remaining - added, lam, scratch, index, out);
    }
}

}  // namespace

const StripMoves& StripCache::horizontal_strips(int m, int k) {
    auto found = horizontal_.find({m, k});
    if (found != horizontal_.end()) return found->second;

    StripMoves moves;
    const auto& nus = index_.of(m);
    moves.start.reserve(nus.size() + 1);
    moves.start.push_back(0);
    Partition padded, lam, scratch;
    for (const Partition& nu : nus) {
        padded = nu;
        padded.push_back(0);
        lam.assign(padded.size(), 0);
        add_horizontal_strips(padded, 0, k, lam, scratch, index_, moves.target);
        moves.start.push_back(static_cast<int64_t>(moves.target.size()));
    }
    moves.sign.assign(moves.target.size(), 1);
    return horizontal_.emplace(std::make_pair(m, k), std::move(moves)).first->second;
}

}  // namespace sw
