#include "young.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "parallel.hpp"
#include "tableaux.hpp"

namespace sw {

YoungGenerators young_generators(const Partition& lam) {
    check_partition(lam);
    int n = 0;
    for (int part : lam) n += part;
    if (lam.size() > 255) throw std::invalid_argument("young_generators supports at most 255 rows");

    // A standard tableau is determined by the row of each entry: its row word.
    std::vector<std::string> words;
    std::unordered_map<std::string, int64_t> index;
    SytEnumerator tableaux(lam);
    std::string word(n, '\0');
    while (tableaux.next()) {
        const auto& rows = tableaux.rows();
        for (size_t i = 0; i < rows.size(); ++i) {
            for (int entry : rows[i]) word[entry - 1] = static_cast<char>(i);
        }
        index.emplace(word, static_cast<int64_t>(words.size()));
        words.push_back(word);
    }

    YoungGenerators out;
    out.f = words.size();
    const size_t num_generators = n > 0 ? static_cast<size_t>(n - 1) : 0;
    out.axial.resize(num_generators * out.f);
    out.partner.resize(num_generators * out.f);
    std::vector<int> content(n), row_length(lam.size());
    for (size_t a = 0; a < out.f; ++a) {
        std::string& w = words[a];
        // Rows increase left to right, so an entry's column is the number of smaller entries in
        // its row.
        std::fill(row_length.begin(), row_length.end(), 0);
        for (int v = 0; v < n; ++v) {
            const int row = static_cast<unsigned char>(w[v]);
            content[v] = row_length[row]++ - row;
        }
        for (size_t g = 0; g < num_generators; ++g) {
            const int64_t axial = content[g + 1] - content[g];
            out.axial[g * out.f + a] = axial;
            if (axial == 1 || axial == -1) {
                out.partner[g * out.f + a] = static_cast<int64_t>(a);
            } else {
                std::swap(w[g], w[g + 1]);
                out.partner[g * out.f + a] = index.at(w);
                std::swap(w[g], w[g + 1]);
            }
        }
    }
    return out;
}

namespace {

constexpr size_t kProductBlock = 32;

// Rows [first_block * kProductBlock, last_block * kProductBlock) of orthogonal_product. A plain
// function with value parameters: inside a lambda MSVC compiles these loops three times slower.
void product_rows(size_t f, const double* diag, const double* off, const int64_t* partner,
                  const std::vector<int64_t>& steps, size_t first_block, size_t last_block, double* out) {
    constexpr size_t kBlock = kProductBlock;
    std::vector<double> current(f * kBlock), next(f * kBlock);
    for (size_t block = first_block; block < last_block; ++block) {
        const size_t first = block * kBlock;
        const size_t width = std::min(kBlock, f - first);
        std::fill(current.begin(), current.end(), 0.0);
        for (size_t j = 0; j < width; ++j) current[(first + j) * kBlock + j] = 1.0;
        for (int64_t step : steps) {
            const double* d = diag + static_cast<size_t>(step) * f;
            const double* o = off + static_cast<size_t>(step) * f;
            const int64_t* p = partner + static_cast<size_t>(step) * f;
            for (size_t b = 0; b < f; ++b) {
                double* target = &next[b * kBlock];
                const double* own = &current[b * kBlock];
                const double scale = d[b];
                if (o[b] == 0.0) {
                    for (size_t j = 0; j < kBlock; ++j) target[j] = scale * own[j];
                } else {
                    const double* other = &current[static_cast<size_t>(p[b]) * kBlock];
                    const double mix = o[b];
                    for (size_t j = 0; j < kBlock; ++j) target[j] = scale * own[j] + mix * other[j];
                }
            }
            std::swap(current, next);
        }
        for (size_t j = 0; j < width; ++j) {
            double* row = out + (first + j) * f;
            for (size_t b = 0; b < f; ++b) row[b] = current[b * kBlock + j];
        }
    }
}

}  // namespace

std::vector<double> orthogonal_product(size_t f, size_t num_generators, const double* diag,
                                       const double* off, const int64_t* partner,
                                       const std::vector<int64_t>& steps) {
    for (int64_t step : steps) {
        if (step < 0 || static_cast<size_t>(step) >= num_generators) {
            throw std::invalid_argument("the permutation moves more points than the partition has cells");
        }
    }
    for (size_t i = 0; i < num_generators * f; ++i) {
        if (partner[i] < 0 || static_cast<size_t>(partner[i]) >= f) {
            throw std::invalid_argument("partner index out of range");
        }
    }

    // Row j of the product is e_j^T rho(s_{i_1}) ... rho(s_{i_m}); as the generators are
    // symmetric it is rho(s_{i_m}) ... rho(s_{i_1}) e_j, a column pushed through the steps in
    // order. Rows are independent, so they go through all the steps in blocks that stay in cache.
    std::vector<double> product(f * f, 0.0);
    const size_t blocks = (f + kProductBlock - 1) / kProductBlock;
    const size_t work = std::max<size_t>(1, steps.size() * f * kProductBlock);
    double* const out = product.data();
    parallel_for(blocks, std::max<size_t>(1, 262144 / work), [=, &steps](size_t first, size_t last) {
        product_rows(f, diag, off, partner, steps, first, last, out);
    });
    return product;
}

}  // namespace sw
