// schur_weyl._core: compiled kernels behind the pure-Python reference implementation.
//
// Internal module. The public API stays in Python: `schur_weyl._backend` loads this module, and
// each Python routine checks its arguments and dispatches here when the module is available.
// Every kernel gives the same results, in the same order, as the Python code it replaces.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <complex>
#include <optional>
#include <tuple>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "combinatorics.hpp"
#include "parallel.hpp"
#include "partitions.hpp"
#include "tableaux.hpp"
#include "tensor.hpp"
#include "young.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

std::string compiler() {
#if defined(__clang__)
    return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
    return "gcc " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
    return "msvc " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

// ------------------------------------------------------------------ conversions

nb::object new_tuple(size_t size) {
    PyObject* tuple = PyTuple_New(static_cast<Py_ssize_t>(size));
    if (!tuple) throw nb::python_error();
    return nb::steal(tuple);
}

void set_item(const nb::object& tuple, size_t i, PyObject* item) {
    if (!item) throw nb::python_error();
    PyTuple_SetItem(tuple.ptr(), static_cast<Py_ssize_t>(i), item);  // steals item
}

template <class T>
nb::object int_tuple(const T* values, size_t size) {
    nb::object tuple = new_tuple(size);
    for (size_t i = 0; i < size; ++i) set_item(tuple, i, PyLong_FromLongLong(values[i]));
    return tuple;
}

template <class T>
nb::ndarray<nb::numpy, T> to_array(std::vector<T> data, const std::vector<size_t>& shape) {
    auto* owned = new std::vector<T>(std::move(data));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape.size(), shape.data(), owner);
}

// A read-only C-contiguous array on the CPU, as the kernels take their inputs.
template <class T>
using In = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

template <class A>
std::vector<size_t> shape_of(const A& a) {
    std::vector<size_t> shape(a.ndim());
    for (size_t i = 0; i < a.ndim(); ++i) shape[i] = a.shape(i);
    return shape;
}

template <class A>
void require(const A& a, size_t ndim, const char* name) {
    if (a.ndim() != ndim) {
        throw std::invalid_argument(std::string(name) + " must have " + std::to_string(ndim) + " dimensions");
    }
}

template <class A>
size_t size_of(const A& a) {
    size_t size = 1;
    for (size_t i = 0; i < a.ndim(); ++i) size *= a.shape(i);
    return size;
}

sw::TableauWalk tableau_walk(const In<int64_t>& index, const In<int64_t>& depth, const In<int64_t>& k,
                             const In<double>& r) {
    require(index, 1, "index");
    const size_t nodes = index.shape(0);
    if (size_of(depth) != nodes || size_of(k) != nodes || size_of(r) != nodes || nodes == 0) {
        throw std::invalid_argument("the walk arrays must share one non-zero length");
    }
    return sw::TableauWalk{nodes, index.data(), depth.data(), k.data(), r.data()};
}

sw::PackedIsometries packed_isometries(const In<double>& v0, const In<int64_t>& moves) {
    require(v0, 1, "v0");
    require(moves, 2, "moves");
    if (moves.shape(1) != v0.shape(0)) throw std::invalid_argument("moves and v0 differ in length");
    return sw::PackedIsometries{v0.shape(0), v0.data(), moves.data(), moves.shape(0)};
}

template <class T>
void bind_tensor_kernels(nb::module_& m) {
    m.def(
        "jucys_murphy_apply",
        [](In<T> w, int k) {
            if (k < 1 || w.ndim() < static_cast<size_t>(k) + 1) {
                throw std::invalid_argument("w needs k + 1 leading tensor-factor axes, k >= 1");
            }
            const int64_t d = static_cast<int64_t>(w.shape(0));
            size_t inner = 1;
            for (size_t i = 0; i < w.ndim(); ++i) {
                if (i <= static_cast<size_t>(k) && static_cast<int64_t>(w.shape(i)) != d) {
                    throw std::invalid_argument("the tensor-factor axes must have equal length");
                }
                if (i > static_cast<size_t>(k)) inner *= w.shape(i);
            }
            std::vector<T> out(size_of(w));
            {
                nb::gil_scoped_release release;
                if (!out.empty()) sw::jucys_murphy_apply<T>(w.data(), out.data(), d, k, inner);
            }
            return to_array(std::move(out), shape_of(w));
        },
        "w"_a, "k"_a, "X_{k+1} w = sum_{a<k} (a k) w on the leading tensor-factor axes of w.");

    m.def(
        "linear_combination",
        [](const std::vector<double>& coefficients, const std::vector<In<T>>& arrays,
           std::optional<nb::ndarray<T, nb::c_contig, nb::device::cpu>> out) -> nb::object {
            if (arrays.empty() || coefficients.size() != arrays.size()) {
                throw std::invalid_argument("give one coefficient per array, and at least one array");
            }
            const size_t size = size_of(arrays[0]);
            std::vector<const T*> pointers;
            for (const auto& a : arrays) {
                if (size_of(a) != size) throw std::invalid_argument("the arrays differ in size");
                pointers.push_back(a.data());
            }
            if (out) {
                if (size_of(*out) != size) throw std::invalid_argument("out differs in size");
                T* target = out->data();
                nb::gil_scoped_release release;
                sw::linear_combination<T>(coefficients, pointers, target, size);
                return nb::none();
            }
            std::vector<T> result(size, T(0));
            {
                nb::gil_scoped_release release;
                sw::linear_combination<T>(coefficients, pointers, result.data(), size);
            }
            return nb::cast(to_array(std::move(result), shape_of(arrays[0])));
        },
        "coefficients"_a, "arrays"_a, "out"_a = nb::none(),
        "sum_i coefficients[i] * arrays[i]: a new array, or added into `out` in place (returning None).");

    m.def(
        "schur_apply",
        [](In<double> v0, In<int64_t> moves, In<int64_t> index, In<int64_t> depth, In<int64_t> k,
           In<double> r, In<int64_t> starts, size_t f, In<T> psi) {
            const sw::PackedIsometries isometries = packed_isometries(v0, moves);
            const sw::TableauWalk walk = tableau_walk(index, depth, k, r);
            require(starts, 1, "starts");
            require(psi, 2, "psi");
            if (psi.shape(0) != isometries.entries) throw std::invalid_argument("psi needs one row per entry");
            const size_t columns = starts.shape(0), batch = psi.shape(1);
            std::vector<T> out(columns * f * batch);
            {
                nb::gil_scoped_release release;
                sw::schur_apply<T>(isometries, walk, starts.data(), columns, f, psi.data(), batch, out.data());
            }
            return to_array(std::move(out), {columns, f, batch});
        },
        "v0"_a, "moves"_a, "index"_a, "depth"_a, "k"_a, "r"_a, "starts"_a, "f"_a, "psi"_a,
        "The Schur transform blocks [s, a, b] of the packed psi, for one lam.");

    m.def(
        "schur_apply_inverse",
        [](In<double> v0, In<int64_t> moves, In<int64_t> index, In<int64_t> depth, In<int64_t> k,
           In<double> r, In<int64_t> starts, In<T> blocks) {
            const sw::PackedIsometries isometries = packed_isometries(v0, moves);
            const sw::TableauWalk walk = tableau_walk(index, depth, k, r);
            require(starts, 1, "starts");
            require(blocks, 3, "blocks");
            const size_t columns = starts.shape(0), f = blocks.shape(1), batch = blocks.shape(2);
            if (blocks.shape(0) != columns) throw std::invalid_argument("blocks needs one row per column");
            std::vector<T> out(isometries.entries * batch);
            {
                nb::gil_scoped_release release;
                sw::schur_apply_inverse<T>(isometries, walk, starts.data(), columns, f, blocks.data(), batch,
                                           out.data());
            }
            return to_array(std::move(out), {isometries.entries, batch});
        },
        "v0"_a, "moves"_a, "index"_a, "depth"_a, "k"_a, "r"_a, "starts"_a, "blocks"_a,
        "The packed tensor [e, b] of the Schur transform blocks [s, a, b], for one lam.");
}

nb::object square_array(std::optional<sw::SquareMatrix> matrix) {
    if (!matrix) return nb::none();
    const size_t size = matrix->size;
    return nb::cast(to_array(std::move(matrix->data), {size, size}));
}

// ------------------------------------------------------------------ iterators

struct PartitionIterator {
    sw::PartitionEnumerator partitions;
};

struct SytIterator {
    sw::SytEnumerator tableaux;
};

struct SsytIterator {
    sw::SsytEnumerator tableaux;
};

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Compiled kernels of schur_weyl (internal: use the public Python API).";
    m.attr("compiler") = compiler();
    m.attr("MAX_CHARACTER_N") = sw::kMaxCharacterN;

    m.def("get_num_threads", &sw::num_threads, "The number of threads the tensor kernels may use.");
    m.def("set_num_threads", &sw::set_num_threads, "threads"_a,
          "Set the number of threads the tensor kernels may use (at least 1).");

    nb::class_<PartitionIterator>(m, "PartitionIterator")
        .def("__iter__", [](nb::object self) { return self; })
        .def("__next__", [](PartitionIterator& self) {
            if (!self.partitions.next()) throw nb::stop_iteration();
            const auto& parts = self.partitions.current();
            return int_tuple(parts.data(), parts.size());
        });

    m.def(
        "partitions",
        [](int64_t k, int64_t max_part, int64_t min_height, int64_t max_height) {
            return PartitionIterator{sw::PartitionEnumerator(k, max_part, min_height, max_height)};
        },
        "k"_a, "max_part"_a, "min_height"_a, "max_height"_a,
        "The partitions of k with bounded parts and height, in the order of schur_weyl.partitions.");

    nb::class_<SytIterator>(m, "SytIterator")
        .def("__iter__", [](nb::object self) { return self; })
        .def("__next__", [](SytIterator& self) {
            if (!self.tableaux.next()) throw nb::stop_iteration();
            const auto& rows = self.tableaux.rows();
            nb::object tableau = new_tuple(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) {
                set_item(tableau, i, int_tuple(rows[i].data(), rows[i].size()).release().ptr());
            }
            return tableau;
        });

    m.def(
        "standard_young_tableaux",
        [](const sw::Partition& lam) { return SytIterator{sw::SytEnumerator(lam)}; }, "lam"_a,
        "The standard Young tableaux of shape lam, in the order of schur_weyl.standard_young_tableaux.");

    nb::class_<SsytIterator>(m, "SsytIterator")
        .def("__iter__", [](nb::object self) { return self; })
        .def("__next__", [](SsytIterator& self) {
            if (!self.tableaux.next()) throw nb::stop_iteration();
            const auto& lam = self.tableaux.shape();
            const auto& values = self.tableaux.values();
            nb::object tableau = new_tuple(lam.size());
            for (size_t i = 0; i < lam.size(); ++i) {
                const int* row = values.data() + self.tableaux.row_offset(i);
                set_item(tableau, i, int_tuple(row, static_cast<size_t>(lam[i])).release().ptr());
            }
            return tableau;
        });

    m.def(
        "semi_standard_young_tableaux",
        [](const sw::Partition& lam, int64_t d) {
            return SsytIterator{sw::SsytEnumerator(lam, d, std::nullopt)};
        },
        "lam"_a, "d"_a,
        "The semistandard Young tableaux of shape lam with entries in 1..d, in the order of "
        "schur_weyl.semi_standard_young_tableau.");

    m.def(
        "semi_standard_young_tableaux_by_content",
        [](const sw::Partition& lam, std::vector<int64_t> content) {
            return SsytIterator{sw::SsytEnumerator(lam, 0, std::move(content))};
        },
        "lam"_a, "content"_a,
        "The semistandard Young tableaux of shape lam and the given content, in the order of "
        "schur_weyl.semi_standard_young_tableau_by_content.");

    m.def(
        "character_table",
        [](int n) {
            sw::SquareMatrix table;
            {
                nb::gil_scoped_release release;
                table = sw::character_table(n);
            }
            return square_array(std::move(table));
        },
        "n"_a, "chi^lam(mu) for all partitions lam (rows) and mu (columns) of n <= MAX_CHARACTER_N.");

    m.def(
        "character_row",
        [](const sw::Partition& lam) {
            std::vector<int64_t> row;
            {
                nb::gil_scoped_release release;
                row = sw::character_row(lam);
            }
            const size_t size = row.size();
            return to_array(std::move(row), {size});
        },
        "lam"_a, "chi^lam(mu) for every partition mu of |lam| <= MAX_CHARACTER_N.");

    m.def(
        "kostka_matrix",
        [](int n) {
            std::optional<sw::SquareMatrix> table;
            {
                nb::gil_scoped_release release;
                table = sw::kostka_matrix(n);
            }
            return square_array(std::move(table));
        },
        "n"_a, "K_{lam, mu} for all partitions lam (rows) and mu (columns) of n, or None on overflow.");

    m.def(
        "unitriangular_inverse",
        [](In<int64_t> a) {
            require(a, 2, "the matrix");
            if (a.shape(0) != a.shape(1)) throw std::invalid_argument("the matrix must be square");
            std::optional<sw::SquareMatrix> inverse;
            {
                nb::gil_scoped_release release;
                inverse = sw::unitriangular_inverse(a.data(), a.shape(0));
            }
            return square_array(std::move(inverse));
        },
        "a"_a, "The inverse of an upper unitriangular int64 matrix, or None if int64 might overflow.");

    // ------------------------------------------------------------- Young's orthogonal form

    m.def(
        "young_generators",
        [](const sw::Partition& lam) {
            sw::YoungGenerators generators;
            {
                nb::gil_scoped_release release;
                generators = sw::young_generators(lam);
            }
            const size_t rows = generators.f ? generators.axial.size() / generators.f : 0;
            return std::make_tuple(to_array(std::move(generators.axial), {rows, generators.f}),
                                   to_array(std::move(generators.partner), {rows, generators.f}));
        },
        "lam"_a,
        "(axial, partner), each (n - 1, f): the axial distance of k, k + 1 in each standard tableau, "
        "and the index of the tableau with them exchanged (itself if that is not standard).");

    m.def(
        "orthogonal_product",
        [](In<double> diag, In<double> off, In<int64_t> partner, const std::vector<int64_t>& steps) {
            require(diag, 2, "diag");
            const size_t generators = diag.shape(0), f = diag.shape(1);
            if (size_of(off) != generators * f || size_of(partner) != generators * f) {
                throw std::invalid_argument("diag, off and partner must have the same shape");
            }
            std::vector<double> product;
            {
                nb::gil_scoped_release release;
                product = sw::orthogonal_product(f, generators, diag.data(), off.data(), partner.data(), steps);
            }
            return to_array(std::move(product), {f, f});
        },
        "diag"_a, "off"_a, "partner"_a, "steps"_a,
        "rho(s_{steps[0]+1}) rho(s_{steps[1]+1}) ... from the generators in sparse form.");

    // ------------------------------------------------------------- tensors

    bind_tensor_kernels<double>(m);
    bind_tensor_kernels<std::complex<double>>(m);

    m.def(
        "jucys_murphy_projection",
        [](In<double> vectors, In<int64_t> adjacent, int n,
           const std::vector<std::tuple<int, double, double>>& steps) {
            require(vectors, 2, "vectors");
            require(adjacent, 2, "adjacent");
            const size_t rows = vectors.shape(0), columns = vectors.shape(1);
            if (n < 0 || adjacent.shape(0) != static_cast<size_t>(std::max(n - 1, 0)) || adjacent.shape(1) != rows) {
                throw std::invalid_argument("adjacent must be (n - 1, rows of vectors)");
            }
            std::vector<sw::ProjectionStep> schedule;
            for (const auto& [k, target, killed] : steps) schedule.push_back({k, target, killed});
            std::vector<double> out(vectors.data(), vectors.data() + rows * columns);
            {
                nb::gil_scoped_release release;
                sw::jucys_murphy_projection(out.data(), columns, adjacent.data(), rows, n, schedule);
            }
            return to_array(std::move(out), {rows, columns});
        },
        "vectors"_a, "adjacent"_a, "n"_a, "steps"_a,
        "Apply the steps (k, target, c): v <- (X_k v - c v) / (target - c) inside one weight space.");

    m.def(
        "schur_dense",
        [](In<double> v0, In<int64_t> moves, In<int64_t> index, In<int64_t> depth, In<int64_t> k,
           In<double> r, In<int64_t> rows, In<int64_t> cols, size_t f, size_t dimension, size_t columns) {
            const sw::PackedIsometries isometries = packed_isometries(v0, moves);
            const sw::TableauWalk walk = tableau_walk(index, depth, k, r);
            if (size_of(rows) != isometries.entries || size_of(cols) != isometries.entries) {
                throw std::invalid_argument("rows and cols need one value per entry");
            }
            std::vector<double> out(f * dimension * columns, 0.0);
            {
                nb::gil_scoped_release release;
                sw::schur_dense(isometries, walk, rows.data(), cols.data(), f, dimension, columns, out.data());
            }
            return to_array(std::move(out), {f, dimension, columns});
        },
        "v0"_a, "moves"_a, "index"_a, "depth"_a, "k"_a, "r"_a, "rows"_a, "cols"_a, "f"_a, "dimension"_a,
        "columns"_a, "The dense Schur transform blocks V[a, row, column] for one lam.");
}
