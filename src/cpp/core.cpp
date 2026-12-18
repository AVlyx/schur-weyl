// schur_weyl._core: compiled kernels behind the pure-Python reference implementation.
//
// Internal module. The public API stays in Python: `schur_weyl._backend` loads this module, and
// each Python routine checks its arguments and dispatches here when the module is available.
// Every kernel gives the same results, in the same order, as the Python code it replaces.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "combinatorics.hpp"
#include "partitions.hpp"
#include "tableaux.hpp"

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

using Int64Array = nb::ndarray<nb::numpy, int64_t>;

Int64Array to_array(std::vector<int64_t> data, std::initializer_list<size_t> shape) {
    auto* owned = new std::vector<int64_t>(std::move(data));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
    return Int64Array(owned->data(), shape, owner);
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
        [](nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> a) {
            if (a.shape(0) != a.shape(1)) throw std::invalid_argument("the matrix must be square");
            std::optional<sw::SquareMatrix> inverse;
            {
                nb::gil_scoped_release release;
                inverse = sw::unitriangular_inverse(a.data(), a.shape(0));
            }
            return square_array(std::move(inverse));
        },
        "a"_a, "The inverse of an upper unitriangular int64 matrix, or None if int64 might overflow.");
}
