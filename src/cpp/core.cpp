// schur_weyl._core: compiled kernels behind the pure-Python reference implementation.
//
// Internal module. The public API stays in Python; `schur_weyl._backend` loads this module
// and each Python routine dispatches here when it is available.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <string>

namespace nb = nanobind;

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

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Compiled kernels of schur_weyl (internal: use the public Python API).";
    m.attr("compiler") = compiler();
}
