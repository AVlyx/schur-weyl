cmake_minimum_required(VERSION 3.15...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.10 REQUIRED
  COMPONENTS Interpreter Development.Module
  OPTIONAL_COMPONENTS Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)
find_package(Threads REQUIRED)

# The python.org (MSVC-built) CPython needs an MSVC-built extension: a MinGW build compiles but
# fails to import, because Python does not search PATH for the MinGW runtime DLLs.
if(WIN32 AND NOT MSVC)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_platform())"
    OUTPUT_VARIABLE SCHUR_WEYL_PYTHON_PLATFORM
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(SCHUR_WEYL_PYTHON_PLATFORM MATCHES "^win")
    message(FATAL_ERROR
      "This Python needs extensions built with MSVC, but CMake picked ${CMAKE_CXX_COMPILER}. "
      "Select a Visual Studio generator, e.g. set the environment variable "
      "CMAKE_GENERATOR=\"Visual Studio 17 2022\", and build again.")
  endif()
endif()

# STABLE_ABI: one abi3 extension for CPython 3.12+ (ignored on older versions).
# NOMINSIZE: optimise for speed (-O3) rather than size, the nanobind default.
nanobind_add_module(_core STABLE_ABI NOMINSIZE
  src/cpp/core.cpp
  src/cpp/combinatorics.cpp
  src/cpp/parallel.cpp
  src/cpp/partitions.cpp
  src/cpp/tableaux.cpp
  src/cpp/tensor.cpp
  src/cpp/young.cpp)

target_link_libraries(_core PRIVATE Threads::Threads)

install(TARGETS _core LIBRARY DESTINATION schur_weyl)
