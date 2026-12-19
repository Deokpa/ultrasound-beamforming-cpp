cmake_minimum_required(VERSION 3.20)
project(usbf VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(USBF_BUILD_TESTS "Build unit tests" ON)
option(USBF_BUILD_BENCHMARKS "Build Google Benchmark suite" ON)
option(USBF_SANITIZE "Build with address/undefined sanitizers" OFF)
option(USBF_WITH_CUDA "Build the CUDA DAS (needs nvcc)" OFF)

find_package(HDF5 REQUIRED COMPONENTS C)
# MSVC's default OpenMP is version 2.0 (signed loop indices only, no omp_get_schedule).
# CMake 3.30+ selects the LLVM runtime (-openmp:llvm) with this variable.
if(MSVC)
  set(OpenMP_RUNTIME_MSVC llvm)
endif()
find_package(OpenMP)

add_library(usbf
  src/types.cpp
  src/beamform.cpp
  src/beamform_reference.cpp
  src/combiners.cpp
  src/signal.cpp
  src/metrics.cpp
  src/simulate.cpp
  src/io.cpp
  src/fixed_point.cpp
  src/bmode.cpp
  src/doppler.cpp
  src/linalg.cpp
  src/fkmig.cpp
  src/ubp.cpp
  src/gpu/gpu_host.cpp)
# AVX2 inner loop: only this file is compiled for AVX2, the kernel is chosen at run time.
include(CheckCXXCompilerFlag)
if(MSVC)
  # MSVC: /arch:AVX2 enables the intrinsics; /fp:precise (the default) does not contract a*b+c.
  check_cxx_compiler_flag(/arch:AVX2 USBF_COMPILER_HAS_MAVX2)
  set(USBF_AVX2_OPTIONS "/arch:AVX2")
else()
  check_cxx_compiler_flag(-mavx2 USBF_COMPILER_HAS_MAVX2)
  set(USBF_AVX2_OPTIONS "-mavx2;-ffp-contract=off")
endif()
if(USBF_COMPILER_HAS_MAVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  target_sources(usbf PRIVATE src/gather_avx2.cpp)
  set_source_files_properties(src/gather_avx2.cpp PROPERTIES COMPILE_OPTIONS "${USBF_AVX2_OPTIONS}")
  target_compile_definitions(usbf PRIVATE USBF_HAS_AVX2)
endif()
target_include_directories(usbf PUBLIC include)
# Optional CUDA DAS. The .cu file is plain C++17 (no usbf headers), so CUDA 11.x works too.
if(USBF_WITH_CUDA)
  enable_language(CUDA)
  if(NOT USBF_CUDA_ARCHITECTURES)
    set(USBF_CUDA_ARCHITECTURES 75 86 87 89)  # Turing, Ampere, Jetson Orin, Ada
  endif()
  find_package(CUDAToolkit REQUIRED)
  target_sources(usbf PRIVATE src/gpu/das_cuda.cu)
  set_target_properties(usbf PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${USBF_CUDA_ARCHITECTURES}")
  target_link_libraries(usbf PRIVATE CUDA::cudart)
  target_compile_definitions(usbf PRIVATE USBF_HAS_CUDA)
endif()
target_include_directories(usbf PRIVATE ${HDF5_INCLUDE_DIRS})
target_link_libraries(usbf PRIVATE ${HDF5_C_LIBRARIES})
target_compile_definitions(usbf PRIVATE ${HDF5_DEFINITIONS})
if(OpenMP_CXX_FOUND)
  target_link_libraries(usbf PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(usbf PUBLIC USBF_HAS_OPENMP)
endif()

if(MSVC)
  target_compile_options(usbf PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
  target_compile_options(usbf PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
endif()

if(USBF_SANITIZE AND NOT MSVC)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
  target_compile_options(usbf PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(usbf PUBLIC -fsanitize=address,undefined)
endif()

add_executable(usbf_cli apps/usbf.cpp)
set_target_properties(usbf_cli PROPERTIES OUTPUT_NAME usbf)
target_link_libraries(usbf_cli PRIVATE usbf)

if(USBF_BUILD_TESTS)
  enable_testing()
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()
  add_executable(usbf_tests
    tests/test_signal.cpp
    tests/test_metrics.cpp
    tests/test_beamform.cpp
    tests/test_io.cpp
    tests/test_fixed_point.cpp
    tests/test_bmode.cpp
    tests/test_doppler.cpp
    tests/test_linalg.cpp
    tests/test_fkmig.cpp
    tests/test_ubp.cpp
    tests/test_gpu.cpp)
  target_link_libraries(usbf_tests PRIVATE usbf GTest::gtest_main)
  if(USBF_COMPILER_HAS_MAVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    target_compile_definitions(usbf_tests PRIVATE USBF_HAS_AVX2)
  endif()
  include(GoogleTest)
  gtest_discover_tests(usbf_tests)
endif()

if(USBF_BUILD_BENCHMARKS)
  find_package(benchmark QUIET)
  if(NOT benchmark_FOUND)
    include(FetchContent)
    FetchContent_Declare(googlebenchmark
      URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googlebenchmark)
  endif()
  add_executable(usbf_bench bench/bench_beamform.cpp)
  target_link_libraries(usbf_bench PRIVATE usbf benchmark::benchmark)
endif()
