cmake_minimum_required(VERSION 3.12)
project(iPEPS LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (QLTEN_USE_GPU)
  message(FATAL_ERROR "Examples are CPU-only for now. Build without QLTEN_USE_GPU.")
endif ()

set(TENSORTOOLKIT_ROOT "$ENV{HOME}/TensorToolkit")
if (DEFINED MY_LIBS_ROOT)
  set(TENSORTOOLKIT_ROOT "${MY_LIBS_ROOT}/TensorToolkit")
endif ()

if (NOT DEFINED QLTEN_HEADER_PATH)
  set(QLTEN_HEADER_PATH "${TENSORTOOLKIT_ROOT}/include")
endif ()

if (NOT QLMPS_USE_GPU)
  find_path(HPTT_INCLUDE_DIR hptt.h HINTS "${TENSORTOOLKIT_ROOT}/include")
  find_library(HPTT_LIBRARY NAMES hptt libhptt HINTS "${TENSORTOOLKIT_ROOT}/lib")

  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(HPTT DEFAULT_MSG HPTT_INCLUDE_DIR HPTT_LIBRARY)
  if (NOT HPTT_FOUND)
    message(FATAL_ERROR "Failed to find HPTT under ${TENSORTOOLKIT_ROOT}.")
  endif ()
endif ()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules/MathBackend.cmake)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(MPI REQUIRED)

if (NOT BLA_VENDOR STREQUAL "Intel10_64lp" OR CMAKE_CXX_COMPILER_ID STREQUAL "Intel")
  find_package(OpenMP REQUIRED)
  link_libraries(OpenMP::OpenMP_CXX)
endif ()

set(COMMON_INCLUDE_DIRS
    ${QLTEN_HEADER_PATH}
    ${HPTT_INCLUDE_DIR}
    ${MPI_CXX_INCLUDE_DIRS}
    ${BLAS_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

set(COMMON_LINK_LIBS
    ${HPTT_LIBRARY}
    MPI::MPI_CXX
    BLAS::BLAS
    LAPACK::LAPACK
)

function(add_ipeps_executable target_name source_file)
  add_executable(${target_name} ${source_file})
  target_include_directories(${target_name} PRIVATE ${COMMON_INCLUDE_DIRS})
  target_link_libraries(${target_name} PRIVATE ${COMMON_LINK_LIBS})
endfunction()

add_ipeps_executable(main src/main.cpp)
add_ipeps_executable(SimpleUpdate src/SimpleUpdate.cpp)
add_ipeps_executable(TRG src/TRG.cpp)
add_ipeps_executable(ctmrg_ising_benchmark src/CTMRG/ising_ctmrg_benchmark.cpp)
