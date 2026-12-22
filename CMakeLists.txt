# Top-level CMakeLists for muphfasa: an AMReX-based Lattice Boltzmann solver.
# Supports CPU (MPI + optional OpenMP) and GPU (CUDA, HIP, SYCL) backends.
# AMReX is vendored as a git submodule under external/amrex and built from
# source via add_subdirectory(); mirrors the options exposed by GNUmakefile.

cmake_minimum_required(VERSION 3.20)

# Version from src/Version.H, the single source shared with GNUMake and job_info.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/src/Version.H" _muphfasa_version_line
     REGEX "#define MUPHFASA_VERSION_STRING")
string(REGEX MATCH "\"([0-9.]+)\"" _muphfasa_version_match "${_muphfasa_version_line}")
project(muphfasa VERSION ${CMAKE_MATCH_1} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Backend options ────────────────────────────────────────────────────────────
set(muphfasa_DIM 3 CACHE STRING "Dimensionality of the solver (1, 2, or 3)")
set_property(CACHE muphfasa_DIM PROPERTY STRINGS 1 2 3)

option(muphfasa_ENABLE_MPI  "Enable MPI distributed parallelism"   ON)
option(muphfasa_ENABLE_OMP  "Enable OpenMP threading"              OFF)
option(muphfasa_ENABLE_CUDA "Enable NVIDIA CUDA GPU backend"       OFF)
option(muphfasa_ENABLE_HIP  "Enable AMD HIP GPU backend"           OFF)
option(muphfasa_ENABLE_SYCL "Enable SYCL GPU backend (oneAPI DPC++/icpx or AdaptiveCpp)" OFF)
option(muphfasa_ENABLE_EB   "Enable AMReX embedded-boundary support" OFF)
option(muphfasa_ENABLE_ASCENT "Enable in situ visualization with Ascent (needs Conduit + Ascent; pass -DAscent_DIR=<install>/lib/cmake/ascent)" OFF)

if( (muphfasa_ENABLE_CUDA AND muphfasa_ENABLE_HIP) OR
    (muphfasa_ENABLE_CUDA AND muphfasa_ENABLE_SYCL) OR
    (muphfasa_ENABLE_HIP  AND muphfasa_ENABLE_SYCL) )
    message(FATAL_ERROR "CUDA, HIP and SYCL backends are mutually exclusive.")
endif()

if(muphfasa_ENABLE_CUDA)
    set(AMReX_GPU_BACKEND "CUDA" CACHE STRING "" FORCE)
elseif(muphfasa_ENABLE_HIP)
    set(AMReX_GPU_BACKEND "HIP" CACHE STRING "" FORCE)
elseif(muphfasa_ENABLE_SYCL)
    set(AMReX_GPU_BACKEND "SYCL" CACHE STRING "" FORCE)
else()
    set(AMReX_GPU_BACKEND "NONE" CACHE STRING "" FORCE)
endif()

# ── AMReX ─────────────────────────────────────────────────────────────────────
# Built from the vendored submodule at external/amrex; forward our backend
# choices to AMReX's own CMake options before pulling it in.
set(AMReX_SPACEDIM  ${muphfasa_DIM}       CACHE STRING "" FORCE)
set(AMReX_MPI       ${muphfasa_ENABLE_MPI}  CACHE BOOL   "" FORCE)
set(AMReX_OMP       ${muphfasa_ENABLE_OMP}  CACHE BOOL   "" FORCE)
set(AMReX_EB        ${muphfasa_ENABLE_EB}   CACHE BOOL   "" FORCE)
# Ascent in situ: AMReX provides the Conduit Blueprint converter and links Ascent
# (ascent::ascent_mpi when MPI is on). AMREX_USE_ASCENT then enables src/IO/InSitu.cpp.
set(AMReX_CONDUIT   ${muphfasa_ENABLE_ASCENT} CACHE BOOL "" FORCE)
set(AMReX_ASCENT    ${muphfasa_ENABLE_ASCENT} CACHE BOOL "" FORCE)

# util/powerspec needs AMReX's FFT module (and FFTW or a vendor FFT library).
option(muphfasa_BUILD_POWERSPEC "Build the power-spectrum utility util/powerspec (enables AMReX_FFT)" OFF)
set(AMReX_FFT       ${muphfasa_BUILD_POWERSPEC} CACHE BOOL "" FORCE)

if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/external/amrex/CMakeLists.txt)
    message(FATAL_ERROR
        "external/amrex is empty. Run 'git submodule update --init --recursive'.")
endif()

add_subdirectory(external/amrex)

# AMReX's buildInfo (build date/machine, compiler and flags, git describe of
# muphfasa and AMReX) is written into every job_info; see src/IO/JobInfo.cpp.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/external/amrex/Tools/CMake")
include(AMReXBuildInfo)

# ── Sources ───────────────────────────────────────────────────────────────────
set(MUPHFASA_SOURCES
    src/main.cpp
    src/LBM/LatticeDescriptor.cpp
    src/LBM/Macroscopic.cpp
    src/LBM/Equilibrium.cpp
    src/LBM/Streaming.cpp
    src/LBM/Collision.cpp
    src/LBM/Initialization.cpp
    src/LBM/BoundaryConditions.cpp
    src/LBM/Units.cpp
    src/Geometry/GeometryHandler.cpp
    src/Geometry/EBFunc.cpp
    src/IO/InputParser.cpp
    src/IO/Checkpoint.cpp
    src/IO/Plotfile.cpp
    src/IO/InSitu.cpp
    src/Simulation/SimulationSetup.cpp
    src/Simulation/SimulationFactory.cpp
    src/Simulation/InitData.cpp
)

# job_info writer, compiled once into its own library that also carries
# AMReX's generated buildInfo. (generate_buildinfo writes into
# <build>/<target>/, which for the 'muphfasa' target is the executable's path.)
add_library(muphfasa_jobinfo STATIC src/IO/JobInfo.cpp)
target_include_directories(muphfasa_jobinfo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(muphfasa_jobinfo PUBLIC AMReX::amrex_${muphfasa_DIM}d)
if(AMReX_CUDA)
    setup_target_for_cuda_compilation(muphfasa_jobinfo)
endif()
generate_buildinfo(muphfasa_jobinfo "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(muphfasa_jobinfo PRIVATE MUPHFASA_HAVE_BUILDINFO)
# Re-run the configure step (refreshing the git hash) after a commit or checkout.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git/HEAD")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 "${CMAKE_CURRENT_SOURCE_DIR}/.git/HEAD")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git/logs/HEAD")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                     "${CMAKE_CURRENT_SOURCE_DIR}/.git/logs/HEAD")
    endif()
endif()

add_executable(muphfasa ${MUPHFASA_SOURCES})

target_include_directories(muphfasa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(muphfasa PRIVATE AMReX::amrex_${muphfasa_DIM}d muphfasa_jobinfo)

if(AMReX_CUDA)
    setup_target_for_cuda_compilation(muphfasa)
endif()

# ── Utilities ──────────────────────────────────────────────────────────────────
option(muphfasa_BUILD_UTIL "Build standalone helper utils (util/)" OFF)
if(muphfasa_BUILD_UTIL OR muphfasa_BUILD_POWERSPEC)
    add_subdirectory(util)
endif()

# ── Tests ─────────────────────────────────────────────────────────────────────
option(muphfasa_BUILD_TESTS "Build the validation and unit test suite" OFF)
if(muphfasa_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
