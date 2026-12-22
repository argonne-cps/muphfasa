# CMakeLists for the muphfasa test suite.
# Unit tests use the lightweight AMReX test infrastructure; regression tests
# run the full solver binary and compare output against reference data.

cmake_minimum_required(VERSION 3.20)

# ── Unit tests ────────────────────────────────────────────────────────────
# Each test_*.cpp defines its own main(), so each gets its own executable
# (the AMReX idiom) rather than being linked together. All of them link
# against the solver sources directly (excluding main.cpp) so the tests stay
# in sync with the main executable without needing a shared library.
set(SOLVER_SOURCES_NO_MAIN
    ${CMAKE_SOURCE_DIR}/src/LBM/LatticeDescriptor.cpp
    ${CMAKE_SOURCE_DIR}/src/LBM/Macroscopic.cpp
    ${CMAKE_SOURCE_DIR}/src/LBM/Equilibrium.cpp
    ${CMAKE_SOURCE_DIR}/src/LBM/Streaming.cpp
    ${CMAKE_SOURCE_DIR}/src/LBM/Collision.cpp
    ${CMAKE_SOURCE_DIR}/src/LBM/Initialization.cpp
    ${CMAKE_SOURCE_DIR}/src/LBM/BoundaryConditions.cpp
    ${CMAKE_SOURCE_DIR}/src/LBM/Units.cpp
    ${CMAKE_SOURCE_DIR}/src/Geometry/GeometryHandler.cpp
    ${CMAKE_SOURCE_DIR}/src/IO/InputParser.cpp
    ${CMAKE_SOURCE_DIR}/src/IO/Checkpoint.cpp
    ${CMAKE_SOURCE_DIR}/src/IO/Plotfile.cpp
    ${CMAKE_SOURCE_DIR}/src/IO/InSitu.cpp
    ${CMAKE_SOURCE_DIR}/src/Simulation/SimulationSetup.cpp
    ${CMAKE_SOURCE_DIR}/src/Simulation/SimulationFactory.cpp
)

# Default initial-condition routine (quiescent start); see
# src/Simulation/InitData.cpp. add_regression_analysis_test() can override
# this per-test with a problem-specific InitData.cpp (e.g. tgv2d's).
set(DEFAULT_INIT_DATA ${CMAKE_SOURCE_DIR}/src/Simulation/InitData.cpp)

# Default embedded-boundary geometry (a box at the origin); see
# src/Geometry/EBFunc.cpp. Overridable per test like InitData.cpp.
set(DEFAULT_EB_FUNC ${CMAKE_SOURCE_DIR}/src/Geometry/EBFunc.cpp)

set(UNIT_TEST_NAMES
    test_lattice
    test_macroscopic
    test_equilibrium
    test_units
    test_bc_corners
    test_mass_conservation
    test_forcing
    test_restart
    test_insitu
    test_macro_ghosts
    test_collision_models
    test_jobinfo
    test_eb_links
    test_init_relax
)

foreach(test_name IN LISTS UNIT_TEST_NAMES)
    add_executable(${test_name} unit/${test_name}.cpp ${SOLVER_SOURCES_NO_MAIN} ${DEFAULT_INIT_DATA} ${DEFAULT_EB_FUNC})

    target_include_directories(${test_name} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/src/Simulation)

    target_link_libraries(${test_name} PRIVATE AMReX::amrex_${muphfasa_DIM}d muphfasa_jobinfo)

    if(AMReX_CUDA)
        setup_target_for_cuda_compilation(${test_name})
    endif()

    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

# ── Regression tests ──────────────────────────────────────────────────────
# Each regression test runs the solver binary with a reference input file and
# checks that key diagnostics (e.g. error norms) fall below a tolerance.

function(add_regression_test name)
    add_test(
        NAME regression_${name}
        COMMAND $<TARGET_FILE:muphfasa> inputs
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/regression/${name}
    )
endfunction()


# Regression tests that need their own analysis code (e.g. comparing against
# an analytic solution) instead of just checking the solver runs to
# completion: build a dedicated executable, same idiom as the unit tests
# above, and run it from its regression/<name>/ directory so it can find its
# own "inputs" file via a relative path.
# init_data (optional): path to an InitData.cpp overriding the default
# quiescent initData() for this problem (e.g. an analytic initial velocity
# field). Defaults to DEFAULT_INIT_DATA if omitted.
# eb_func (optional, after init_data): path to an EBFunc.cpp overriding the
# default embedded-boundary geometry. Defaults to DEFAULT_EB_FUNC if omitted.
function(add_regression_analysis_test name)
    if(ARGC GREATER 1)
        set(init_data ${ARGV1})
    else()
        set(init_data ${DEFAULT_INIT_DATA})
    endif()

    if(ARGC GREATER 2)
        set(eb_func ${ARGV2})
    else()
        set(eb_func ${DEFAULT_EB_FUNC})
    endif()

    add_executable(test_${name} regression/${name}/main.cpp ${SOLVER_SOURCES_NO_MAIN} ${init_data} ${eb_func})

    target_include_directories(test_${name} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/src/Simulation)
    target_link_libraries(test_${name} PRIVATE AMReX::amrex_${muphfasa_DIM}d muphfasa_jobinfo)

    if(AMReX_CUDA)
        setup_target_for_cuda_compilation(test_${name})
    endif()

    # 3D builds use inputs3d when the test provides one (the 2D "inputs" names
    # a D2Q9 lattice, which a 3D build rejects).
    set(input_file inputs)
    if(muphfasa_DIM EQUAL 3 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/regression/${name}/inputs3d)
        set(input_file inputs3d)
    endif()

    add_test(
        NAME regression_${name}
        COMMAND $<TARGET_FILE:test_${name}> ${input_file}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/regression/${name}
    )
endfunction()

add_regression_analysis_test(couette)
# tgv2d and lid2d are inherently 2D (D2Q9 inputs), so they are 2D-build only.
if(muphfasa_DIM EQUAL 2)
    add_regression_analysis_test(tgv2d ${CMAKE_CURRENT_SOURCE_DIR}/regression/tgv2d/InitData.cpp)
    add_regression_analysis_test(lid2d)
    # iterative (fixed-velocity) initialization on a velocity-only Taylor-Green start;
    # own InitData.cpp (rho = 1), reuses ../tgv2d/TgvAnalytic.H
    add_regression_analysis_test(init_relax_tgv ${CMAKE_CURRENT_SOURCE_DIR}/regression/init_relax_tgv/InitData.cpp)
else()
    message(STATUS "Skipping 2D-only regression tests (tgv2d, lid2d, init_relax_tgv) in a ${muphfasa_DIM}D build")
endif()
# cylinder2d needs an embedded boundary (muphfasa_ENABLE_EB) and is 2D only. It
# supplies its own EBFunc.cpp (the cylinder), overriding the default box. Same
# executable, a cheaper Re = 20 steady-wake configuration (inputs_re20).
if(muphfasa_ENABLE_EB AND muphfasa_DIM EQUAL 2)
    add_regression_analysis_test(cylinder2d ${DEFAULT_INIT_DATA}
        ${CMAKE_CURRENT_SOURCE_DIR}/regression/cylinder2d/EBFunc.cpp)
    add_test(
        NAME regression_cylinder2d_re20
        COMMAND $<TARGET_FILE:test_cylinder2d> inputs_re20
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/regression/cylinder2d
    )
else()
    message(STATUS "Skipping cylinder2d regression test (needs muphfasa_ENABLE_EB and a 2D build)")
endif()
# pipe_poiseuille needs an embedded boundary (muphfasa_ENABLE_EB) and runs in
# 2D and 3D (add_regression_analysis_test picks inputs3d automatically in 3D).
# It supplies its own EBFunc.cpp: EB channel walls in 2D, a pipe along x in 3D,
# overriding the default box.
if(muphfasa_ENABLE_EB)
    add_regression_analysis_test(pipe_poiseuille ${DEFAULT_INIT_DATA}
        ${CMAKE_CURRENT_SOURCE_DIR}/regression/pipe_poiseuille/EBFunc.cpp)
else()
    message(STATUS "Skipping pipe_poiseuille regression test (needs muphfasa_ENABLE_EB)")
endif()
# init_relax_pipe: iterative initialization of the forced EB pipe (3-D, needs EB). Own
# InitData.cpp (analytic profile); the pipe geometry is pipe_poiseuille's EBFunc.cpp.
if(muphfasa_ENABLE_EB AND muphfasa_DIM EQUAL 3)
    add_regression_analysis_test(init_relax_pipe
        ${CMAKE_CURRENT_SOURCE_DIR}/regression/init_relax_pipe/InitData.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/regression/pipe_poiseuille/EBFunc.cpp)
else()
    message(STATUS "Skipping init_relax_pipe regression test (needs muphfasa_ENABLE_EB and a 3D build)")
endif()
add_regression_analysis_test(poiseuille)
# Same executable, inflow / PressureOutlet configuration (inputs_inflow in 2D,
# inputs3d_inflow in 3D).
if(muphfasa_DIM EQUAL 3)
    set(poiseuille_inflow_input inputs3d_inflow)
else()
    set(poiseuille_inflow_input inputs_inflow)
endif()
add_test(
    NAME regression_poiseuille_inflow
    COMMAND $<TARGET_FILE:test_poiseuille> ${poiseuille_inflow_input}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/regression/poiseuille
)
# Same executable, periodic channel started with init.strategy = relax (inputs_relax /
# inputs3d_relax include inputs / inputs3d and only switch the initialization).
if(muphfasa_DIM EQUAL 3)
    set(poiseuille_relax_input inputs3d_relax)
else()
    set(poiseuille_relax_input inputs_relax)
endif()
add_test(
    NAME regression_poiseuille_relax
    COMMAND $<TARGET_FILE:test_poiseuille> ${poiseuille_relax_input}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/regression/poiseuille
)
# TRT and MRT with magic parameter 3/16: halfway bounce-back walls then sit
# exactly midway, so the steady discrete solution is the analytic parabola
# (observed ~2e-11 relative to U_max; the tolerance covers the steady-state
# residual left after sim.max_step).
if(muphfasa_DIM EQUAL 3)
    set(poiseuille_input inputs3d)
else()
    set(poiseuille_input inputs)
endif()
foreach(model TRT MRT)
    string(TOLOWER ${model} model_lc)
    add_test(
        NAME regression_poiseuille_${model_lc}
        COMMAND $<TARGET_FILE:test_poiseuille> ${poiseuille_input}
                lbm.collision_model=${model} lbm.magic_param=0.1875 test.max_rel_err=1e-8
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/regression/poiseuille
    )
endforeach()
# The poiseuille runs write the same plotfile names into the same directory.
set_tests_properties(regression_poiseuille regression_poiseuille_inflow regression_poiseuille_relax
                     regression_poiseuille_trt regression_poiseuille_mrt
                     PROPERTIES RESOURCE_LOCK poiseuille_dir)
add_regression_analysis_test(uniform_force)
# Uniform forcing is exact for every collision model (sum c f grows by F per step).
foreach(model TRT MRT)
    string(TOLOWER ${model} model_lc)
    set(uniform_force_input inputs)
    if(muphfasa_DIM EQUAL 3 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/regression/uniform_force/inputs3d)
        set(uniform_force_input inputs3d)
    endif()
    add_test(
        NAME regression_uniform_force_${model_lc}
        COMMAND $<TARGET_FILE:test_uniform_force> ${uniform_force_input} lbm.collision_model=${model}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/regression/uniform_force
    )
endforeach()
