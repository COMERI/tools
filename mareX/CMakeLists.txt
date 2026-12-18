
cmake_minimum_required(VERSION 3.20)

project(mare LANGUAGES CXX)

add_compile_options(
    -Wall
    -Wextra
    -Werror
)

enable_testing()

#
# Dependencies
#

# Trilinos provides STK, Kokkos, and the other required libraries.
find_package(Trilinos REQUIRED)

# MPI is required by the STK/Trilinos configuration.
find_package(MPI REQUIRED)

message(STATUS "Trilinos_DIR = ${Trilinos_DIR}")
message(STATUS "Trilinos_VERSION = ${Trilinos_VERSION}")

# yaml-cpp reads the input file; pass its install with -DYAML_DIR, as for
# Mare-Nalu.
find_path(YAML_CPP_INCLUDE_DIR yaml-cpp/yaml.h PATHS ${YAML_DIR}/include REQUIRED)
find_library(YAML_CPP_LIBRARY NAMES yaml-cpp PATHS ${YAML_DIR}/lib REQUIRED)

message(STATUS "YAML_CPP_LIBRARY = ${YAML_CPP_LIBRARY}")


#
# Common include directories
#
# These directories are shared by the application and all unit tests.
#
set(MARE_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${Trilinos_DIR}/../../../include
)


#
# Common libraries
#
# All Mare executables link against Trilinos and MPI.
#
set(MARE_LIBRARIES
    ${Trilinos_LIBRARIES}
    ${YAML_CPP_LIBRARY}
    MPI::MPI_CXX
)


#
# Main application
#
# The application: main.cpp reads an input file and runs a Simulation.
#
set(APP_SOURCES
    src/env/MareXEnv.cpp
    src/input/InputOptions.cpp
    src/initial_condition/ConstantInitialCondition.cpp
    src/property/ConstantMaterialProperty.cpp
    src/simulation/Mesh.cpp
    src/simulation/Realm.cpp
    src/simulation/Simulation.cpp
    src/simulation/TimeIntegrator.cpp
    src/equation_system/EquationSystem.cpp
    src/equation_system/HeatCondEquationSystem.cpp
    src/linear_system/LinearSystem.cpp
    src/algorithm/AlgorithmDriver.cpp
    src/algorithm/SolverAlgDriver.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/diffusion/AssembleDiffusionScsElemAlg.cpp
    src/diffusion/AssembleDiffusionScsPenaltyWallAlg.cpp
    src/diffusion/AssembleConvectionScsWallAlg.cpp
    src/time/AssembleHeatCondTimeScvElemAlg.cpp
)

add_executable(mare
    main.cpp
    ${APP_SOURCES}
)

target_include_directories(mare
    PRIVATE
        ${MARE_INCLUDE_DIRS}
)

# System include: yaml-cpp's own headers would fail -Werror.
target_include_directories(mare SYSTEM PRIVATE ${YAML_CPP_INCLUDE_DIR})

target_link_libraries(mare
    PRIVATE
        ${MARE_LIBRARIES}
)


#
# Unit-test helper function
#
# Defines a standalone unit-test executable.
#
# Arguments:
#   test_name  - Name of the executable
#   ARGN       - Source files required by that test
#
# Each test receives the common include directories and libraries.
# This avoids duplicating configuration as the test suite grows.
#
function(add_cvfem_unit_test test_name)

    add_executable(${test_name}
        ${ARGN}
    )

    target_include_directories(${test_name}
        PRIVATE
            ${MARE_INCLUDE_DIRS}
    )

    target_include_directories(${test_name} SYSTEM PRIVATE ${YAML_CPP_INCLUDE_DIR})

    target_compile_definitions(${test_name}
        PRIVATE
        MARE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_link_libraries(${test_name}
        PRIVATE
            ${MARE_LIBRARIES}
    )

endfunction()


#
# Unit tests
#
# Each test is registered by calling add_cvfem_unit_test().
# Only provide the test source and the algorithm source files it needs.
#

# nodal volume
add_cvfem_unit_test(cvfem_nodal_volume_unit_test
    tests/unit/ComputeNodalVolumeElemTest.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/algorithm/AlgorithmDriver.cpp
)

add_test(
    NAME cvfem_nodal_volume
    COMMAND cvfem_nodal_volume_unit_test
)

# nodal SCV gradTemp
add_cvfem_unit_test(cvfem_grad_temperature_unit_test
    tests/unit/ComputeGradTemperatureElemTest.cpp
    src/gradient/ComputeNodalGradScalarScvElemAlg.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/algorithm/AlgorithmDriver.cpp
)

add_test(
    NAME cvfem_grad_temperature
    COMMAND cvfem_grad_temperature_unit_test
)

# nodal SCS gradTemp
add_cvfem_unit_test(cvfem_grad_temperature_scs_unit_test
    tests/unit/ComputeGradTemperatureScsElemTest.cpp
    src/gradient/ComputeNodalGradScalarScsElemAlg.cpp
    src/gradient/ComputeNodalGradScalarScsBoundaryAlg.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/algorithm/AlgorithmDriver.cpp
)

add_test(
    NAME cvfem_grad_temperature_scs
    COMMAND cvfem_grad_temperature_scs_unit_test
)

# heat conduction solve
add_cvfem_unit_test(cvfem_heat_conduction_solve_unit_test
    tests/unit/HeatConductionSolveTest.cpp
    src/linear_system/LinearSystem.cpp
    src/algorithm/SolverAlgDriver.cpp
    src/diffusion/AssembleDiffusionScsElemAlg.cpp
    src/diffusion/AssembleDiffusionScsPenaltyWallAlg.cpp
    src/diffusion/AssembleConvectionScsWallAlg.cpp
    src/time/AssembleHeatCondTimeScvElemAlg.cpp
)

add_test(
    NAME cvfem_heat_conduction_solve
    COMMAND cvfem_heat_conduction_solve_unit_test
)

# The same test on two ranks.
add_test(
    NAME cvfem_heat_conduction_solve_np2
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:cvfem_heat_conduction_solve_unit_test>
)

set_tests_properties(cvfem_heat_conduction_solve_np2 PROPERTIES PROCESSORS 2)

# input file parsing
add_cvfem_unit_test(cvfem_input_options_unit_test
    tests/unit/InputOptionsTest.cpp
    src/input/InputOptions.cpp
)

add_test(
    NAME cvfem_input_options
    COMMAND cvfem_input_options_unit_test
)

#
# Integrated (regression) tests
#
# Each runs mare on tests/integrated/<name>/<name>.i in its own build
# directory, which links the mesh directory (mesh paths in an input file are
# relative to the working directory), and compares the per-step Mean System
# Norm with <name>.norm.gold to an absolute tolerance
# (tests/integrated/pass_fail.sh).
function(add_mare_regression_test name np tolerance)

    set(test_dir ${CMAKE_CURRENT_BINARY_DIR}/tests/integrated/${name}/np${np})
    file(MAKE_DIRECTORY ${test_dir})
    file(CREATE_LINK ${CMAKE_CURRENT_SOURCE_DIR}/mesh ${test_dir}/mesh SYMBOLIC)

    set(source_dir ${CMAKE_CURRENT_SOURCE_DIR}/tests/integrated/${name})

    add_test(
        NAME ${name}_np${np}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/integrated/pass_fail.sh
                ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                $<TARGET_FILE:mare> ${source_dir}/${name}.i ${name}_np${np}
                ${source_dir}/${name}.norm.gold ${tolerance}
        WORKING_DIRECTORY ${test_dir}
    )

    set_tests_properties(${name}_np${np} PROPERTIES PROCESSORS ${np})

endfunction()

# transient heat conduction: weak wall temperature and convection
add_mare_regression_test(cvfemHC 1 1.0e-10)
add_mare_regression_test(cvfemHC 2 1.0e-10)

# the same, with a lumped mass
add_mare_regression_test(cvfemHCLumped 1 1.0e-10)
add_mare_regression_test(cvfemHCLumped 2 1.0e-10)
