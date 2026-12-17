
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
    MPI::MPI_CXX
)


#
# Main application
#
# The application has its own main.cpp and includes the source files
# for the MARE algorithms.
#
set(APP_SOURCES
    src/algorithm/AlgorithmDriver.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/gradient/ComputeNodalGradScalarScvElemAlg.cpp
    src/gradient/ComputeNodalGradScalarScsElemAlg.cpp
    src/gradient/ComputeNodalGradScalarScsBoundaryAlg.cpp
)

add_executable(mare
    main.cpp
    ${APP_SOURCES}
)

target_include_directories(mare
    PRIVATE
        ${MARE_INCLUDE_DIRS}
)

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
    tests/ComputeNodalVolumeElemTest.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/algorithm/AlgorithmDriver.cpp
)

add_test(
    NAME cvfem_nodal_volume
    COMMAND cvfem_nodal_volume_unit_test
)

# nodal SCV gradTemp
add_cvfem_unit_test(cvfem_grad_temperature_unit_test
    tests/ComputeGradTemperatureElemTest.cpp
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
    tests/ComputeGradTemperatureScsElemTest.cpp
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
    tests/HeatConductionSolveTest.cpp
    src/linear_system/LinearSystem.cpp
    src/algorithm/SolverAlgDriver.cpp
    src/diffusion/AssembleDiffusionScsElemAlg.cpp
    src/diffusion/AssembleDiffusionScsPenaltyWallAlg.cpp
    src/diffusion/AssembleConvectionScsWallAlg.cpp
    src/time/AssembleTimeScvElemAlg.cpp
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
