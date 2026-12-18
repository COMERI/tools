/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "algorithm/AlgorithmType.h"
#include "diffusion/AssembleConvectionScsWallAlg.h"
#include "diffusion/AssembleDiffusionScsElemAlg.h"
#include "diffusion/AssembleDiffusionScsPenaltyWallAlg.h"
#include "time/AssembleHeatCondTimeScvElemAlg.h"
#include "linear_system/LinearSystem.h"
#include "algorithm/SolverAlgDriver.h"
#include "element/Tri3SCSElement.h"

#include <Kokkos_Core.hpp>

#include <Teuchos_DefaultMpiComm.hpp>

#include <Tpetra_MultiVector.hpp>

#include <stk_io/StkMeshIoBroker.hpp>

#include <Ioss_Property.h>

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/FieldState.hpp>
#include <stk_mesh/base/FieldBLAS.hpp>
#include <stk_mesh/base/FieldParallel.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/NgpFieldBLAS.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stk_util/parallel/Parallel.hpp>
#include <stk_util/parallel/ParallelReduce.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

// Transient heat conduction on the Tet4 cube [-L, L]^3: convection on surface_1
// (z = L), 600 on surface_2 (z = -L) and adiabatic on all others. The exact
// steady solution is linear in z.

int
main(int argc, char** argv)
{
  // Initialize MPI/STK and Kokkos.
  stk::ParallelMachine comm =
    stk::parallel_machine_init(&argc, &argv);

  Kokkos::initialize(argc, argv);

  int result = 0;

  {
    const int myRank =
      stk::parallel_machine_rank(comm);

    // Read the mesh.
    std::string meshFile =
      std::string(MARE_SOURCE_DIR) + "/mesh/3d_tet4_taylor_green_0p4.exo";

    // type(s) of algorithm(s)
    const mare::AlgorithmType intAlgType = mare::INTERIOR;
    const mare::AlgorithmType bcAlgType = mare::WALL;

    // Problem definition.
    const std::vector<std::pair<std::string, double>> walls = {
      {"surface_2", 600.0}};
    const std::string convectionWall = "surface_1";
    const double wallHeatTransferCoeff = 5.0;
    const double wallReferenceTemperature = 300.0;
    const double initialTemperature = 300.0;
    const double initialConductivity = 1.0;
    const double initialDensity = 1.0;
    const double initialSpecificHeat = 2.0;
    const double penaltyFactor = 2.0;

    // Mesh half-width (the mesh's pi, not precise pi).
    const double halfWidth = 3.1415900000000008;

    // Exact steady solution: the same flux is conducted from z = -L to z = L
    // and convected away at z = L.
    const double tBottom = walls[0].second;
    const double exactFlux =
      (tBottom - wallReferenceTemperature)
      / (2.0 * halfWidth / initialConductivity + 1.0 / wallHeatTransferCoeff);
    const double tTop = wallReferenceTemperature + exactFlux / wallHeatTransferCoeff;
    auto exactTemperature = [&](const double z) {
      return 0.5 * (tTop + tBottom) + 0.5 * (tTop - tBottom) * z / halfWidth;
    };

    // The wall flux is consistent, so the linear field is reproduced exactly.
    const double errorTolerance = 1.0e-6;

    // Solver controls.
    const std::string solverType = "GMRES";
    const std::string preconditionerType = "Jacobi";
    const double solverTolerance = 1.0e-12;
    const int maxIterations = 5000;

    // Time stepping.
    const double dt = 1.0;
    const int numSteps = 200;
    const int outputFrequency = 5;

    stk::io::StkMeshIoBroker io(comm);

    // Decompose the serial mesh when run on more than one rank.
    io.property_add(Ioss::Property("DECOMPOSITION_METHOD", "RCB"));

    io.add_mesh_database(
      meshFile,
      stk::io::READ_MESH);

    io.create_input_mesh();

    stk::mesh::MetaData& metaData = io.meta_data();

    // Get the coordinate field supplied by the mesh.
    stk::mesh::Field<double>* coordinates =
      metaData.get_field<double>(
        stk::topology::NODE_RANK,
        "coordinates");

    // Get the wall parts.
    std::vector<stk::mesh::Part*> wallParts;
    for (const auto& wall : walls) {
      stk::mesh::Part* wallPart = metaData.get_part(wall.first);
      if (wallPart == nullptr) {
        if (myRank == 0) {
          std::cerr
            << "ERROR: Could not find part " << wall.first << ".\n";
        }
        result = 1;
      }
      wallParts.push_back(wallPart);
    }

    stk::mesh::Part* convectionPart = metaData.get_part(convectionWall);
    if (convectionPart == nullptr) {
      if (myRank == 0) {
        std::cerr
          << "ERROR: Could not find part " << convectionWall << ".\n";
      }
      result = 1;
    }

    if (coordinates == nullptr) {
      if (myRank == 0) {
        std::cerr
          << "ERROR: Could not find coordinates field.\n";
      }
      result = 1;
    }
    else if (result == 0) {

      // Declare the field that holds each node's row and column in the
      // linear system.
      stk::mesh::Field<int>& localIds =
        metaData.declare_field<int>(
          stk::topology::NODE_RANK,
          "linear_system_local_ids");

      stk::mesh::put_field_on_entire_mesh(
        localIds,
        2);

      // Declare the nodal temperature field with new and old states.
      stk::mesh::Field<double>& temperature =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "temperature",
          2);

      stk::mesh::Field<double>& temperatureN =
        temperature.field_of_state(stk::mesh::StateN);

      stk::mesh::put_field_on_entire_mesh(
        temperature);

      // Declare the nodal temperature increment from the linear solve.
      stk::mesh::Field<double>& tTmp =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "tTmp");

      stk::mesh::put_field_on_entire_mesh(
        tTmp);

      // Declare the nodal thermal conductivity.
      stk::mesh::Field<double>& conductivity =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "thermal_conductivity");

      stk::mesh::put_field_on_entire_mesh(
        conductivity);

      // Declare the nodal density and specific heat.
      stk::mesh::Field<double>& density =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "density");

      stk::mesh::put_field_on_entire_mesh(
        density);

      stk::mesh::Field<double>& specificHeat =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "specific_heat");

      stk::mesh::put_field_on_entire_mesh(
        specificHeat);

      // Declare the wall temperature at each SCS integration point of a face.
      stk::mesh::Field<double>& wallTemperature =
        metaData.declare_field<double>(
          stk::topology::FACE_RANK,
          "wall_temperature");

      constexpr int numWallIp = mare::cvfem::Tri3SCSElement::numScsIp;

      for (stk::mesh::Part* wallPart : wallParts) {
        stk::mesh::put_field_on_mesh(
          wallTemperature,
          *wallPart,
          numWallIp,
          nullptr);
      }

      // Declare the nodal heat transfer coefficient and reference temperature
      // on the convection wall.
      stk::mesh::Field<double>& heatTransferCoeff =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "heat_transfer_coefficient");

      stk::mesh::put_field_on_mesh(
        heatTransferCoeff,
        *convectionPart,
        nullptr);

      stk::mesh::Field<double>& referenceTemperature =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "reference_temperature");

      stk::mesh::put_field_on_mesh(
        referenceTemperature,
        *convectionPart,
        nullptr);

      // Populate the mesh.
      io.populate_bulk_data();

      stk::mesh::BulkData& bulk = io.bulk_data();

      // Coordinates are written on the host by the mesh reader; explicit sync to
      // the device (data<>() would also copy them on first device access).
      coordinates->sync_to_device();

      // Set the initial temperature (both states), the conductivity, the
      // density and the specific heat on the device.
      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        initialTemperature,
        temperature,
        stk::mesh::selectField(temperature));

      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        initialTemperature,
        temperatureN,
        stk::mesh::selectField(temperatureN));

      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        initialConductivity,
        conductivity,
        stk::mesh::selectField(conductivity));

      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        initialDensity,
        density,
        stk::mesh::selectField(density));

      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        initialSpecificHeat,
        specificHeat,
        stk::mesh::selectField(specificHeat));

      // Set each wall's temperature on the execution space (a field has one
      // initial value, so per-part values are filled here).
      for (std::size_t k = 0; k < walls.size(); ++k) {
        stk::mesh::field_fill<stk::ngp::DeviceSpace>(
          walls[k].second,
          wallTemperature,
          stk::mesh::Selector(*wallParts[k]));
      }

      // Set the convection wall's fields on the device.
      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        wallHeatTransferCoeff,
        heatTransferCoeff,
        stk::mesh::Selector(*convectionPart));

      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        wallReferenceTemperature,
        referenceTemperature,
        stk::mesh::Selector(*convectionPart));

      // Select Tet4 elements.
      stk::mesh::Part& tet4Part =
        metaData.get_topology_root_part(
          stk::topology::TETRAHEDRON_4);

      // Create the linear system with a row for each owned and shared node.
      Teuchos::RCP<const Teuchos::Comm<int>> teuchosComm =
        Teuchos::rcp(new Teuchos::MpiComm<int>(comm));

      mare::LinearSystem linsys(
        bulk,
        localIds,
        teuchosComm);

      linsys.register_nodes(
        stk::mesh::selectField(localIds));

      // Assemble the time term, the interior conduction, the wall temperature
      // and the convection.
      mare::SolverAlgDriver driver(
        bulk,
        linsys);

      driver.add_algorithm<mare::AssembleDiffusionScsElemAlg>(
        intAlgType,
        &tet4Part,
        *coordinates,
        temperature,
        conductivity);

      // A different class on the same part: a separate algorithm.
      driver.add_algorithm<mare::AssembleHeatCondTimeScvElemAlg>(
        intAlgType,
        &tet4Part,
        *coordinates,
        density,
        specificHeat,
        temperature,
        dt,
        false);

      // add the sideblocks of all of the wall parts
      for (stk::mesh::Part* wallPart : wallParts) {
        for (stk::mesh::Part* sideBlock : wallPart->subsets()) {
          // the first sideblock of a face:element pair builds its wall
          // algorithm, the rest add their part
          driver.add_algorithm<mare::AssembleDiffusionScsPenaltyWallAlg>(
            bcAlgType,
            sideBlock,
            *coordinates,
            temperature,
            wallTemperature,
            conductivity,
            penaltyFactor);
        }
      }

      // Convection needs the face only.
      for (stk::mesh::Part* sideBlock : convectionPart->subsets()) {
        driver.add_algorithm<mare::AssembleConvectionScsWallAlg>(
          bcAlgType,
          sideBlock,
          *coordinates,
          temperature,
          heatTransferCoeff,
          referenceTemperature);
      }

      // Graph build on the host, timed against one device assembly.
      const auto buildStart = std::chrono::steady_clock::now();
      driver.initialize_connectivity();
      const auto buildEnd = std::chrono::steady_clock::now();

      double maxTimes[2] = {0.0, 0.0};

      // Exodus database, written at time zero and every outputFrequency steps.
      const std::string outputFile =
        "heat_conduction_solve.exo";

      const size_t outputFileIndex =
        io.create_output_mesh(outputFile,
                              stk::io::WRITE_RESULTS);

      const std::vector<stk::mesh::Field<double>*> outputFields = {
        &temperature,
        &density,
        &specificHeat,
        &heatTransferCoeff,
        &referenceTemperature};

      for (stk::mesh::Field<double>* field : outputFields) {
        io.add_field(outputFileIndex,
                     *field);
      }

      io.write_output_mesh(outputFileIndex);

      auto writeOutput = [&](const double outputTime) {
        // The output fields were last written on the device; explicit sync to
        // the host for output.
        for (stk::mesh::Field<double>* field : outputFields) {
          field->sync_to_host();
        }

        io.begin_output_step(outputFileIndex,
                             outputTime);

        io.write_defined_output_fields(outputFileIndex);

        io.end_output_step(outputFileIndex);
      };

      // Solve for the temperature increment, starting from zero, each step.
      mare::LinearSystem::MultiVector x(
        linsys.owned_map(),
        1);

      bool converged = true;
      int numIterations = 0;
      int totalIterations = 0;
      double maxRelativeResidual = 0.0;
      double residualReduction = 0.0;
      double initialResidual = 0.0;

      double time = 0.0;

      // Initial condition.
      writeOutput(time);

      for (int step = 1; step <= numSteps; ++step) {

        time += dt;

        // Assemble the residual at the current temperature.
        driver.execute();

        if (step == 1) {
          Kokkos::fence();
          const auto assemblyEnd = std::chrono::steady_clock::now();
          const double localTimes[2] = {
            std::chrono::duration<double>(buildEnd - buildStart).count(),
            std::chrono::duration<double>(assemblyEnd - buildEnd).count()};
          stk::all_reduce_max(comm, localTimes, maxTimes, 2);
        }

        Teuchos::Array<double> stepResidualNorm(1);
        linsys.rhs()->norm2(stepResidualNorm());

        if (step == 1) {
          initialResidual = stepResidualNorm[0];
        }

        x.putScalar(0.0);

        converged =
          linsys.solve(
            x,
            solverType,
            preconditionerType,
            solverTolerance,
            maxIterations,
            numIterations)
          && converged;

        totalIterations += numIterations;

        // Progress on rank 0: step, time, iterations, step residual.
        if (myRank == 0) {
          std::cout << std::setprecision(4) << std::scientific
                    << "step " << std::setw(4) << step
                    << "  time " << time
                    << "  its " << std::setw(4) << numIterations
                    << "  |R| " << stepResidualNorm[0] << std::endl;
        }

        // Residual of the linear solve, relative to its right-hand side.
        {
          mare::LinearSystem::MultiVector residual(
            linsys.owned_map(),
            1);

          linsys.matrix()->apply(x, residual);

          residual.update(1.0, *linsys.rhs(), -1.0);

          Teuchos::Array<double> residualNorm(1);
          residual.norm2(residualNorm());

          maxRelativeResidual =
            std::max(maxRelativeResidual,
                     residualNorm[0] / stepResidualNorm[0]);
        }

        // Copy the increment to tTmp and update T += tTmp on the execution
        // space.
        linsys.copy_tpetra_to_stk(x, tTmp);

        stk::mesh::field_axpy<stk::ngp::DeviceSpace>(
          1.0,
          tTmp,
          temperature,
          stk::mesh::selectField(temperature));

        // Last step: reassemble; the residual at the updated temperature,
        // relative to the first step's, should vanish.
        if (step == numSteps) {
          driver.execute();

          Teuchos::Array<double> finalResidualNorm(1);
          linsys.rhs()->norm2(finalResidualNorm());

          residualReduction = finalResidualNorm[0] / initialResidual;
        }

        if (step % outputFrequency == 0) {
          writeOutput(time);
        }

        // Old state for the next step: Told = T on the device.
        stk::mesh::field_copy<stk::ngp::DeviceSpace>(
          temperature,
          temperatureN,
          stk::mesh::selectField(temperature),
          stk::ngp::ExecSpace());
      }

      // Temperature was last written on the device; explicit sync to the host
      // for the error check.
      temperature.sync_to_host();

      // Largest difference from the exact solution over owned and shared
      // nodes, read on the host.
      double localError = 0.0;
      {
        auto coordinatesData = coordinates->data<stk::mesh::ReadOnly, stk::ngp::HostSpace>();
        auto temperatureData = temperature.data<stk::mesh::ReadOnly, stk::ngp::HostSpace>();

        const stk::mesh::BucketVector& buckets =
          bulk.get_buckets(
            stk::topology::NODE_RANK,
            (metaData.locally_owned_part() | metaData.globally_shared_part())
            & stk::mesh::selectField(localIds));

        for (stk::mesh::Bucket* bucket : buckets) {
          for (size_t i = 0; i < bucket->size(); ++i) {
            stk::mesh::Entity node = (*bucket)[i];
            const double t =
              temperatureData.entity_values(node)(stk::mesh::ComponentIdx(0));
            const double z =
              coordinatesData.entity_values(node)(stk::mesh::ComponentIdx(2));
            localError =
              std::max(localError, std::abs(t - exactTemperature(z)));
          }
        }
      }

      double maxError = 0.0;
      stk::all_reduce_max(comm, &localError, &maxError, 1);

      if (myRank == 0) {
        std::cout << std::setprecision(6) << std::scientific;
        std::cout << "steps:             " << numSteps << "\n";
        std::cout << "converged:         " << converged << "\n";
        std::cout << "iterations:        " << totalIterations
                  << " (last step " << numIterations << ")\n";
        std::cout << "max |T - Texact|:  " << maxError << "\n";
        std::cout << "linear residual:   " << maxRelativeResidual << "\n";
        std::cout << "initial |R|:       " << initialResidual << "\n";
        std::cout << "|R(T)| / |R0|:     " << residualReduction << "\n";
        std::cout << "graph build (s):   " << maxTimes[0] << "\n";
        std::cout << "assembly (s):      " << maxTimes[1] << "\n";
      }

      if (!converged || maxError > errorTolerance || maxRelativeResidual > 1.0e-8
          || residualReduction > 1.0e-8) {
        result = 1;
      }
    }

    if (myRank == 0) {
      std::cout << (result == 0 ? "PASS" : "FAIL") << std::endl;
    }
  }

  Kokkos::finalize();
  stk::parallel_machine_finalize();

  return result;
}
