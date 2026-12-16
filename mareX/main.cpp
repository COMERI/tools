/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "gradient/ComputeNodalGradScalarScvElemAlg.h"
#include "gradient/ComputeNodalGradScalarScsElemAlg.h"
#include "gradient/ComputeNodalGradScalarScsBoundaryAlg.h"
#include "gradient/ComputeNodalVolumeScvElemAlg.h"
#include "gradient/ComputeNodalVolumeDriver.h"
#include "gradient/ComputeNodalGradScalarDriver.h"

#include <Kokkos_Core.hpp>

#include <stk_io/StkMeshIoBroker.hpp>

#include <Ioss_Property.h>

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <stk_mesh/base/CoordinateSystems.hpp>

#include <stk_mesh/base/GetNgpField.hpp>
#include <stk_mesh/base/GetNgpMesh.hpp>
#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpFieldBLAS.hpp>

#include <stk_util/parallel/Parallel.hpp>

#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <string>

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

    // Mesh filename.
    if (argc != 3) {

      if (myRank == 0) {
        std::cerr
          << "Usage: " << argv[0]
          << " mesh.exo"
          << " scvInt:true/false" << std::endl;
      }

      result = 1;
    }
    else {

      // extract parameters
      const std::string meshFile = argv[1];

      // gradT_scv is either Int dT/dxj dV (true) or Int dT/dxj / Int dV (false)
      if ( std::string(argv[2]) != "true" && std::string(argv[2]) != "false" ) {
        if (myRank == 0) {
          std::cerr << "Usage is mesh (myMesh.exo) and true/false (for SCV gradT Integration)" << std::endl;
        }
      }
      const bool computeScvVolumeIntegral = (std::string(argv[2]) == "true");

      // Create the STK mesh.
      stk::io::StkMeshIoBroker io(comm);

      // Decompose the serial mesh when run on more than one rank.
      io.property_add(Ioss::Property("DECOMPOSITION_METHOD", "RCB"));

      io.add_mesh_database(
        meshFile,
        stk::io::READ_MESH);

      // Read mesh metadata, but do not populate bulk data yet.
      io.create_input_mesh();

      stk::mesh::MetaData& metaData = io.meta_data();

      // Get the coordinate field supplied by the mesh.
      stk::mesh::Field<double>* coordinates =
        metaData.get_field<double>(
          stk::topology::NODE_RANK,
          "coordinates");

      if (coordinates == nullptr) {

        if (myRank == 0) {
          std::cerr
            << "ERROR: Could not find coordinates field.\n";
        }

        result = 1;
      }
      else {

        // Declare the nodal temperature field.
        stk::mesh::Field<double>& temperature =
          metaData.declare_field<double>(
            stk::topology::NODE_RANK,
            "temperature");

        stk::mesh::put_field_on_entire_mesh(
          temperature);

        // Declare the nodal temperature-gradient field.
        stk::mesh::Field<double>& gradTemperature =
          metaData.declare_field<double>(
            stk::topology::NODE_RANK,
            "scv_grad_temperature");

        // ... and put it on the mesh
        stk::mesh::put_field_on_entire_mesh(
          gradTemperature,
          metaData.spatial_dimension());

        // Declare the nodal temperature-gradient field.
        stk::mesh::Field<double>& gradTemperatureScs =
          metaData.declare_field<double>(
            stk::topology::NODE_RANK,
            "scs_grad_temperature");

        // ... and put it on the mesh
        stk::mesh::put_field_on_entire_mesh(
          gradTemperatureScs,
          metaData.spatial_dimension());

        // Declare the nodal dual-nodal-volume field.
        stk::mesh::Field<double>& dualNodalVolume =
          metaData.declare_field<double>(
            stk::topology::NODE_RANK,
            "dual_nodal_volume");

        // ... and put it on the mesh
        stk::mesh::put_field_on_entire_mesh(
          dualNodalVolume);

        // Declare the nodal fake unity field (manages gradT_scv volume integration).
        stk::mesh::Field<double>& unityField =
          metaData.declare_field<double>(
            stk::topology::NODE_RANK,
            "unity_field");

        // ... and put it on the mesh
        stk::mesh::put_field_on_entire_mesh(
          unityField);

        // Populate the mesh.
        io.populate_bulk_data();
        stk::mesh::BulkData& bulk = io.bulk_data();

        // Coordinates are written on the host by the mesh reader; explicit sync to
        // the device (data<>() would also copy them on first device access).
        coordinates->sync_to_device();

        // Set the unity field on the device.
        stk::mesh::field_fill<stk::ngp::DeviceSpace>(
          1.0,
          unityField,
          stk::mesh::selectField(unityField));

        // extract ngpMesh
        stk::mesh::NgpMesh& ngpMesh = stk::mesh::get_updated_ngp_mesh(bulk);

        // extract nDim
        const unsigned nDim = metaData.spatial_dimension();

        // extract fields
        auto coordinatesData =
          coordinates->data<stk::mesh::ReadOnly,
                            stk::ngp::DeviceSpace>();

        auto temperatureData =
          temperature.data<stk::mesh::OverwriteAll,
                           stk::ngp::DeviceSpace>();

        // Define the linear temperature field:
        //   T(x,y,z) = T0 + ax*x + ay*y + az*z
        //
        // Exact gradient:
        //   grad(T) = (ax, ay, az)
        //
        const double T0 = 100.0;
        const double ax[3] = {2.0, 3.0, 4.0};

        // Set temperature at the nodes.
        stk::mesh::Selector nodeSelector =
          metaData.universal_part()
          & stk::mesh::selectField(temperature);

        // Initialize temperature using the NGP device-side interface.
        stk::mesh::for_each_entity_run(ngpMesh,
                                       stk::topology::NODE_RANK,
                                       nodeSelector,
                                       KOKKOS_LAMBDA(const stk::mesh::FastMeshIndex& node)
        {
          auto coords = coordinatesData.entity_values(node);
          auto temp = temperatureData.entity_values(node);

          double sum = T0;
          for (unsigned int dim = 0; dim < nDim; ++dim) {
            sum += ax[dim] * coords(stk::mesh::ComponentIdx(dim));
          }

          temp(0_comp) = sum;
        });

        //==============================================================
        // Two types of Algorithm: Interior and boundary (wall)
        //==============================================================

        const mare::AlgorithmType intAlgType = mare::INTERIOR;
        const mare::AlgorithmType bcAlgType = mare::WALL;

        //==============================================================
        // Interior Algorithms operates on Tet4 elements; boundary Tri3
        //==============================================================

        stk::mesh::Part* interiorPart = metaData.get_part("block_1");

        // Calculate dual nodal volumes.
        mare::ComputeNodalVolumeDriver dnvDriver(
          bulk,
          dualNodalVolume);

        dnvDriver.add_algorithm<mare::ComputeNodalVolumeScvElemAlg>(
          intAlgType,
          interiorPart,
          *coordinates,
          dualNodalVolume);

        dnvDriver.execute();

        // Calculate the nodal gradient (SCV). We can also integrate this over the volume
        mare::ComputeNodalGradScalarDriver gradDriver(
          bulk,
          gradTemperature);

        gradDriver.add_algorithm<mare::ComputeNodalGradScalarScvElemAlg>(
          intAlgType,
          interiorPart,
          *coordinates,
          computeScvVolumeIntegral ? unityField : dualNodalVolume,
          temperature,
          gradTemperature);

        gradDriver.execute();

        // Calculate the nodal gradient (SCS) from the interior elements and the
        // boundary faces.
        mare::ComputeNodalGradScalarDriver gradScsDriver(
          bulk,
          gradTemperatureScs);

        gradScsDriver.add_algorithm<mare::ComputeNodalGradScalarScsElemAlg>(
          intAlgType,
          interiorPart,
          *coordinates,
          dualNodalVolume,
          temperature,
          gradTemperatureScs);

        // add all of the wall parts
        for (const std::string& name : {"surface_1", "surface_2", "surface_3", "surface_4", "surface_5", "surface_6"}) {
          stk::mesh::Part* boundaryPart = metaData.get_part(name);

          // proceed: the first surface builds the wall algorithm, the rest add their part
          gradScsDriver.add_algorithm<mare::ComputeNodalGradScalarScsBoundaryAlg>(
            bcAlgType,
            boundaryPart,
            *coordinates,
            dualNodalVolume,
            temperature,
            gradTemperatureScs);
        }

        gradScsDriver.execute();

        //=============================================
        // Sync all modified fields to prepare for output
        //=============================================

        temperature.sync_to_host();
        dualNodalVolume.sync_to_host();
        gradTemperature.sync_to_host();
        gradTemperatureScs.sync_to_host();
        unityField.sync_to_host();

        // Write the results to an Exodus database.
        const std::string outputFile =
          "cvfem_dnv_gradt_test.exo";

        const size_t outputFileIndex =
          io.create_output_mesh(outputFile,
                                stk::io::WRITE_RESULTS);

        // Output fields.
        io.add_field(outputFileIndex,
                     dualNodalVolume);

        io.add_field(outputFileIndex,
                     unityField);

        io.add_field(outputFileIndex,
                     temperature);

        io.add_field(outputFileIndex,
                     gradTemperature);

        io.add_field(outputFileIndex,
                     gradTemperatureScs);

        // Write the mesh and the initial field definitions.
        io.write_output_mesh(outputFileIndex);

        // Write one transient result step.
        io.begin_output_step(outputFileIndex,
                             0.0);

        io.write_defined_output_fields(outputFileIndex);

        io.end_output_step(outputFileIndex);

        //=============================================
        // Check the result using a traditional host-side
        // bucket iteration. Why? It is a simple diagnostic
        // operation and does not benefit materially from
        // device-side execution.
        //=============================================

        double maxError[2] ={};
        unsigned long numNodes = 0;

        // Locally owned nodes only: each node is checked once across ranks, and
        // ghosted (aura) nodes, which hold no gradient, are excluded.
        stk::mesh::Selector checkSelector =
          metaData.locally_owned_part()
          & stk::mesh::selectField(gradTemperature);

        const stk::mesh::BucketVector& checkBuckets =
          bulk.get_buckets(stk::topology::NODE_RANK,
                           checkSelector);

        auto gradTemperatureData =
          gradTemperature.data<stk::mesh::ReadOnly,
                               stk::ngp::HostSpace>();

        // deal with possible volume scaling
        auto dualNodalVolumeData =
          dualNodalVolume.data<stk::mesh::ReadOnly,
                               stk::ngp::HostSpace>();

        auto unityFieldData =
          unityField.data<stk::mesh::ReadOnly,
                          stk::ngp::HostSpace>();

        auto gradTemperatureScsData =
          gradTemperatureScs.data<stk::mesh::ReadOnly,
                                  stk::ngp::HostSpace>();

        for (stk::mesh::Bucket* bucket : checkBuckets) {

          for (size_t i = 0; i < bucket->size(); ++i) {

            stk::mesh::Entity node = (*bucket)[i];

            auto gradSCV = gradTemperatureData.entity_values(node);
            auto gradSCS = gradTemperatureScsData.entity_values(node);

            // deal with possible scaling.
            auto dnvScaling = computeScvVolumeIntegral
              ? dualNodalVolumeData.entity_values(node)
              : unityFieldData.entity_values(node);
            const double dnvScale = dnvScaling(0_comp);

            double error[2] ={};
            for (unsigned int dim = 0; dim < nDim; ++dim) {
              error[0] = std::max(error[0],
                                  std::abs(gradSCV(stk::mesh::ComponentIdx(dim)) - ax[dim]*dnvScale));
              error[1] = std::max(error[1],
                                  std::abs(gradSCS(stk::mesh::ComponentIdx(dim)) - ax[dim]));
            }

            maxError[0] = std::max(maxError[0], error[0]);
            maxError[1] = std::max(maxError[1], error[1]);
            ++numNodes;
          }
        }

        // Reduce the error across MPI ranks.
        double globalMaxError[2] = {};
        stk::all_reduce_max(comm,
                            &maxError[0],
                            &globalMaxError[0],
                            2);

        unsigned long globalNumNodes = 0;
        stk::all_reduce_sum(comm,
                            &numNodes,
                            &globalNumNodes,
                            1);

        // Report the result.
        if (myRank == 0) {

          std::cout
            << "\n"
            << "CVFEM nodal temperature-gradient SCV/SCS test\n"
            << "---------------------------------------------\n"
            << "Temperature:\n"
            << "  T = "
            << T0
            << " + "
            << ax[0] << " x + "
            << ax[1] << " y + "
            << ax[2] << " z\n\n";

          std::cout
            << "Expected gradient:\n"
            << "  ("
            << ax[0] << ", "
            << ax[1] << ", "
            << ax[2] << ")\n\n";

          std::cout
            << "Nodes checked: "
            << globalNumNodes
            << "\n";

          std::cout
            << std::setprecision(12)
            << "Maximum error SCV/SCS: "
            << globalMaxError[0]
            << "/"
            << globalMaxError[1]
            << "\n\n";

          std::cout
            << "Wrote results to: "
            << outputFile
            << "\n";
        }
      }
    }
  }

  // Finalize Kokkos and MPI/STK.
  Kokkos::finalize();

  stk::parallel_machine_finalize();

  return result;
}
