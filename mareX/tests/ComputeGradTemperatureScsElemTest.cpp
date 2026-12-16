/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "gradient/ComputeNodalVolumeScvElemAlg.h"
#include "gradient/ComputeNodalGradScalarScsElemAlg.h"
#include "gradient/ComputeNodalGradScalarScsBoundaryAlg.h"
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

#include <stk_util/parallel/Parallel.hpp>

#include <iostream>
#include <iomanip>
#include <cmath>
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

    // Read the mesh.
    std::string meshFile =
      std::string(MARE_SOURCE_DIR) + "/mesh/3d_tet4_taylor_green_0p4.exo";

    // type(s) of algorithm(s)
    const mare::AlgorithmType intAlgType = mare::INTERIOR;
    const mare::AlgorithmType bcAlgType = mare::WALL;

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

    if (coordinates == nullptr) {
      if (myRank == 0) {
        std::cerr
          << "ERROR: Could not find coordinates field.\n";
      }
      result = 1;
    }
    else {

      // Declare the nodal dual-volume field; place it on the mesh
      stk::mesh::Field<double>& dualNodalVolume =
        metaData.declare_field<double>(
          stk::topology::NODE_RANK,
          "dual_nodal_volume");

      stk::mesh::put_field_on_entire_mesh(
        dualNodalVolume);

      // Declare the nodal temperature field; place it on the mesh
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
          "scs_grad_temperature");

      stk::mesh::put_field_on_entire_mesh(
        gradTemperature,
        metaData.spatial_dimension());

      // Populate the mesh.
      io.populate_bulk_data();

      stk::mesh::BulkData& bulk = io.bulk_data();

      // Coordinates are written on the host by the mesh reader; explicit sync to
      // the device (data<>() would also copy them on first device access).
      coordinates->sync_to_device();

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

      // Select Tet4 elements.
      stk::mesh::Part& tet4Part =
        metaData.get_topology_root_part(
          stk::topology::TETRAHEDRON_4);

      // Selectr Tri3 elements
      stk::mesh::Part& tri3Part =
        metaData.get_topology_root_part(
          stk::topology::TRI_3);

      // Calculate dual nodal volumes.
      mare::ComputeNodalVolumeDriver dnvDriver(
        bulk,
        dualNodalVolume);

      dnvDriver.add_algorithm<mare::ComputeNodalVolumeScvElemAlg>(
        intAlgType,
        &tet4Part,
        *coordinates,
        dualNodalVolume);

      dnvDriver.execute();

      // Calculate the nodal gradient from the interior elements and the
      // boundary faces.
      mare::ComputeNodalGradScalarDriver gradDriver(
        bulk,
        gradTemperature);

      gradDriver.add_algorithm<mare::ComputeNodalGradScalarScsElemAlg>(
        intAlgType,
        &tet4Part,
        *coordinates,
        dualNodalVolume,
        temperature,
        gradTemperature);

      gradDriver.add_algorithm<mare::ComputeNodalGradScalarScsBoundaryAlg>(
        bcAlgType,
        &tri3Part,
        *coordinates,
        dualNodalVolume,
        temperature,
        gradTemperature);

      gradDriver.execute();

      // Synchronize before host-side inspection.
      gradTemperature.sync_to_host();

      //=============================================
      // Check the result using a traditional host-side
      // bucket iteration. Why? It is a simple diagnostic
      // operation and does not benefit materially from
      // device-side execution.
      //=============================================

      stk::mesh::Selector checkSelector =
        metaData.locally_owned_part()
        & stk::mesh::selectField(temperature);

      const stk::mesh::BucketVector& checkBuckets =
        bulk.get_buckets(stk::topology::NODE_RANK,
                         checkSelector);

      auto gradTemperatureData =
        gradTemperature.data<stk::mesh::ReadOnly,
                             stk::ngp::HostSpace>();

      double l_error = 0.0;

      for (stk::mesh::Bucket* bucket : checkBuckets) {

        for (size_t i = 0; i < bucket->size(); ++i) {

          stk::mesh::Entity node = (*bucket)[i];

          auto grad = gradTemperatureData.entity_values(node);

          double error = 0.0;
          for (unsigned int dim = 0; dim < nDim; ++dim) {
            error = std::max(error,
                             std::abs(grad(stk::mesh::ComponentIdx(dim)) - ax[dim]));
          }

          l_error = std::max(l_error, error);
        }
      }

      // Reduce the error across MPI ranks.
      double g_error = 0.0;
      stk::all_reduce_max(comm,
                          &l_error,
                          &g_error,
                          1);

      // Compare against the analytical reference.
      const double tolerance = 1.0e-10;

      const bool passed = g_error <= tolerance;

      if (myRank == 0) {
        std::cout << std::setprecision(12)
                  << "\nGradTempSCS unit test\n"
                  << "-----------------------\n"
                  << "Absolute error:  " << g_error << "\n"
                  << "Tolerance:       " << tolerance << "\n"
                  << "Result:          "
                  << (passed ? "PASS" : "FAIL") << "\n";
      }

      if (!passed) {
        result = 1;
      }
    }
  }

  // Finalize Kokkos and MPI/STK.
  Kokkos::finalize();

  stk::parallel_machine_finalize();

  return result;
}
