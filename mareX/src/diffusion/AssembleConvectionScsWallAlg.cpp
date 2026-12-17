/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "diffusion/AssembleConvectionScsWallAlg.h"

#include "linear_system/LinearSystem.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/GetNgpMesh.hpp>
#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{
namespace{

using ExecSpace = stk::ngp::ExecSpace;
using DeviceSpace = stk::ngp::DeviceSpace;

using TeamPolicy = stk::ngp::TeamPolicy<ExecSpace>;
using TeamHandle = typename TeamPolicy::member_type;

template <typename FaceElement>
KOKKOS_FUNCTION
void assemble_face_convection(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& temperatureData,
  const auto& heatTransferCoeffData,
  const auto& referenceTemperatureData,
  const auto& linsys,
  const unsigned bucketId)
{
  constexpr int nodesPerFace = FaceElement::nodesPerElement;
  constexpr int numFaceIp = FaceElement::numScsIp;
  constexpr int spatialDim = FaceElement::spatialDim;

  // Number of faces in this face-rank bucket.
  const stk::mesh::EntityIdx numFaces =
    ngpMesh.get_bucket(stk::topology::FACE_RANK, bucketId).size();

  // Per-thread scratch, reused for every face this thread processes.
  const std::size_t coordinatesBytes =
    FaceElement::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    FaceElement::area_vec_scratch_size();

  const std::size_t shapeFcnBytes =
    FaceElement::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        areaVecBytes +
        shapeFcnBytes));

  typename FaceElement::CoordinatesView coordinates(
    ptr,
    nodesPerFace,
    spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename FaceElement::AreaVecView areaVec(
    ptr,
    numFaceIp,
    spatialDim);

  ptr += areaVecBytes / sizeof(double);

  typename FaceElement::ShapeFcnView shapeFcn(
    ptr,
    numFaceIp,
    nodesPerFace);

  // The face shape functions at the integration points do not depend on the
  // face, so they are filled once per thread.
  FaceElement::shape_fcn(shapeFcn);

  Kokkos::parallel_for(
    Kokkos::TeamThreadRange(team, 0_entity, numFaces),
    [&](const stk::mesh::EntityIdx face)
    {
      // Get the face's connected nodes.
      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh
          .get_bucket(
            stk::topology::FACE_RANK,
            bucketId)
          .get_nodes(
            static_cast<int>(face));

      // Gather face coordinates, temperature, heat transfer coefficient and
      // reference temperature.
      double nodalTemperature[nodesPerFace];
      double nodalHeatTransferCoeff[nodesPerFace];
      double nodalReferenceTemperature[nodesPerFace];

      for (int node = 0; node < nodesPerFace; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (int dim = 0; dim < spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }

        nodalTemperature[node] =
          temperatureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalHeatTransferCoeff[node] =
          heatTransferCoeffData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalReferenceTemperature[node] =
          referenceTemperatureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute face geometry.
      FaceElement::determinant(coordinates,
                               areaVec);

      // Face matrix and residual at the current temperature.
      double lhs[nodesPerFace * nodesPerFace] = {};
      double rhs[nodesPerFace] = {};

      for (int ip = 0; ip < numFaceIp; ++ip) {

        // Node that owns this integration point.
        const int nearestNode = FaceElement::ip_node(ip);

        double aMag = 0.0;
        for (int dim = 0; dim < spatialDim; ++dim) {
          aMag += areaVec(ip, dim) * areaVec(ip, dim);
        }
        aMag = Kokkos::sqrt(aMag);

        // Interpolate to the integration point.
        double temperatureBip = 0.0;
        double heatTransferCoeffBip = 0.0;
        double referenceTemperatureBip = 0.0;
        for (int ic = 0; ic < nodesPerFace; ++ic) {
          const double r = shapeFcn(ip, ic);
          temperatureBip += r * nodalTemperature[ic];
          heatTransferCoeffBip += r * nodalHeatTransferCoeff[ic];
          referenceTemperatureBip += r * nodalReferenceTemperature[ic];
        }

        // h |A|
        const double hArea = heatTransferCoeffBip * aMag;

        for (int ic = 0; ic < nodesPerFace; ++ic) {
          lhs[nearestNode * nodesPerFace + ic] += hArea * shapeFcn(ip, ic);
        }

        rhs[nearestNode] -= hArea * (temperatureBip - referenceTemperatureBip);
      }

      // Add the face contribution into the linear system.
      linsys.template sum_into<nodesPerFace>(nodes, lhs, rhs);
    });
}

} // namespace

AssembleConvectionScsWallAlg::
AssembleConvectionScsWallAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& temperature,
  stk::mesh::Field<double>& heatTransferCoeff,
  stk::mesh::Field<double>& referenceTemperature)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    temperature_(temperature),
    heatTransferCoeff_(heatTransferCoeff),
    referenceTemperature_(referenceTemperature)
{
  // nothing to do
}

void
AssembleConvectionScsWallAlg::initialize_connectivity()
{
  linsys_.build_face_to_node_graph(partVec_);
}

void
AssembleConvectionScsWallAlg::execute()
{
  dispatch_face();
}

template <typename Traits>
void
AssembleConvectionScsWallAlg::execute_face(
  const stk::mesh::Selector& selector)
{
  using FaceElement = typename Traits::Scs;

  // Update the NGP mesh.
  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  auto coordinatesData =
    coordinates_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto temperatureData =
    temperature_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto heatTransferCoeffData =
    heatTransferCoeff_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto referenceTemperatureData =
    referenceTemperature_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  // Get the face bucket IDs of the selected faces.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::FACE_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    FaceElement::coordinates_scratch_size()
    + FaceElement::area_vec_scratch_size()
    + FaceElement::shape_fcn_scratch_size();

  // One team corresponds to one bucket.
  Kokkos::parallel_for(
    TeamPolicy(
      numBuckets,
      Kokkos::AUTO)
      .set_scratch_size(
        0,
        Kokkos::PerThread(scratchBytes)),

    KOKKOS_LAMBDA(
      const TeamHandle& team) {
      const unsigned bucketId =
        bucketIds.get<ExecSpace>(
          team.league_rank());

      assemble_face_convection<FaceElement>(
        team,
        ngpMesh,
        coordinatesData,
        temperatureData,
        heatTransferCoeffData,
        referenceTemperatureData,
        linsysHandle,
        bucketId);
    });
}

} // namespace mare
