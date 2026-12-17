/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "diffusion/AssembleDiffusionScsPenaltyWallAlg.h"

#include "linear_system/LinearSystem.h"

#include <Kokkos_Core.hpp>


#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/GetNgpMesh.hpp>

namespace mare{
namespace{

using ExecSpace = stk::ngp::ExecSpace;
using DeviceSpace = stk::ngp::DeviceSpace;

using TeamPolicy = stk::ngp::TeamPolicy<ExecSpace>;
using TeamHandle = typename TeamPolicy::member_type;

template <typename FaceElement, typename Element>
KOKKOS_FUNCTION
void assemble_face_flux(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& temperatureData,
  const auto& wallTemperatureData,
  const auto& conductivityData,
  const auto& linsys,
  const double penaltyFactor,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nodesPerFace = FaceElement::nodesPerElement;
  constexpr int numFaceIp = FaceElement::numScsIp;
  constexpr int spatialDim = Element::spatialDim;

  // Number of faces in this face-rank bucket.
  const stk::mesh::EntityIdx numFaces =
    ngpMesh.get_bucket(stk::topology::FACE_RANK, bucketId).size();

  // Per-thread scratch, reused for every face this thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t faceDndxBytes =
    Element::template face_dndx_scratch_size<FaceElement>();

  const std::size_t faceCoordinatesBytes =
    FaceElement::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    FaceElement::area_vec_scratch_size();

  const std::size_t shapeFcnBytes =
    FaceElement::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        faceDndxBytes +
        faceCoordinatesBytes +
        areaVecBytes +
        shapeFcnBytes));

  typename Element::CoordinatesView coordinates(
    ptr,
    nodesPerElement,
    spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::DndxView dndx(
    ptr,
    numFaceIp,
    nodesPerElement,
    spatialDim);

  ptr += faceDndxBytes / sizeof(double);

  typename FaceElement::CoordinatesView faceCoordinates(
    ptr,
    nodesPerFace,
    spatialDim);

  ptr += faceCoordinatesBytes / sizeof(double);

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
      const stk::mesh::FastMeshIndex faceIndex{
        bucketId,
        static_cast<unsigned>(face)};

      // The boundary face's element and the face's ordinal in it.
      const stk::mesh::Entity elem =
        ngpMesh.get_elements(stk::topology::FACE_RANK, faceIndex)[0];

      const int faceOrdinal =
        ngpMesh.get_element_ordinals(stk::topology::FACE_RANK, faceIndex)[0];

      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh.get_nodes(
          stk::topology::ELEM_RANK,
          ngpMesh.fast_mesh_index(elem));

      // Gather element coordinates and temperature.
      double nodalTemperature[nodesPerElement];

      for (int node = 0; node < nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (int dim = 0; dim < spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }

        nodalTemperature[node] =
          temperatureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Face coordinates and conductivity in side order, so the area vector
      // points outward.
      double faceConductivity[nodesPerFace];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        for (int dim = 0; dim < spatialDim; ++dim) {
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
        }
        faceConductivity[faceNode] =
          conductivityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Face geometry and element gradients at the face integration points.
      FaceElement::determinant(faceCoordinates,
                               areaVec);

      Element::template face_grad_op<FaceElement>(faceOrdinal,
                                                  coordinates,
                                                  dndx);

      // Wall temperature at each integration point of this face.
      auto wallTemperature =
        wallTemperatureData.entity_values(faceIndex);

      double lhs[nodesPerElement * nodesPerElement] = {};
      double rhs[nodesPerElement] = {};

      for (int ip = 0; ip < numFaceIp; ++ip) {

        const int nearestNode =
          Element::template face_ip_node<FaceElement>(faceOrdinal, ip);

        double aMag = 0.0;
        for (int dim = 0; dim < spatialDim; ++dim) {
          aMag += areaVec(ip, dim) * areaVec(ip, dim);
        }
        aMag = Kokkos::sqrt(aMag);

        // 1/L = sum_faceNodes dN/dx_j A_j / |A|
        double inverseLength = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          for (int dim = 0; dim < spatialDim; ++dim) {
            inverseLength += dndx(ip, node, dim) * areaVec(ip, dim);
          }
        }
        inverseLength /= aMag;

        // Conductivity and temperature at the integration point.
        double conductivity = 0.0;
        double temperatureBip = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          conductivity += shapeFcn(ip, faceNode) * faceConductivity[faceNode];
          temperatureBip += shapeFcn(ip, faceNode) * nodalTemperature[node];
        }

        // lambda |A|
        const double penalty =
          penaltyFactor * conductivity * inverseLength * aMag;

        // intFlux = -k dT/dx_j A_j + lambda (T_bip - Tspec_bip) |A|
        double intFlux =
          penalty
          * (temperatureBip - wallTemperature(stk::mesh::ComponentIdx(ip)));

        for (int node = 0; node < nodesPerElement; ++node) {
          double dndxDotArea = 0.0;
          for (int dim = 0; dim < spatialDim; ++dim) {
            dndxDotArea += dndx(ip, node, dim) * areaVec(ip, dim);
          }
          intFlux -= conductivity * dndxDotArea * nodalTemperature[node];

          // element-based gradient
          lhs[nearestNode * nodesPerElement + node] -=
            conductivity * dndxDotArea;
        }

        // face-based penalty
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          lhs[nearestNode * nodesPerElement + node] +=
            penalty * shapeFcn(ip, faceNode);
        }

        // residual
        rhs[nearestNode] -= intFlux;
      }

      // Add the face contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleDiffusionScsPenaltyWallAlg::
AssembleDiffusionScsPenaltyWallAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& temperature,
  stk::mesh::Field<double>& wallTemperature,
  stk::mesh::Field<double>& conductivity,
  const double penaltyFactor)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    temperature_(temperature),
    wallTemperature_(wallTemperature),
    conductivity_(conductivity),
    penaltyFactor_(penaltyFactor)
{
  // nothing to do
}

void
AssembleDiffusionScsPenaltyWallAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleDiffusionScsPenaltyWallAlg::execute()
{
  dispatch_face_element();
}


template <typename FaceTraits, typename ElemTraits>
void
AssembleDiffusionScsPenaltyWallAlg::execute_face_element(
  const stk::mesh::Selector& selector)
{
  using FaceElement = typename FaceTraits::Scs;
  using Element = typename ElemTraits::Scs;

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

  auto wallTemperatureData =
    wallTemperature_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  auto conductivityData =
    conductivity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  const double penaltyFactor = penaltyFactor_;

  // Get the face bucket IDs of the selected faces.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::FACE_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::template face_dndx_scratch_size<FaceElement>()
    + FaceElement::coordinates_scratch_size()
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

      assemble_face_flux<FaceElement, Element>(
        team,
        ngpMesh,
        coordinatesData,
        temperatureData,
        wallTemperatureData,
        conductivityData,
        linsysHandle,
        penaltyFactor,
        bucketId);
    });
}

} // namespace mare
