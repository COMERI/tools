/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "gradient/ComputeNodalGradScalarScsBoundaryAlg.h"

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

template <typename Element>
KOKKOS_FUNCTION
void compute_face_gradient(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& dualNodalVolumeData,
  const auto& scalarQData,
  auto& gradScalarQData,
  const unsigned bucketId)
{
  // Number of faces in this face-rank bucket.
  const stk::mesh::EntityIdx numFaces =
    ngpMesh.get_bucket(stk::topology::FACE_RANK, bucketId).size();

  // Allocate per-thread scratch once; it is reused for every face this
  // thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    Element::area_vec_scratch_size();

  const std::size_t shapeFcnBytes =
    Element::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        areaVecBytes +
        shapeFcnBytes));

  // Map scratch memory to the face data structures.
  typename Element::CoordinatesView coordinates(
    ptr,
    Element::nodesPerElement,
    Element::spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::AreaVecView areaVec(
    ptr,
    Element::numScsIp,
    Element::spatialDim);

  ptr += areaVecBytes / sizeof(double);

  typename Element::ShapeFcnView shapeFcn(
    ptr,
    Element::numScsIp,
    Element::nodesPerElement);

  // The shape functions at the SCS integration points do not depend on the
  // face, so they are filled once per thread.
  Element::shape_fcn(shapeFcn);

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

      // Gather face data.
      double invDualNodalVolume[
        Element::nodesPerElement];

      double scalarQ[
        Element::nodesPerElement];

      for (int node = 0; node < Element::nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (unsigned dim = 0; dim < Element::spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }

        auto dnv =
          dualNodalVolumeData.entity_values(nodes[node]);
        invDualNodalVolume[node] = 1.0 / dnv(0_comp);

        auto sq =
          scalarQData.entity_values(nodes[node]);
        scalarQ[node] = sq(0_comp);
      }

      // Compute face geometry.
      Element::determinant(coordinates,
                           areaVec);

      // Accumulate the face contribution at each
      // SCS integration point.
      double localGradient[Element::nodesPerElement][Element::spatialDim] = {};

      for (int ip = 0; ip < Element::numScsIp; ++ip) {

        // The node that owns this integration point.
        const int iNode = Element::ip_node(ip);

        const double weight = invDualNodalVolume[iNode];

        double qScsIp = 0.0;
        for (int ic = 0; ic < Element::nodesPerElement; ++ic) {
          qScsIp += scalarQ[ic] * shapeFcn(ip, ic);
        }

        for (int dim = 0; dim < Element::spatialDim; ++dim) {
          localGradient[iNode][dim] += qScsIp * areaVec(ip, dim) * weight;
        }
      }

      // Accumulate the face contribution into the
      // nodal gradient field.
      for (int node = 0; node < Element::nodesPerElement; ++node) {
        auto grad = gradScalarQData.entity_values(nodes[node]);

        for (int dim = 0; dim < Element::spatialDim; ++dim) {
          Kokkos::atomic_add(&grad(stk::mesh::ComponentIdx(dim)),
                             localGradient[node][dim]);
        }
      }
    });
}

} // namespace

ComputeNodalGradScalarScsBoundaryAlg::
ComputeNodalGradScalarScsBoundaryAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& dualNodalVolume,
  stk::mesh::Field<double>& scalarQ,
  stk::mesh::Field<double>& gradScalarQ)
  : bulk_(bulk),
    coordinates_(coordinates),
    dualNodalVolume_(dualNodalVolume),
    scalarQ_(scalarQ),
    gradScalarQ_(gradScalarQ)
{
  partVec_.push_back(part);
}

void
ComputeNodalGradScalarScsBoundaryAlg::execute()
{
  stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  // Select locally owned faces belonging to all parts
  // associated with this algorithm.
  stk::mesh::Selector s_locally_owned_union =
    metaData.locally_owned_part()
    & stk::mesh::selectUnion(partVec_);

  // gradScalarQ is neither zeroed nor summed here; the owning driver does
  // both. This algorithm only adds the boundary-face contribution.

  // Tri3 faces (add more topos if needed)
  stk::mesh::Selector s_tri3 =
    s_locally_owned_union
    & metaData.get_topology_root_part(
        stk::topology::TRI_3);

  execute_face<cvfem::Tri3SCSElement>(s_tri3);

  // Computed field current in device memory; synchronize to host only for I/O.
}


template <typename Element>
void
ComputeNodalGradScalarScsBoundaryAlg::execute_face(
  const stk::mesh::Selector& selector)
{
  // Update the NGP mesh.
  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  // Input fields are read-only dependencies.
  auto coordinatesData =
    coordinates_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto dualNodalVolumeData =
    dualNodalVolume_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto scalarQData =
    scalarQ_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Output field is read-write.
  auto gradScalarQData =
    gradScalarQ_.data<
      stk::mesh::ReadWrite,
      DeviceSpace>();

  // Get the face bucket IDs selected by this topology.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::FACE_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::area_vec_scratch_size()
    + Element::shape_fcn_scratch_size();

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

      compute_face_gradient<Element>(
        team,
        ngpMesh,
        coordinatesData,
        dualNodalVolumeData,
        scalarQData,
        gradScalarQData,
        bucketId);
    });
}

// Explicit template instantiations.
template void
ComputeNodalGradScalarScsBoundaryAlg::execute_face<
  cvfem::Tri3SCSElement>(
    const stk::mesh::Selector& selector);

} // namespace mare  
