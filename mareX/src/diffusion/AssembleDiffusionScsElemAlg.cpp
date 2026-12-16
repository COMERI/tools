/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "diffusion/AssembleDiffusionScsElemAlg.h"

#include "element/CVFEMElementTraits.h"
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

template <typename Element>
KOKKOS_FUNCTION
void assemble_element_diffusion(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& temperatureData,
  const auto& conductivityData,
  const auto& linsys,
  const unsigned bucketId)
{
  // Number of elements in this element-rank bucket.
  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  // Per-thread scratch, reused for every element this thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    Element::area_vec_scratch_size();

  const std::size_t dndxBytes =
    Element::dndx_scratch_size();

  const std::size_t shapeFcnBytes =
    Element::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        areaVecBytes +
        dndxBytes +
        shapeFcnBytes));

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

  typename Element::DndxView dndx(
    ptr,
    Element::numScsIp,
    Element::nodesPerElement,
    Element::spatialDim);

  ptr += dndxBytes / sizeof(double);

  typename Element::ShapeFcnView shapeFcn(
    ptr,
    Element::numScsIp,
    Element::nodesPerElement);

  // The shape functions at the SCS integration points do not depend on the
  // element, so they are filled once per thread.
  Element::shape_fcn(shapeFcn);

  Kokkos::parallel_for(
    Kokkos::TeamThreadRange(team, 0_entity, numElements),
    [&](const stk::mesh::EntityIdx elem)
    {
      // Get the element's connected nodes.
      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh
          .get_bucket(
            stk::topology::ELEM_RANK,
            bucketId)
          .get_nodes(
            static_cast<int>(elem));

      // Gather element coordinates, temperature and conductivity.
      double nodalTemperature[Element::nodesPerElement];
      double nodalConductivity[Element::nodesPerElement];

      for (int node = 0; node < Element::nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (unsigned dim = 0; dim < Element::spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }

        nodalTemperature[node] =
          temperatureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalConductivity[node] =
          conductivityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute element geometry.
      Element::determinant(coordinates,
                           areaVec);

      Element::grad_op(coordinates,
                       dndx);

      // Element matrix and residual at the current temperature (no source).
      constexpr int nodesPerElement = Element::nodesPerElement;
      double lhs[nodesPerElement * nodesPerElement] = {};
      double rhs[nodesPerElement] = {};

      for (int ip = 0; ip < Element::numScsIp; ++ip) {

        // Left and right nodes for this ip.
        const int il = Element::lrscv(ip, 0);
        const int ir = Element::lrscv(ip, 1);

        // Conductivity at the ip.
        double kIp = 0.0;
        for (int ic = 0; ic < nodesPerElement; ++ic) {
          kIp += shapeFcn(ip, ic) * nodalConductivity[ic];
        }

        // Diffusive flux qDiff = -k dT/dx_j A_j and its derivatives.
        double qDiff = 0.0;
        for (int ic = 0; ic < nodesPerElement; ++ic) {
          double lhsfacDiff = 0.0;
          for (int j = 0; j < Element::spatialDim; ++j) {
            lhsfacDiff += -kIp * dndx(ip, ic, j) * areaVec(ip, j);
          }
          qDiff += lhsfacDiff * nodalTemperature[ic];

          // lhs; il then ir
          lhs[il * nodesPerElement + ic] += lhsfacDiff;
          lhs[ir * nodesPerElement + ic] -= lhsfacDiff;
        }

        // rhs; il then ir
        rhs[il] -= qDiff;
        rhs[ir] += qDiff;
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleDiffusionScsElemAlg::
AssembleDiffusionScsElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& temperature,
  stk::mesh::Field<double>& conductivity)
  : SolverAlgorithm(bulk, part, linsys),
    coordinates_(coordinates),
    temperature_(temperature),
    conductivity_(conductivity)
{
  // nothing to do
}

void
AssembleDiffusionScsElemAlg::initialize_connectivity()
{
  stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  // Same elements that execute() assembles.
  stk::mesh::Selector s_tet4 =
    metaData.locally_owned_part()
    & stk::mesh::selectUnion(partVec_)
    & metaData.get_topology_root_part(
        stk::topology::TETRAHEDRON_4);

  // Every node of an element connects to every node of that element.
  const stk::mesh::BucketVector& buckets =
    bulk_.get_buckets(stk::topology::ELEM_RANK, s_tet4);

  for (const stk::mesh::Bucket* bucket : buckets) {
    for (size_t i = 0; i < bucket->size(); ++i) {

      const stk::mesh::Entity* nodes = bucket->begin_nodes(i);
      const unsigned numNodes = bucket->num_nodes(i);

      for (unsigned a = 0; a < numNodes; ++a) {
        for (unsigned b = 0; b < numNodes; ++b) {
          linsys_.add_connection(nodes[a], nodes[b]);
        }
      }
    }
  }
}

void
AssembleDiffusionScsElemAlg::execute()
{
  stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  // Select locally owned elements belonging to all parts
  // associated with this algorithm.
  stk::mesh::Selector s_locally_owned_union =
    metaData.locally_owned_part()
    & stk::mesh::selectUnion(partVec_);

  // Tet4 elements (add more topos if needed)
  stk::mesh::Selector s_tet4 =
    s_locally_owned_union
    & metaData.get_topology_root_part(
        stk::topology::TETRAHEDRON_4);

  execute_element<cvfem::Tet4SCSElement>(s_tet4);
}


template <typename Element>
void
AssembleDiffusionScsElemAlg::execute_element(
  const stk::mesh::Selector& selector)
{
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

  auto conductivityData =
    conductivity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  // Get the element bucket IDs selected by this topology.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::ELEM_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::area_vec_scratch_size()
    + Element::dndx_scratch_size()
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

      assemble_element_diffusion<Element>(
        team,
        ngpMesh,
        coordinatesData,
        temperatureData,
        conductivityData,
        linsysHandle,
        bucketId);
    });
}

// Explicit template instantiations.
template void
AssembleDiffusionScsElemAlg::execute_element<
  cvfem::Tet4SCSElement>(
    const stk::mesh::Selector& selector);

} // namespace mare
