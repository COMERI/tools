/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "time/AssembleHeatCondTimeScvElemAlg.h"

#include "linear_system/LinearSystem.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/FieldState.hpp>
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

template <typename Element>
KOKKOS_FUNCTION
void assemble_element_time(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& densityData,
  const auto& specificHeatData,
  const auto& temperatureNp1Data,
  const auto& temperatureNData,
  const auto& linsys,
  const double dt,
  const bool lumpedMass,
  const unsigned bucketId)
{
  // Number of elements in this element-rank bucket.
  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  // Per-thread scratch, reused for every element this thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t scvVolumeBytes =
    Element::scv_volume_scratch_size();

  const std::size_t shapeFcnBytes =
    Element::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        scvVolumeBytes +
        shapeFcnBytes));

  typename Element::CoordinatesView coordinates(
    ptr,
    Element::nodesPerElement,
    Element::spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::ScvVolumeView scvVolume(
    ptr,
    Element::numScvIp);

  ptr += scvVolumeBytes / sizeof(double);

  typename Element::ShapeFcnView shapeFcn(
    ptr,
    Element::numScvIp,
    Element::nodesPerElement);

  // The shape functions (at the SCV integration points, or shifted to the
  // nodes for a lumped mass) do not depend on the element, so they are filled
  // once per thread.
  if (lumpedMass) {
    Element::shifted_shape_fcn(shapeFcn);
  }
  else {
    Element::shape_fcn(shapeFcn);
  }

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

      // Gather element coordinates, density, specific heat and the new and
      // old temperature.
      double nodalDensity[Element::nodesPerElement];
      double nodalSpecificHeat[Element::nodesPerElement];
      double nodalTemperatureNp1[Element::nodesPerElement];
      double nodalTemperatureN[Element::nodesPerElement];

      for (int node = 0; node < Element::nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (unsigned dim = 0; dim < Element::spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }

        nodalDensity[node] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalSpecificHeat[node] =
          specificHeatData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalTemperatureNp1[node] =
          temperatureNp1Data.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalTemperatureN[node] =
          temperatureNData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute the SCV volumes.
      Element::determinant(coordinates,
                           scvVolume);

      // Element matrix and residual at the current temperature.
      constexpr int nodesPerElement = Element::nodesPerElement;
      double lhs[nodesPerElement * nodesPerElement] = {};
      double rhs[nodesPerElement] = {};

      for (int ip = 0; ip < Element::numScvIp; ++ip) {

        // Node that owns this SCV.
        const int nn = Element::ip_node(ip);

        // Consistent mass: interpolate to the ip.
        double rhoIp = 0.0;
        double cpIp = 0.0;
        double tNp1Ip = 0.0;
        double tNIp = 0.0;
        for (int ic = 0; ic < nodesPerElement; ++ic) {
          const double r = shapeFcn(ip, ic);
          rhoIp += r * nodalDensity[ic];
          cpIp += r * nodalSpecificHeat[ic];
          tNp1Ip += r * nodalTemperatureNp1[ic];
          tNIp += r * nodalTemperatureN[ic];
        }

        const double massFac = rhoIp * cpIp * scvVolume(ip) / dt;

        for (int ic = 0; ic < nodesPerElement; ++ic) {
          lhs[nn * nodesPerElement + ic] += massFac * shapeFcn(ip, ic);
        }

        rhs[nn] -= massFac * (tNp1Ip - tNIp);
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleHeatCondTimeScvElemAlg::
AssembleHeatCondTimeScvElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& specificHeat,
  stk::mesh::Field<double>& temperature,
  const double dt,
  const bool lumpedMass)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    density_(density),
    specificHeat_(specificHeat),
    temperatureNp1_(temperature.field_of_state(stk::mesh::StateNP1)),
    temperatureN_(temperature.field_of_state(stk::mesh::StateN)),
    dt_(dt),
    lumpedMass_(lumpedMass)
{
  // nothing to do
}

void
AssembleHeatCondTimeScvElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleHeatCondTimeScvElemAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleHeatCondTimeScvElemAlg::execute_element(
  const stk::mesh::Selector& selector)
{
  using Element = typename Traits::Scv;

  // Update the NGP mesh.
  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  auto coordinatesData =
    coordinates_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto densityData =
    density_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto specificHeatData =
    specificHeat_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto temperatureNp1Data =
    temperatureNp1_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto temperatureNData =
    temperatureN_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Local copy for the device lambda (no capture of this).
  const double dt = dt_;
  const bool lumpedMass = lumpedMass_;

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
    + Element::scv_volume_scratch_size()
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

      assemble_element_time<Element>(
        team,
        ngpMesh,
        coordinatesData,
        densityData,
        specificHeatData,
        temperatureNp1Data,
        temperatureNData,
        linsysHandle,
        dt,
        lumpedMass,
        bucketId);
    });
}

} // namespace mare
