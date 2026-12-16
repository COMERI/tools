/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TRI3_SCS_ELEMENT_H
#define TRI3_SCS_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Tri3 sub-control-surface (SCS) element: a boundary face of a Tet4.

namespace mare{
namespace cvfem{

struct Tri3SCSElement
{
  static constexpr int nodesPerElement = 3;
  static constexpr int numScsIp        = 3;
  static constexpr int spatialDim      = 3;

  using ExecSpace =
    stk::ngp::ExecSpace;

  using ScratchSpace =
    typename ExecSpace::scratch_memory_space;

  // Face coordinates: [node][dimension]
  using CoordinatesView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // SCS area vectors: [SCS integration point][dimension]
  using AreaVecView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape functions at the SCS integration points: [SCS integration point][node]
  using ShapeFcnView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Scratch requirements are exposed independently.
  // An algorithm only allocates what it actually uses.
  static constexpr std::size_t
  coordinates_scratch_size()
  {
    return sizeof(double)
      * nodesPerElement
      * spatialDim;
  }

  static constexpr std::size_t
  area_vec_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * spatialDim;
  }

  static constexpr std::size_t
  shape_fcn_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * nodesPerElement;
  }

  // SCS element operations.
  KOKKOS_FUNCTION
  static void determinant(
    const CoordinatesView& coordinates,
    const AreaVecView& areav)
  {
    // The face is flat, so its area vector is the same everywhere on it. It is
    // computed once for the whole face and split equally over the SCS
    // integration points: each node owns one third of the face (a quad of the
    // node, its two edge midpoints and the face centroid).
    double av[spatialDim];
    detail::tri3_area_vector(coordinates, av);

    for (int ip = 0; ip < numScsIp; ++ip) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        areav(ip, dim) = av[dim] / numScsIp;
      }
    }
  }

  // Shape functions evaluated at the SCS integration points (ip_location).
  // They depend only on the reference location and not on the face
  // coordinates, so the values are the same for every face.
  KOKKOS_FUNCTION
  static void shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    for (int ip = 0; ip < numScsIp; ++ip) {

      double shape[nodesPerElement];

      detail::tri3_shape_functions(
        ip_location(ip, 0),
        ip_location(ip, 1),
        shape);

      for (int node = 0; node < nodesPerElement; ++node) {
        shapeFcn(ip, node) = shape[node];
      }
    }
  }

  // ip_node: the face node that owns each SCS integration point.
  //
  // The table is a local array, so this function is callable from device code.
  KOKKOS_FUNCTION
  static int ip_node(
    const int ip)
  {
    const int ipNodeMap[numScsIp] = {0, 1, 2};

    return ipNodeMap[ip];
  }

  // Standard SCS integration-point locations, in the reference triangle
  // (node 0 at the origin, node 1 on the xi axis, node 2 on the eta axis):
  // ip_location(ip, dim) is the dim-th reference coordinate (xi, eta) of
  // integration point ip. Each point is the area centroid of the quad owned by
  // its node.
  //
  // Same local-array pattern as ip_node() so it is device-callable.
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    const double seven36ths       =  7.0 / 36.0;
    const double twentyTwo36ths   = 22.0 / 36.0;

    const double intgLoc[numScsIp][2] = {
      {seven36ths,     seven36ths},      // node 0
      {twentyTwo36ths, seven36ths},      // node 1
      {seven36ths,     twentyTwo36ths}}; // node 2

    return intgLoc[ip][dim];
  }
};

} // namespace cvfem
} // namespace mare
#endif
