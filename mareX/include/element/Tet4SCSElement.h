/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TET4_SCS_ELEMENT_H
#define TET4_SCS_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Tet4 sub-control-surface (SCS) element.

namespace mare{
namespace cvfem{

struct Tet4SCSElement
{
  static constexpr int nodesPerElement = 4;
  static constexpr int numScsIp        = 6;
  static constexpr int spatialDim      = 3;
  static constexpr int numFaces        = 4;

  using ExecSpace =
    stk::ngp::ExecSpace;

  using ScratchSpace =
    typename ExecSpace::scratch_memory_space;

  // Element coordinates: [node][dimension]
  using CoordinatesView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape-function derivatives: [SCS integration point][node][dimension]
  using DndxView =
    Kokkos::View<
      double***,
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
  dndx_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * nodesPerElement
      * spatialDim;
  }

  // Face scratch depends on the face element class (FaceElement), whose SCS
  // points are the face integration points.
  template <typename FaceElement>
  static constexpr std::size_t
  face_dndx_scratch_size()
  {
    return sizeof(double)
      * FaceElement::numScsIp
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
    // Each SCS surface is a quad whose corners are one edge midpoint, the
    // centroids of the two element faces that share that edge, and the
    // element centroid. The points are numbered as follows:
    //
    //    0-3  element nodes
    //    4    midpoint of edge 0-1     5    midpoint of edge 1-2
    //    6    midpoint of edge 2-0     7    centroid of face 0-1-2
    //    8    midpoint of edge 2-3     9    midpoint of edge 3-1
    //   10    centroid of face 1-2-3
    //   11    midpoint of edge 0-3     12   centroid of face 0-2-3
    //   13    centroid of face 0-1-3
    //   14    element centroid
    double pt[15][spatialDim];

    for (int dim = 0; dim < spatialDim; ++dim) {

      const double x0 = coordinates(0, dim);
      const double x1 = coordinates(1, dim);
      const double x2 = coordinates(2, dim);
      const double x3 = coordinates(3, dim);

      pt[0][dim] = x0;
      pt[1][dim] = x1;
      pt[2][dim] = x2;
      pt[3][dim] = x3;

      pt[4][dim]  = 0.5 * (x0 + x1);
      pt[5][dim]  = 0.5 * (x1 + x2);
      pt[6][dim]  = 0.5 * (x2 + x0);
      pt[7][dim]  = (x0 + x1 + x2) / 3.0;

      pt[8][dim]  = 0.5 * (x2 + x3);
      pt[9][dim]  = 0.5 * (x3 + x1);
      pt[10][dim] = (x1 + x2 + x3) / 3.0;

      pt[11][dim] = 0.5 * (x0 + x3);
      pt[12][dim] = (x0 + x2 + x3) / 3.0;

      pt[13][dim] = (x0 + x1 + x3) / 3.0;

      pt[14][dim] = 0.25 * (x0 + x1 + x2 + x3);
    }

    // Quad corners of SCS integration point ip, in the order that makes its
    // area vector point from lrscv(ip, 0) toward lrscv(ip, 1).
    const int quadPoints[numScsIp][4] = {
      { 4,  7, 14, 13},
      { 7, 14, 10,  5},
      { 6, 12, 14,  7},
      {11, 13, 14, 12},
      {13,  9, 10, 14},
      {10,  8, 12, 14}};

    for (int ip = 0; ip < numScsIp; ++ip) {

      double quad[4][spatialDim];

      for (int corner = 0; corner < 4; ++corner) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          quad[corner][dim] = pt[quadPoints[ip][corner]][dim];
        }
      }

      double av[spatialDim];
      detail::quad4_area_vector(quad, av);

      for (int dim = 0; dim < spatialDim; ++dim) {
        areav(ip, dim) = av[dim];
      }
    }
  }

  KOKKOS_FUNCTION
  static void grad_op(
    const CoordinatesView& coordinates,
    const DndxView& dndx)
  {
    // The gradients of the linear tet shape functions are constant over the
    // element, so they are computed once and stored for each SCS
    // integration point.
    double grad[nodesPerElement][spatialDim];

    detail::tet4_shape_function_gradients(coordinates, grad);

    for (int ip = 0; ip < numScsIp; ++ip) {
      for (int node = 0; node < nodesPerElement; ++node) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          dndx(ip, node, dim) = grad[node][dim];
        }
      }
    }
  }

  // Shape functions evaluated at the SCS integration points (ip_location).
  // They depend only on the reference location and not on the element
  // coordinates, so the values are the same for every element.
  KOKKOS_FUNCTION
  static void shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    for (int ip = 0; ip < numScsIp; ++ip) {

      double shape[nodesPerElement];

      detail::tet4_shape_functions(
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        shape);

      for (int node = 0; node < nodesPerElement; ++node) {
        shapeFcn(ip, node) = shape[node];
      }
    }
  }

  // lrscv: the left and right element node of each SCS surface, i.e.
  // lrscv(ip, 0) is the left node and lrscv(ip, 1) the right node of the
  // element edge that SCS integration point ip lies on.
  //
  //   ip 0 : nodes 0 -> 1      ip 3 : nodes 0 -> 3
  //   ip 1 : nodes 1 -> 2      ip 4 : nodes 1 -> 3
  //   ip 2 : nodes 0 -> 2      ip 5 : nodes 2 -> 3
  //
  // The table is a local array, so this function is callable from device code.
  //
  KOKKOS_FUNCTION
  static int lrscv(
    const int ip,
    const int side)
  {
    const int lrscvMap[numScsIp][2] = {
      {0, 1},
      {1, 2},
      {0, 2},
      {0, 3},
      {1, 3},
      {2, 3}};

    return lrscvMap[ip][side];
  }

  // Standard SCS integration-point locations, in the reference tet
  // (node 0 at the origin, node i on axis i): ip_location(ip, dim) is the
  // dim-th reference coordinate of integration point ip. Each point is the
  // area centroid of its SCS surface.
  //
  // Same local-array pattern as lrscv() so it is device-callable.
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    const double thirteen36ths = 13.0 / 36.0;
    const double five36ths     =  5.0 / 36.0;

    const double intgLoc[numScsIp][spatialDim] = {
      {thirteen36ths, five36ths,     five36ths},      // surf 1    0->1
      {thirteen36ths, thirteen36ths, five36ths},      // surf 2    1->2
      {five36ths,     thirteen36ths, five36ths},      // surf 3    0->2
      {five36ths,     five36ths,     thirteen36ths},  // surf 4    0->3
      {thirteen36ths, five36ths,     thirteen36ths},  // surf 5    1->3
      {five36ths,     thirteen36ths, thirteen36ths}}; // surf 6    2->3

    return intgLoc[ip][dim];
  }

  // Reference node locations: node_location(node, dim) is the dim-th
  // reference coordinate of element node node.
  KOKKOS_FUNCTION
  static double node_location(
    const int node,
    const int dim)
  {
    const double nodeLoc[nodesPerElement][spatialDim] = {
      {0.0, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0}};

    return nodeLoc[node][dim];
  }

  // side_node_ordinal: the element node of face node faceNode on face
  // faceOrdinal (Exodus/STK side numbering). The face node order gives an
  // outward area vector. Every face is a Tri3.
  //
  //   face 0 : nodes 0 1 3      face 2 : nodes 0 3 2
  //   face 1 : nodes 1 2 3      face 3 : nodes 0 2 1
  KOKKOS_FUNCTION
  static int side_node_ordinal(
    const int faceOrdinal,
    const int faceNode)
  {
    const int sideNodes[numFaces][3] = {
      {0, 1, 3},
      {1, 2, 3},
      {0, 3, 2},
      {0, 2, 1}};

    return sideNodes[faceOrdinal][faceNode];
  }

  // face_ip_node: the element node that owns face integration point ip.
  template <typename FaceElement>
  KOKKOS_FUNCTION
  static int face_ip_node(
    const int faceOrdinal,
    const int ip)
  {
    return side_node_ordinal(faceOrdinal, FaceElement::ip_node(ip));
  }

  // face_ip_locations: the reference coordinates of the integration points of
  // face faceOrdinal, location[ip][dim], the face element's SCS points mapped
  // through the reference locations of the face's nodes.
  template <typename FaceElement>
  KOKKOS_FUNCTION
  static void face_ip_locations(
    const int faceOrdinal,
    double location[FaceElement::numScsIp][spatialDim])
  {
    constexpr int numFaceIp = FaceElement::numScsIp;
    constexpr int nodesPerFace = FaceElement::nodesPerElement;

    double shapeData[numFaceIp * nodesPerFace];

    typename FaceElement::ShapeFcnView shape(
      shapeData,
      numFaceIp,
      nodesPerFace);

    FaceElement::shape_fcn(shape);

    for (int ip = 0; ip < numFaceIp; ++ip) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        double sum = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          sum +=
            shape(ip, faceNode)
            * node_location(side_node_ordinal(faceOrdinal, faceNode), dim);
        }
        location[ip][dim] = sum;
      }
    }
  }

  // Reference derivatives dN/dxi of the shape functions at the reference
  // point (xi, eta, zeta): deriv[node][reference direction].
  KOKKOS_FUNCTION
  static void shape_fcn_derivatives(
    const double xi,
    const double eta,
    const double zeta,
    double deriv[nodesPerElement][spatialDim])
  {
    // N0 = 1 - xi - eta - zeta, N1 = xi, N2 = eta, N3 = zeta.
    (void)xi;
    (void)eta;
    (void)zeta;

    const double d[nodesPerElement][spatialDim] = {
      {-1.0, -1.0, -1.0},
      { 1.0,  0.0,  0.0},
      { 0.0,  1.0,  0.0},
      { 0.0,  0.0,  1.0}};

    for (int node = 0; node < nodesPerElement; ++node) {
      for (int ref = 0; ref < spatialDim; ++ref) {
        deriv[node][ref] = d[node][ref];
      }
    }
  }

  // Physical shape-function derivatives at the reference point
  // (xi, eta, zeta) through the isoparametric Jacobian:
  // grad[node][dim] = sum_ref dN/dxi_ref * dxi_ref/dx_dim.
  KOKKOS_FUNCTION
  static void grad_op_at(
    const CoordinatesView& coordinates,
    const double xi,
    const double eta,
    const double zeta,
    double grad[nodesPerElement][spatialDim])
  {
    double deriv[nodesPerElement][spatialDim];
    shape_fcn_derivatives(xi, eta, zeta, deriv);

    // J[dim][ref] = dx_dim/dxi_ref
    double J[spatialDim][spatialDim] = {};
    for (int node = 0; node < nodesPerElement; ++node) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        for (int ref = 0; ref < spatialDim; ++ref) {
          J[dim][ref] += coordinates(node, dim) * deriv[node][ref];
        }
      }
    }

    const double det =
        J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
      - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
      + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);

    const double invDet = 1.0 / det;

    // invJ[ref][dim] = dxi_ref/dx_dim
    double invJ[spatialDim][spatialDim];
    invJ[0][0] = (J[1][1] * J[2][2] - J[1][2] * J[2][1]) * invDet;
    invJ[0][1] = (J[0][2] * J[2][1] - J[0][1] * J[2][2]) * invDet;
    invJ[0][2] = (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * invDet;
    invJ[1][0] = (J[1][2] * J[2][0] - J[1][0] * J[2][2]) * invDet;
    invJ[1][1] = (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * invDet;
    invJ[1][2] = (J[0][2] * J[1][0] - J[0][0] * J[1][2]) * invDet;
    invJ[2][0] = (J[1][0] * J[2][1] - J[1][1] * J[2][0]) * invDet;
    invJ[2][1] = (J[0][1] * J[2][0] - J[0][0] * J[2][1]) * invDet;
    invJ[2][2] = (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * invDet;

    for (int node = 0; node < nodesPerElement; ++node) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        double sum = 0.0;
        for (int ref = 0; ref < spatialDim; ++ref) {
          sum += deriv[node][ref] * invJ[ref][dim];
        }
        grad[node][dim] = sum;
      }
    }
  }

  // Physical shape-function derivatives at the integration points of face
  // faceOrdinal: dndx(face ip, node, dim).
  template <typename FaceElement>
  KOKKOS_FUNCTION
  static void face_grad_op(
    const int faceOrdinal,
    const CoordinatesView& coordinates,
    const DndxView& dndx)
  {
    constexpr int numFaceIp = FaceElement::numScsIp;

    double location[numFaceIp][spatialDim];
    face_ip_locations<FaceElement>(faceOrdinal, location);

    for (int ip = 0; ip < numFaceIp; ++ip) {

      double grad[nodesPerElement][spatialDim];

      grad_op_at(
        coordinates,
        location[ip][0],
        location[ip][1],
        location[ip][2],
        grad);

      for (int node = 0; node < nodesPerElement; ++node) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          dndx(ip, node, dim) = grad[node][dim];
        }
      }
    }
  }
};

} // namespace cvfem
} // namespace mare

#endif
