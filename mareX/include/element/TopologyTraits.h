/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TOPOLOGY_TRAITS_H
#define TOPOLOGY_TRAITS_H

#include "element/CVFEMElementTraits.h"

#include <stk_topology/topology.hpp>

#include <stdexcept>
#include <string>

// The element classes of each supported topology, and the lists of supported
// element topologies, face topologies and face:element pairs (the only place
// they are listed). An algorithm templated on traits picks the class it needs
// (Scs or Scv); algorithm/TopologyDispatch.h expands the lists.

namespace mare{

struct Tet4Traits
{
  static constexpr stk::topology::topology_t topo = stk::topology::TET_4;
  using Scs = cvfem::Tet4SCSElement;
  using Scv = cvfem::Tet4SCVElement;
};

struct Tri3Traits
{
  static constexpr stk::topology::topology_t topo = stk::topology::TRI_3;
  using Scs = cvfem::Tri3SCSElement;
};

// A face:element pair of traits.
template <typename FaceTraits, typename ElemTraits>
struct FaceElementPair
{
  using Face = FaceTraits;
  using Elem = ElemTraits;
};

// A list of traits (or of face:element pairs).
template <typename... Entries>
struct TopologyList {};

using SupportedElements = TopologyList<Tet4Traits>;

using SupportedFaces = TopologyList<Tri3Traits>;

using SupportedFaceElements =
  TopologyList<FaceElementPair<Tri3Traits, Tet4Traits>>;

template <typename... Traits>
int num_face_integration_points(
  const stk::topology topo,
  TopologyList<Traits...>)
{
  const stk::topology::topology_t topos[] = {Traits::topo...};
  const int numIps[] = {Traits::Scs::numScsIp...};
  for (unsigned k = 0; k < sizeof...(Traits); ++k) {
    if (topo == topos[k]) {
      return numIps[k];
    }
  }
  throw std::runtime_error(
    "num_face_integration_points: unsupported face topology " + topo.name());
}

// Host: integration points of a supported face topology; throws otherwise.
inline int num_face_integration_points(const stk::topology topo)
{
  return num_face_integration_points(topo, SupportedFaces{});
}

} // namespace mare

#endif
