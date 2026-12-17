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

// The element classes of each supported topology. An algorithm templated on
// traits picks the class it needs (Scs or Scv). The list of supported
// topologies itself is in algorithm/TopologyDispatch.h.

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

} // namespace mare

#endif
