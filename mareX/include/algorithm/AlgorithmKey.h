/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ALGORITHM_KEY_H
#define ALGORITHM_KEY_H

#include "algorithm/AlgorithmType.h"

#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_topology/topology.hpp>

#include <stdexcept>
#include <string>
#include <tuple>
#include <typeindex>
#include <typeinfo>
#include <vector>

// Identifies an algorithm by its type, the face:element topology pair it
// assembles and its class. Interior algorithms have no face topology. A driver
// keeps one algorithm per key, so each face:element pair gets its own
// algorithm, and different classes on the same parts are separate algorithms.

namespace mare{

struct AlgorithmKey
{
  AlgorithmType type;
  stk::topology faceTopo;
  stk::topology elemTopo;
  std::type_index algClass = typeid(void);  // set by the driver

  bool operator<(const AlgorithmKey& rhs) const
  {
    return std::make_tuple(type, faceTopo.value(), elemTopo.value(), algClass)
      < std::make_tuple(
          rhs.type, rhs.faceTopo.value(), rhs.elemTopo.value(), rhs.algClass);
  }
};

// Element topology of the blocks touching a surface part; all blocks touching
// it must share one topology.
inline stk::topology
get_elem_topo(
  const stk::mesh::MetaData& metaData,
  const stk::mesh::Part& surfacePart)
{
  const std::vector<const stk::mesh::Part*> blockParts =
    metaData.get_blocks_touching_surface(&surfacePart);

  if (blockParts.empty()) {
    throw std::runtime_error(
      "get_elem_topo: no block touches surface " + surfacePart.name());
  }

  const stk::topology elemTopo = blockParts[0]->topology();

  for (const stk::mesh::Part* blockPart : blockParts) {
    if (!(blockPart->topology() == elemTopo)) {
      throw std::runtime_error(
        "get_elem_topo: blocks of different topology touch surface "
        + surfacePart.name());
    }
  }

  if (elemTopo == stk::topology::INVALID_TOPOLOGY) {
    throw std::runtime_error(
      "get_elem_topo: no valid block topology for surface "
      + surfacePart.name());
  }

  return elemTopo;
}

// Key of an algorithm of the given type on part: a block gives its element
// topology; a surface must have a single face topology (a sideblock) and gives
// that and the topology of the blocks it touches.
inline AlgorithmKey
make_algorithm_key(
  const stk::mesh::MetaData& metaData,
  const AlgorithmType type,
  const stk::mesh::Part& part)
{
  if (part.primary_entity_rank() == stk::topology::ELEM_RANK) {
    return {type, stk::topology::INVALID_TOPOLOGY, part.topology()};
  }

  if (part.topology() == stk::topology::INVALID_TOPOLOGY) {
    throw std::runtime_error(
      "make_algorithm_key: surface " + part.name()
      + " has no single face topology; register its sideblocks");
  }

  return {type, part.topology(), get_elem_topo(metaData, part)};
}

} // namespace mare

#endif
