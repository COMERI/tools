/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TOPOLOGY_DISPATCH_H
#define TOPOLOGY_DISPATCH_H

#include "algorithm/Algorithm.h"
#include "algorithm/AlgorithmKey.h"
#include "element/TopologyTraits.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/GetEntities.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <stk_topology/topology.hpp>

#include <stdexcept>
#include <string>

// Topology dispatch shared by all algorithms (CRTP). The supported element
// topologies, face topologies and face:element pairs are listed here only.
// An algorithm derives from TopologyDispatch<Derived> (field algorithms) or
// TopologyDispatch<Derived, SolverAlgorithm> (solver algorithms), calls one of
// dispatch_element(), dispatch_face() or dispatch_face_element() in execute(),
// and provides the matching public kernel launcher:
//   template <typename Traits> void execute_element(const Selector&);
//   template <typename Traits> void execute_face(const Selector&);
//   template <typename FaceTraits, typename ElemTraits>
//   void execute_face_element(const Selector&);
// Each launcher receives the locally owned entities of its parts with that
// topology; topologies absent on this processor are skipped. A part entity
// with an unsupported topology, or parts with more than one face:element
// pair, throw on the first dispatch.

namespace mare{

// A face:element pair of traits.
template <typename FaceTraits, typename ElemTraits>
struct FaceElementPair
{
  using Face = FaceTraits;
  using Elem = ElemTraits;
};

template <typename Derived, typename Base = Algorithm>
class TopologyDispatch : public Base
{
public:

  using Base::Base;

protected:

  // Supported element topologies.
  void dispatch_element()
  {
    dispatch_elements<Tet4Traits>();
  }

  // Supported face topologies.
  void dispatch_face()
  {
    dispatch_faces<Tri3Traits>();
  }

  // Supported face:element pairs.
  void dispatch_face_element()
  {
    dispatch_face_elements<FaceElementPair<Tri3Traits, Tet4Traits>>();
  }

private:

  Derived& derived() { return static_cast<Derived&>(*this); }

  // Locally owned entities of the parts.
  stk::mesh::Selector select_owned() const
  {
    return stk::mesh::Selector(this->bulk_.mesh_meta_data().locally_owned_part())
      & stk::mesh::selectUnion(this->partVec_);
  }

  // Locally owned entities of the parts with this topology.
  stk::mesh::Selector select_topology(const stk::topology topo) const
  {
    return select_owned()
      & this->bulk_.mesh_meta_data().get_topology_root_part(topo);
  }

  bool has_entities(
    const stk::topology::rank_t rank,
    const stk::mesh::Selector& selector) const
  {
    return !this->bulk_.get_buckets(rank, selector).empty();
  }

  // Once: every locally owned entity of the parts has a supported topology.
  template <typename... Traits>
  void check_supported(const stk::topology::rank_t rank)
  {
    if (checked_) {
      return;
    }

    const stk::mesh::BucketVector& buckets = this->bulk_.buckets(rank);

    const unsigned numSupported =
      (stk::mesh::count_selected_entities(
         select_topology(Traits::topo), buckets) + ...);

    if (stk::mesh::count_selected_entities(select_owned(), buckets)
        != numSupported) {
      throw std::runtime_error(
        "TopologyDispatch: unsupported topology in the parts of an algorithm");
    }

    checked_ = true;
  }

  template <typename... Traits>
  void dispatch_elements()
  {
    check_supported<Traits...>(stk::topology::ELEM_RANK);
    (launch_element<Traits>(), ...);
  }

  template <typename Traits>
  void launch_element()
  {
    const stk::mesh::Selector selector = select_topology(Traits::topo);
    if (has_entities(stk::topology::ELEM_RANK, selector)) {
      derived().template execute_element<Traits>(selector);
    }
  }

  template <typename... Traits>
  void dispatch_faces()
  {
    check_supported<Traits...>(this->bulk_.mesh_meta_data().side_rank());
    (launch_face<Traits>(), ...);
  }

  template <typename Traits>
  void launch_face()
  {
    const stk::mesh::Selector selector = select_topology(Traits::topo);
    if (has_entities(this->bulk_.mesh_meta_data().side_rank(), selector)) {
      derived().template execute_face<Traits>(selector);
    }
  }

  template <typename... Pairs>
  void dispatch_face_elements()
  {
    // Once: the parts share one face:element pair (sideblocks only).
    if (!checked_) {
      const stk::mesh::MetaData& metaData = this->bulk_.mesh_meta_data();
      const stk::mesh::Part& first = *this->partVec_.front();

      // The key's type is not used; only its topologies.
      const AlgorithmKey firstKey = make_algorithm_key(metaData, WALL, first);
      faceTopo_ = firstKey.faceTopo;
      elemTopo_ = firstKey.elemTopo;

      for (const stk::mesh::Part* part : this->partVec_) {
        const AlgorithmKey key = make_algorithm_key(metaData, WALL, *part);
        if (!(key.faceTopo == faceTopo_) || !(key.elemTopo == elemTopo_)) {
          throw std::runtime_error(
            "TopologyDispatch: parts with different face:element pairs, "
            + first.name() + " and " + part->name());
        }
      }

      const bool supported =
        ((faceTopo_ == Pairs::Face::topo && elemTopo_ == Pairs::Elem::topo)
         || ...);

      if (!supported) {
        throw std::runtime_error(
          "TopologyDispatch: unsupported face:element pair "
          + faceTopo_.name() + ":" + elemTopo_.name()
          + " on part " + first.name());
      }

      checked_ = true;
    }

    (launch_face_element<Pairs>(), ...);
  }

  template <typename Pair>
  void launch_face_element()
  {
    if (!(faceTopo_ == Pair::Face::topo && elemTopo_ == Pair::Elem::topo)) {
      return;
    }

    const stk::mesh::Selector selector = select_owned();
    if (has_entities(this->bulk_.mesh_meta_data().side_rank(), selector)) {
      derived().template execute_face_element<
        typename Pair::Face, typename Pair::Elem>(selector);
    }
  }

  bool checked_ = false;

  stk::topology faceTopo_;

  stk::topology elemTopo_;
};

} // namespace mare

#endif
