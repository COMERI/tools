/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ALGORITHM_DRIVER_H
#define ALGORITHM_DRIVER_H

#include "algorithm/Algorithm.h"

#include "algorithm/AlgorithmType.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>

#include <map>
#include <memory>
#include <typeindex>
#include <typeinfo>
#include <utility>

// Owns the algorithms that accumulate into one nodal field, one per
// AlgorithmType and class. execute() zeroes the field wherever it is defined
// (pre_work), runs every algorithm in AlgorithmType order, and sums the field
// across shared nodes (post_work). The algorithms only accumulate, so their
// order does not matter.

namespace mare{

class AlgorithmDriver
{
public:

  AlgorithmDriver(
    stk::mesh::BulkData& bulk,
    stk::mesh::Field<double>& field);

  virtual ~AlgorithmDriver() = default;

  // Add a part to the Alg algorithm of the given type. The first call for a
  // type and class constructs Alg(bulk, part, args...). Later calls only add
  // the part; their args are not used. Another class is a separate algorithm.
  template <typename Alg, typename... Args>
  void add_algorithm(
    const AlgorithmType type,
    stk::mesh::Part* part,
    Args&&... args)
  {
    const Key key = {type, typeid(Alg)};
    auto it = algMap_.find(key);
    if (it == algMap_.end()) {
      algMap_[key] =
        std::make_unique<Alg>(
          bulk_,
          part,
          std::forward<Args>(args)...);
    }
    else {
      it->second->add_part(part);
    }
  }

  void execute();

protected:

  // Default: zero the field on every node where it is defined.
  virtual void pre_work();

  // Default: sum the field across shared nodes.
  virtual void post_work();

  stk::mesh::BulkData& bulk_;

  // Field data is accessed and modified in the execution space used by the
  // algorithms (host execution space for CPU builds, device execution space
  // for GPU builds). Synchronization between host and device is intentionally
  // managed by the caller. Callers must synchronize before accessing the field
  // from a different execution space, including host-side output or subsequent
  // host-only algorithms.

  stk::mesh::Field<double>& field_;

private:

  // Algorithm type, then class.
  using Key = std::pair<AlgorithmType, std::type_index>;

  std::map<Key,
    std::unique_ptr<Algorithm>> algMap_;
};

} // namespace mare

#endif
