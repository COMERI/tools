/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef SOLVER_ALG_DRIVER_H
#define SOLVER_ALG_DRIVER_H

#include "algorithm/AlgorithmKey.h"
#include "algorithm/AlgorithmType.h"
#include "algorithm/SolverAlgorithm.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Part.hpp>

#include <map>
#include <memory>
#include <utility>

// Owns the algorithms that assemble into one LinearSystem, one per
// AlgorithmKey: the algorithm type, the face:element topology pair of its
// parts and its class. initialize_connectivity() collects every algorithm's connections and
// finalizes the linear system; call it once, before execute(). execute() zeroes
// the linear system (pre_work), runs the algorithms, and completes the assembly
// (post_work). The algorithms only accumulate, so their order does not matter.

namespace mare{

class LinearSystem;

class SolverAlgDriver
{
public:

  SolverAlgDriver(
    stk::mesh::BulkData& bulk,
    LinearSystem& linsys);

  virtual ~SolverAlgDriver() = default;

  // Add a part to the Alg algorithm of the given type and the part's
  // face:element topology pair. The first call for a key constructs
  // Alg(bulk, part, linsys, args...). Later calls for that key only add the
  // part; their args are not used. Another class on the same parts is a
  // separate algorithm.
  template <typename Alg, typename... Args>
  void add_algorithm(
    const AlgorithmType type,
    stk::mesh::Part* part,
    Args&&... args)
  {
    AlgorithmKey key =
      make_algorithm_key(bulk_.mesh_meta_data(), type, *part);
    key.algClass = typeid(Alg);

    auto it = algMap_.find(key);
    if (it == algMap_.end()) {
      algMap_[key] =
        std::make_unique<Alg>(
          bulk_,
          part,
          linsys_,
          std::forward<Args>(args)...);
    }
    else {
      it->second->add_part(part);
    }
  }

  void initialize_connectivity();

  void execute();

  // Accumulated wall time (s) of the algorithms (with the zero) and of
  // load_complete, over all calls to execute().
  double time_execute() const { return timeExecute_; }

  double time_load_complete() const { return timeLoadComplete_; }

protected:

  // Default: zero the matrix and right-hand side.
  virtual void pre_work();

  // Default: complete the assembly (sum shared rows into owned rows).
  virtual void post_work();

  stk::mesh::BulkData& bulk_;

  LinearSystem& linsys_;

private:

  std::map<AlgorithmKey,
    std::unique_ptr<SolverAlgorithm>> algMap_;

  double timeExecute_ = 0.0;

  double timeLoadComplete_ = 0.0;
};

} // namespace mare

#endif
