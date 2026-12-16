/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef SOLVER_ALGORITHM_H
#define SOLVER_ALGORITHM_H

#include "algorithm/Algorithm.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Part.hpp>

// Interface for an algorithm that assembles into a LinearSystem. Besides
// execute(), it declares the matrix connections it will write in
// initialize_connectivity(), which the SolverAlgDriver calls before the linear
// system is finalized. Duplicate connections are removed by the LinearSystem.

namespace mare{

class LinearSystem;

class SolverAlgorithm : public Algorithm
{
public:

  SolverAlgorithm(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys)
    : bulk_(bulk),
      linsys_(linsys)
  {
    add_part(part);
  }

  virtual void initialize_connectivity() = 0;

protected:

  stk::mesh::BulkData& bulk_;

  LinearSystem& linsys_;
};

} // namespace mare

#endif
