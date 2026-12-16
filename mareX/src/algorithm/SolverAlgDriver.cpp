/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "algorithm/SolverAlgDriver.h"

#include "linear_system/LinearSystem.h"

namespace mare{

SolverAlgDriver::
SolverAlgDriver(
  stk::mesh::BulkData& bulk,
  LinearSystem& linsys)
  : bulk_(bulk),
    linsys_(linsys)
{
  // nothing to do
}

void
SolverAlgDriver::initialize_connectivity()
{
  for (auto& entry : algMap_) {
    entry.second->initialize_connectivity();
  }

  linsys_.finalize();
}

void
SolverAlgDriver::execute()
{
  pre_work();

  for (auto& entry : algMap_) {
    entry.second->execute();
  }

  post_work();
}

void
SolverAlgDriver::pre_work()
{
  linsys_.zero();
}

void
SolverAlgDriver::post_work()
{
  linsys_.load_complete();
}

} // namespace mare
