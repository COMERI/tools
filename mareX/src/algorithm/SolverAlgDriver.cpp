/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "algorithm/SolverAlgDriver.h"

#include "linear_system/LinearSystem.h"

#include <Kokkos_Core.hpp>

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
  // Kernels are asynchronous: fence before reading a timer.
  Kokkos::Timer timer;
  pre_work();
  for (auto& entry : algMap_) {
    entry.second->execute();
  }
  Kokkos::fence();
  timeExecute_ += timer.seconds();

  timer.reset();
  post_work();
  Kokkos::fence();
  timeLoadComplete_ += timer.seconds();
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
