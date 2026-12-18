/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "env/MareXEnv.h"

#include <iostream>
#include <stdexcept>

namespace mare{

MareXEnv&
MareXEnv::self()
{
  static MareXEnv env;
  return env;
}

void
MareXEnv::initialize(
  stk::ParallelMachine comm,
  const std::string& logFileName)
{
  comm_ = comm;
  rank_ = stk::parallel_machine_rank(comm);
  size_ = stk::parallel_machine_size(comm);

  // Only rank 0 opens the log.
  if (rank_ == 0 && !logFileName.empty()) {
    logFile_.open(logFileName);
    if (!logFile_) {
      throw std::runtime_error("MareXEnv: cannot open log file " + logFileName);
    }
  }
}

std::ostream&
MareXEnv::marexOutputP0()
{
  if (rank_ != 0) {
    return nullStream_;
  }
  return logFile_.is_open() ? static_cast<std::ostream&>(logFile_) : std::cout;
}

} // namespace mare
