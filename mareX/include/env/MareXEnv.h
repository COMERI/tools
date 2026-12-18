/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MAREX_ENV_H
#define MAREX_ENV_H

#include <stk_util/parallel/Parallel.hpp>

#include <fstream>
#include <ostream>
#include <string>

// Process-wide environment, as Mare-Nalu's NaluEnv: the communicator and the
// log. marexOutputP0() writes on rank 0 only, to the log file if one is set
// and to std::cout otherwise; on other ranks it discards the output, so
// logging costs nothing there.

namespace mare{

class MareXEnv
{
public:

  static MareXEnv& self();

  // Call once, after MPI is initialized.
  void initialize(stk::ParallelMachine comm, const std::string& logFileName);

  std::ostream& marexOutputP0();

  stk::ParallelMachine parallel_comm() const { return comm_; }

  int parallel_rank() const { return rank_; }

  int parallel_size() const { return size_; }

  MareXEnv(const MareXEnv&) = delete;
  MareXEnv& operator=(const MareXEnv&) = delete;

private:

  MareXEnv() = default;

  stk::ParallelMachine comm_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;

  std::ofstream logFile_;

  // A stream with no buffer: writes to it are dropped.
  std::ostream nullStream_{nullptr};
};

} // namespace mare

#endif
