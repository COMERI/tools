/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "env/MareXEnv.h"
#include "input/InputOptions.h"
#include "simulation/Simulation.h"

#include <Kokkos_Core.hpp>

#include <stk_util/parallel/Parallel.hpp>

#include <chrono>
#include <exception>
#include <iostream>
#include <string>

// MareX: mpirun -np <n> mare -i <input file> [-o <log file>]

namespace{

void usage(std::ostream& os)
{
  os << "usage: mare -i <input file> [-o <log file>]" << std::endl;
}

} // namespace

int
main(int argc, char** argv)
{
  stk::ParallelMachine comm = stk::parallel_machine_init(&argc, &argv);
  Kokkos::initialize(argc, argv);

  int result = 0;

  {
    const int myRank = stk::parallel_machine_rank(comm);

    // Command line.
    std::string inputFile;
    std::string logFile;
    for (int k = 1; k < argc; ++k) {
      const std::string arg = argv[k];
      if (arg == "-i" && k + 1 < argc) {
        inputFile = argv[++k];
      }
      else if (arg == "-o" && k + 1 < argc) {
        logFile = argv[++k];
      }
    }

    if (inputFile.empty()) {
      if (myRank == 0) {
        usage(std::cerr);
      }
      result = 1;
    }
    else {
      try {
        mare::MareXEnv& env = mare::MareXEnv::self();
        env.initialize(comm, logFile);
        std::ostream& log = env.marexOutputP0();

        log << "MareX: " << inputFile << " on " << env.parallel_size()
            << " rank(s)" << std::endl;

        const auto start = std::chrono::steady_clock::now();

        const mare::SimulationOptions options =
          mare::parse_input_file(inputFile);
        mare::print_options(log, options);

        mare::Simulation simulation(comm, options);
        simulation.initialize();
        simulation.run();

        const double elapsed =
          std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        log << "MareX: done in " << std::defaultfloat << elapsed << " s"
            << std::endl;
      }
      catch (const std::exception& e) {
        // Every rank reports, since an error may occur on one rank only.
        std::cerr << "MareX error (rank " << myRank << "): " << e.what()
                  << std::endl;
        if (myRank == 0) {
          mare::MareXEnv::self().marexOutputP0()
            << "MareX error: " << e.what() << std::endl;
        }
        // Other ranks may be waiting in a collective, so stop them all.
        if (stk::parallel_machine_size(comm) > 1) {
          MPI_Abort(comm, 1);
        }
        result = 1;
      }
    }
  }

  Kokkos::finalize();
  stk::parallel_machine_finalize();

  return result;
}
