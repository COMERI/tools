/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/EquationSystem.h"

#include "algorithm/SolverAlgDriver.h"
#include "env/MareXEnv.h"
#include "linear_system/LinearSystem.h"
#include "simulation/Realm.h"

#include <Teuchos_DefaultMpiComm.hpp>

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpFieldBLAS.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stk_util/parallel/ParallelReduce.hpp>

#include <iomanip>
#include <ostream>

namespace mare{

EquationSystem::EquationSystem(
  Realm& realm,
  const EquationSystemOptions& options)
  : realm_(realm),
    options_(options)
{
}

EquationSystem::~EquationSystem() = default;

void
EquationSystem::register_solution(
  const std::string& dofName,
  stk::mesh::Field<double>& solution,
  stk::mesh::Field<double>& increment,
  const stk::mesh::PartVector& parts)
{
  dofName_ = dofName;
  solution_ = &solution;
  increment_ = &increment;
  localIds_ = &realm_.meta().declare_field<int>(
    stk::topology::NODE_RANK, dofName + "_local_ids");
  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*localIds_, *part, 2, nullptr);
  }
}

void
EquationSystem::initialize_linear_system()
{
  Teuchos::RCP<const Teuchos::Comm<int>> comm =
    Teuchos::rcp(new Teuchos::MpiComm<int>(realm_.bulk().parallel()));

  linsys_ = std::make_unique<LinearSystem>(realm_.bulk(), *localIds_, comm);
  linsys_->register_nodes(stk::mesh::selectField(*localIds_));

  driver_ = std::make_unique<SolverAlgDriver>(realm_.bulk(), *linsys_);
}

void
EquationSystem::initialize_connectivity()
{
  driver_->initialize_connectivity();
}

void
EquationSystem::solve_and_update()
{
  std::ostream& log = MareXEnv::self().marexOutputP0();
  const LinearSolverOptions& solver = realm_.linear_solver(dofName_);

  LinearSystem::MultiVector x(linsys_->owned_map(), 1);

  for (int k = 0; k < options_.maxIterations; ++k) {

    // Assemble the residual at the current solution.
    Kokkos::Timer timer;
    driver_->execute();
    timeAssemble_ += timer.seconds();

    Teuchos::Array<double> residualNorm(1);
    linsys_->rhs()->norm2(residualNorm());

    if (k == 0) {
      firstResidualNorm_ = residualNorm[0];
    }

    // Converged: no further iterations. The first iteration always solves, so
    // every step updates against the true residual.
    if (k > 0 && residualNorm[0] < options_.convergenceTolerance) {
      log << "  " << name() << " iteration " << k + 1 << ": |R| "
          << std::scientific << std::setprecision(4) << residualNorm[0]
          << ", converged" << std::endl;
      break;
    }

    // Solve for the increment, starting from zero.
    x.putScalar(0.0);
    int numIterations = 0;
    timer.reset();
    const bool converged =
      linsys_->solve(x, solver.method, solver.preconditioner, solver.tolerance,
                     solver.maxIterations, numIterations, solver.kspace);
    Kokkos::fence();
    timeSolve_ += timer.seconds();

    log << "  " << name() << " iteration " << k + 1 << ": |R| "
        << std::scientific << std::setprecision(4) << residualNorm[0]
        << ", linear its " << numIterations
        << (converged ? "" : " (linear solve not converged)") << std::endl;

    // solution += increment, on the device.
    linsys_->copy_tpetra_to_stk(x, *increment_);
    stk::mesh::field_axpy<stk::ngp::DeviceSpace>(
      1.0, *increment_, *solution_, stk::mesh::selectField(*solution_));
  }
}

void
EquationSystem::dump_timers(std::ostream& log) const
{
  const stk::ParallelMachine comm = realm_.bulk().parallel();
  const int numRanks = realm_.bulk().parallel_size();

  const std::pair<const char*, double> timers[] = {
    {"solve_and_update", timeSolveAndUpdate_},
    {"assemble", timeAssemble_},
    {"  execute", driver_->time_execute()},
    {"  load_complete", driver_->time_load_complete()},
    {"solve", timeSolve_}};

  log << "  " << name() << " (s)           min          avg          max"
      << std::endl;
  for (const auto& [label, local] : timers) {
    double minTime = 0.0, maxTime = 0.0, sumTime = 0.0;
    stk::all_reduce_min(comm, &local, &minTime, 1);
    stk::all_reduce_max(comm, &local, &maxTime, 1);
    stk::all_reduce_sum(comm, &local, &sumTime, 1);
    log << "    " << std::left << std::setw(18) << label << std::right
        << std::scientific << std::setprecision(4)
        << std::setw(13) << minTime << std::setw(13) << sumTime / numRanks
        << std::setw(13) << maxTime << std::endl;
  }
}

} // namespace mare
