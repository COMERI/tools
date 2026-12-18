/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "simulation/TimeIntegrator.h"

#include "env/MareXEnv.h"
#include "simulation/Realm.h"

#include <iomanip>
#include <utility>

namespace mare{

TimeIntegrator::TimeIntegrator(
  const TimeIntegratorOptions& options,
  std::vector<Realm*> realms)
  : options_(options),
    realms_(std::move(realms))
{
  // nothing to do
}

void
TimeIntegrator::run()
{
  std::ostream& log = MareXEnv::self().marexOutputP0();

  double time = options_.startTime;
  const int firstStep = options_.startStepCount + 1;
  const int lastStep = options_.startStepCount + options_.numSteps;

  for (int step = firstStep; step <= lastStep; ++step) {

    time += options_.timeStep;

    log << "step " << step << ", time " << std::scientific
        << std::setprecision(6) << time << std::endl;

    double meanNorm = 0.0;
    for (Realm* realm : realms_) {
      realm->advance();
      meanNorm += realm->provide_mean_norm();
    }
    meanNorm /= realms_.empty() ? 1.0 : realms_.size();

    // Compared against a gold file by the regression tests.
    log << "Mean System Norm: " << std::setprecision(16) << meanNorm << " "
        << step << " " << time << std::endl;

    for (Realm* realm : realms_) {
      realm->output(step, time);
      realm->update_states();
    }
  }
}

} // namespace mare
