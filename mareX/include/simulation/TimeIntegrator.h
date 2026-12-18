/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TIME_INTEGRATOR_H
#define TIME_INTEGRATOR_H

#include "input/InputOptions.h"

#include <vector>

// Fixed-step time loop over its realms: advance every realm, write output,
// then set the old states for the next step.

namespace mare{

class Realm;

class TimeIntegrator
{
public:

  TimeIntegrator(
    const TimeIntegratorOptions& options,
    std::vector<Realm*> realms);

  void run();

  double start_time() const { return options_.startTime; }

private:

  const TimeIntegratorOptions options_;

  std::vector<Realm*> realms_;
};

} // namespace mare

#endif
