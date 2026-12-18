/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "simulation/Simulation.h"

#include "simulation/Realm.h"
#include "simulation/TimeIntegrator.h"

namespace mare{

Simulation::Simulation(
  stk::ParallelMachine comm,
  const SimulationOptions& options)
  : options_(options)
{
  for (const RealmOptions& realm : options_.realms) {
    realms_.push_back(std::make_unique<Realm>(comm, realm, options_));
  }

  // The time integrator advances the realms it names, in its order.
  std::vector<Realm*> integrated;
  for (const std::string& name : options_.timeIntegrator.realmNames) {
    for (auto& realm : realms_) {
      if (realm->name() == name) {
        integrated.push_back(realm.get());
      }
    }
  }

  timeIntegrator_ =
    std::make_unique<TimeIntegrator>(options_.timeIntegrator, integrated);
}

Simulation::~Simulation() = default;

void
Simulation::initialize()
{
  for (auto& realm : realms_) {
    realm->setup();
  }
  for (auto& realm : realms_) {
    realm->initialize(timeIntegrator_->start_time());
  }
}

void
Simulation::run()
{
  timeIntegrator_->run();

  for (auto& realm : realms_) {
    realm->dump_timers();
  }
}

} // namespace mare
