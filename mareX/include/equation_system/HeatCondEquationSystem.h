/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef HEAT_COND_EQUATION_SYSTEM_H
#define HEAT_COND_EQUATION_SYSTEM_H

#include "equation_system/EquationSystem.h"

#include <stk_mesh/base/Field.hpp>

#include <memory>
#include <string>
#include <vector>

// Heat conduction, rho cp dT/dt = div(k grad T), solved for the temperature
// increment. Interior terms come from pde_contributions (time, diffusion);
// walls are a weak temperature (penalty) or convection, chosen by the wall
// user data.

namespace mare{

class HeatCondEquationSystem : public EquationSystem
{
public:

  HeatCondEquationSystem(Realm& realm, const EquationSystemOptions& options);

  ~HeatCondEquationSystem() override;

  void register_nodal_fields(const stk::mesh::PartVector& parts) override;

  void register_wall_bc_fields(
    stk::mesh::Part& part,
    const WallBoundaryConditionOptions& bc) override;

  void register_interior_algorithm(stk::mesh::Part* part) override;

  void register_wall_bc(
    stk::mesh::Part* part,
    const WallBoundaryConditionOptions& bc) override;

  void solve_and_update() override;

private:

  // Interior terms of the temperature equation.
  std::vector<std::string> terms_;

  stk::mesh::Field<double>* temperature_ = nullptr;
  stk::mesh::Field<double>* tTmp_ = nullptr;
  stk::mesh::Field<double>* conductivity_ = nullptr;
  stk::mesh::Field<double>* density_ = nullptr;
  stk::mesh::Field<double>* specificHeat_ = nullptr;
  stk::mesh::Field<double>* wallTemperature_ = nullptr;
  stk::mesh::Field<double>* heatTransferCoeff_ = nullptr;
  stk::mesh::Field<double>* referenceTemperature_ = nullptr;
};

} // namespace mare

#endif
