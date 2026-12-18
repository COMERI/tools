/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef EQUATION_SYSTEM_H
#define EQUATION_SYSTEM_H

#include "input/InputOptions.h"

#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>

#include <iosfwd>
#include <memory>
#include <string>

// One set of equations and its linear system. The base owns the linear
// system, its solver algorithm driver, the node-to-row field and the
// nonlinear iterations; a derived system declares its fields (its solution
// through register_solution) and registers its algorithms on driver_. The
// Realm calls the methods in this order:
//   before the mesh is populated:
//     register_nodal_fields(parts)          interior parts
//     register_wall_bc_fields(part, bc)     each wall sideblock
//   after:
//     initialize_linear_system()
//     register_interior_algorithm(part)     each interior part
//     register_wall_bc(part, bc)            each wall sideblock
//     initialize_connectivity()
//   each time step:
//     solve_and_update()
//     provide_norm()                        for the log and regression tests

namespace mare{

class LinearSystem;
class Realm;
class SolverAlgDriver;

class EquationSystem
{
public:

  EquationSystem(Realm& realm, const EquationSystemOptions& options);

  virtual ~EquationSystem();

  virtual void register_nodal_fields(const stk::mesh::PartVector& parts) = 0;

  virtual void register_wall_bc_fields(
    stk::mesh::Part& part,
    const WallBoundaryConditionOptions& bc) = 0;

  // The linear system on the local ids' nodes, and its driver.
  void initialize_linear_system();

  virtual void register_interior_algorithm(stk::mesh::Part* part) = 0;

  virtual void register_wall_bc(
    stk::mesh::Part* part,
    const WallBoundaryConditionOptions& bc) = 0;

  void initialize_connectivity();

  // The system's nonlinear iterations for this time step: assemble the
  // residual, solve for the increment, solution += increment.
  virtual void solve_and_update();

  // The residual norm at the first nonlinear iteration of the last step.
  double provide_norm() const { return firstResidualNorm_; }

  const std::string& name() const { return options_.name; }

  // Wall time (s) of solve_and_update, timed by the caller (it may be
  // overridden), accumulated over the run.
  void add_time_solve_and_update(const double seconds)
  {
    timeSolveAndUpdate_ += seconds;
  }

  // Min, average and max over the ranks of each timer, to the log; collective.
  void dump_timers(std::ostream& log) const;

protected:

  Realm& realm_;

  const EquationSystemOptions options_;

  std::string dofName_;

  stk::mesh::Field<double>* solution_ = nullptr;

  stk::mesh::Field<double>* increment_ = nullptr;

  stk::mesh::Field<int>* localIds_ = nullptr;

  std::unique_ptr<LinearSystem> linsys_;

  std::unique_ptr<SolverAlgDriver> driver_;

  double firstResidualNorm_ = 0.0;

  double timeSolveAndUpdate_ = 0.0;

  double timeAssemble_ = 0.0;

  double timeSolve_ = 0.0;

  // The solution and increment fields of the dof; declares <dofName>_local_ids
  // (row and column local ids) on the parts.
  void register_solution(
    const std::string& dofName,
    stk::mesh::Field<double>& solution,
    stk::mesh::Field<double>& increment,
    const stk::mesh::PartVector& parts);
};

} // namespace mare

#endif
