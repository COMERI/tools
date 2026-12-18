/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef REALM_H
#define REALM_H

#include "input/InputOptions.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Part.hpp>

#include <memory>
#include <string>
#include <utility>
#include <vector>

// The physics on one mesh: equation systems, material properties, initial
// and boundary conditions, and output. The interior parts are the material
// property targets; the wall parts are the sideblocks of the boundary
// condition targets. The realm owns the dual nodal volume, for lumped
// projections such as nodal gradients.

namespace mare{

class EquationSystem;
class InitialCondition;
class MaterialProperty;
class Mesh;

class Realm
{
public:

  Realm(
    stk::ParallelMachine comm,
    const RealmOptions& options,
    const SimulationOptions& simulation);

  ~Realm();

  // Read the mesh metadata and declare every field.
  void setup();

  // Populate the mesh; set the geometry, properties and initial conditions;
  // register the algorithms and build the linear systems; write the initial
  // output.
  void initialize(const double startTime);

  // The nonlinear iterations of one time step.
  void advance();

  // Mean of the equation systems' norms.
  double provide_mean_norm() const;

  // Timers of each equation system, to the log; collective.
  void dump_timers();

  // Old states for the next step: N = NP1 for every two-state field.
  void update_states();

  // Output if the step is a multiple of the output frequency.
  void output(const int step, const double time);

  const std::string& name() const { return options_.name; }

  const RealmOptions& options() const { return options_; }

  const LinearSolverOptions& linear_solver(const std::string& dof) const;

  double time_step() const { return simulation_.timeIntegrator.timeStep; }

  stk::mesh::MetaData& meta();

  stk::mesh::BulkData& bulk();

  stk::mesh::Field<double>& coordinates();

private:

  stk::ParallelMachine comm_;

  const RealmOptions options_;

  const SimulationOptions& simulation_;

  std::unique_ptr<Mesh> mesh_;

  std::vector<std::unique_ptr<EquationSystem>> systems_;

  std::vector<std::unique_ptr<MaterialProperty>> materialProperties_;

  std::vector<std::unique_ptr<InitialCondition>> initialConditions_;

  stk::mesh::PartVector interiorParts_;

  // Each wall sideblock and its boundary condition.
  std::vector<std::pair<stk::mesh::Part*, const WallBoundaryConditionOptions*>>
    wallSideBlocks_;

  stk::mesh::Field<double>* dualNodalVolume_ = nullptr;

  stk::mesh::Part& get_part(const std::string& name);

  stk::mesh::PartVector get_parts(const std::vector<std::string>& names);

  // setup(): before the mesh is populated.
  void create_mesh();
  void setup_parts();
  void setup_nodal_fields();
  void setup_bc_fields();
  void setup_property();
  void setup_initial_conditions();

  // initialize(): after the mesh is populated.
  void populate_mesh();
  void compute_geometry();
  void evaluate_properties();
  void populate_initial_conditions();
  void initialize_linear_systems();
  void setup_interior_algorithms();
  void setup_bc();
  void initialize_connectivity();
  void create_output_mesh(const double startTime);
};

} // namespace mare

#endif
