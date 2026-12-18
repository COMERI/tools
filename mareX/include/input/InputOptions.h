/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef INPUT_OPTIONS_H
#define INPUT_OPTIONS_H

#include <map>
#include <ostream>
#include <string>
#include <vector>

// The parsed input file. Plain data: the classes that build the simulation
// read these structs and never see YAML.

namespace mare{

struct LinearSolverOptions
{
  std::string name;
  std::string method;          // Belos solver
  std::string preconditioner;  // Ifpack2 relaxation type, e.g. Jacobi
  double tolerance = 1.0e-12;
  int maxIterations = 100;
  int kspace = 50;             // Krylov space size (GMRES restart)
  int outputLevel = 0;
};

struct EquationSystemOptions
{
  std::string type;            // e.g. HeatConduction
  std::string name;
  int maxIterations = 1;
  double convergenceTolerance = 1.0e-5;
};

struct InitialConditionOptions
{
  std::string name;
  std::vector<std::string> targetNames;
  std::map<std::string, double> values;  // field name to constant value
};

struct MaterialPropertyOptions
{
  std::vector<std::string> targetNames;
  std::map<std::string, double> constants;  // property name to value
};

struct WallBoundaryConditionOptions
{
  std::string name;
  std::string type;            // temperature or convection, from the user data
  std::vector<std::string> targetNames;
  std::map<std::string, double> userData;
};

struct OutputOptions
{
  std::string fileName;
  int frequency = 1;
  std::vector<std::string> variables;
};

struct RealmOptions
{
  std::string name;
  std::string meshFile;
  std::string equationSystemsName;
  int nonlinearIterations = 1;
  std::map<std::string, std::string> solverSpecification;  // dof to solver
  std::vector<EquationSystemOptions> systems;
  std::vector<InitialConditionOptions> initialConditions;
  MaterialPropertyOptions materialProperties;
  std::map<std::string, std::vector<std::string>> pdeContributions;  // dof to terms
  std::vector<WallBoundaryConditionOptions> wallBoundaryConditions;
  OutputOptions output;
};

struct TimeIntegratorOptions
{
  std::string name;
  double startTime = 0.0;
  int startStepCount = 0;
  int numSteps = 0;
  double timeStep = 0.0;
  std::vector<std::string> realmNames;
};

struct SimulationOptions
{
  std::string name;
  std::vector<LinearSolverOptions> linearSolvers;
  std::vector<RealmOptions> realms;
  TimeIntegratorOptions timeIntegrator;
};

// Parse an input file or input text. Unknown keys, missing required keys and
// unsupported values throw std::runtime_error naming the key and its line.
SimulationOptions parse_input_file(const std::string& fileName);

SimulationOptions parse_input_string(const std::string& text);

// Print the options in input order, for the log.
void print_options(std::ostream& os, const SimulationOptions& options);

} // namespace mare

#endif
