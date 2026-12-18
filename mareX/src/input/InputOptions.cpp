/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "input/InputOptions.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <set>
#include <stdexcept>

namespace mare{
namespace{

// Line of a node in the input, counted from 1.
std::string line_of(const YAML::Node& node)
{
  return "line " + std::to_string(node.Mark().line + 1);
}

[[noreturn]] void input_error(
  const YAML::Node& node,
  const std::string& where,
  const std::string& message)
{
  throw std::runtime_error(
    "input error in " + where + " (" + line_of(node) + "): " + message);
}

// The node must be a map whose keys are all in allowed.
void check_keys(
  const YAML::Node& node,
  const std::string& where,
  const std::set<std::string>& allowed)
{
  if (!node.IsMap()) {
    input_error(node, where, "expected a map");
  }
  for (const auto& entry : node) {
    const std::string key = entry.first.as<std::string>();
    if (allowed.count(key) == 0) {
      input_error(entry.first, where, "unknown key '" + key + "'");
    }
  }
}

template <typename T>
T required(
  const YAML::Node& node,
  const std::string& key,
  const std::string& where)
{
  if (!node[key]) {
    input_error(node, where, "missing key '" + key + "'");
  }
  try {
    return node[key].as<T>();
  }
  catch (const YAML::Exception&) {
    input_error(node[key], where, "bad value for '" + key + "'");
  }
}

template <typename T>
T optional(
  const YAML::Node& node,
  const std::string& key,
  const T& fallback,
  const std::string& where)
{
  return node[key] ? required<T>(node, key, where) : fallback;
}

// An accepted key whose only supported value is expected.
template <typename T>
void require_value(
  const YAML::Node& node,
  const std::string& key,
  const T& expected,
  const std::string& where)
{
  if (node[key] && required<T>(node, key, where) != expected) {
    input_error(node[key], where,
                "'" + key + "' has a value that is not supported yet");
  }
}

// A target name is one part or a list of parts.
std::vector<std::string> target_names(
  const YAML::Node& node,
  const std::string& where)
{
  const YAML::Node target = node["target_name"];
  if (!target) {
    input_error(node, where, "missing key 'target_name'");
  }
  if (target.IsSequence()) {
    return target.as<std::vector<std::string>>();
  }
  return {target.as<std::string>()};
}

// A map of names to numbers.
std::map<std::string, double> numbers(
  const YAML::Node& node,
  const std::string& where)
{
  if (!node.IsMap()) {
    input_error(node, where, "expected a map of names to values");
  }
  std::map<std::string, double> values;
  for (const auto& entry : node) {
    try {
      values[entry.first.as<std::string>()] = entry.second.as<double>();
    }
    catch (const YAML::Exception&) {
      input_error(entry.second, where, "expected a number");
    }
  }
  return values;
}

// A list entry that is a map with a single key, e.g. "- HeatConduction: {...}".
std::pair<std::string, YAML::Node> single_entry(
  const YAML::Node& node,
  const std::string& where)
{
  if (!node.IsMap() || node.size() != 1) {
    input_error(node, where, "expected a single-key entry");
  }
  const auto entry = node.begin();
  return {entry->first.as<std::string>(), entry->second};
}

LinearSolverOptions parse_linear_solver(const YAML::Node& node)
{
  const std::string where = "linear_solvers";
  check_keys(node, where,
             {"name", "type", "method", "preconditioner", "tolerance",
              "max_iterations", "kspace", "output_level"});
  require_value<std::string>(node, "type", "tpetra", where);

  LinearSolverOptions options;
  options.name = required<std::string>(node, "name", where);
  options.method = required<std::string>(node, "method", where);
  // Input names to Ifpack2 relaxation types.
  const std::map<std::string, std::string> relaxation = {
    {"jacobi", "Jacobi"},
    {"gauss_seidel", "Gauss-Seidel"},
    {"symmetric_gauss_seidel", "Symmetric Gauss-Seidel"}};
  const std::string preconditioner =
    required<std::string>(node, "preconditioner", where);
  const auto it = relaxation.find(preconditioner);
  if (it == relaxation.end()) {
    input_error(node["preconditioner"], where,
                "preconditioner must be jacobi, gauss_seidel or "
                "symmetric_gauss_seidel");
  }
  options.preconditioner = it->second;
  options.tolerance = optional(node, "tolerance", options.tolerance, where);
  options.maxIterations =
    optional(node, "max_iterations", options.maxIterations, where);
  options.kspace = optional(node, "kspace", options.kspace, where);
  options.outputLevel = optional(node, "output_level", options.outputLevel, where);
  return options;
}

void parse_equation_systems(const YAML::Node& node, RealmOptions& realm)
{
  const std::string where = "equation_systems";
  check_keys(node, where,
             {"name", "max_iterations", "solver_system_specification",
              "systems"});

  realm.equationSystemsName = required<std::string>(node, "name", where);
  realm.nonlinearIterations =
    optional(node, "max_iterations", realm.nonlinearIterations, where);
  realm.solverSpecification =
    required<std::map<std::string, std::string>>(
      node, "solver_system_specification", where);

  const YAML::Node systems = node["systems"];
  if (!systems || !systems.IsSequence()) {
    input_error(node, where, "missing list 'systems'");
  }
  for (const YAML::Node& entry : systems) {
    const auto [type, body] = single_entry(entry, "systems");
    if (type != "HeatConduction") {
      input_error(entry, "systems", "unknown equation system '" + type + "'");
    }
    check_keys(body, type, {"name", "max_iterations", "convergence_tolerance"});

    EquationSystemOptions system;
    system.type = type;
    system.name = required<std::string>(body, "name", type);
    system.maxIterations =
      optional(body, "max_iterations", system.maxIterations, type);
    system.convergenceTolerance =
      optional(body, "convergence_tolerance", system.convergenceTolerance, type);
    realm.systems.push_back(system);
  }
}

InitialConditionOptions parse_initial_condition(const YAML::Node& node)
{
  const std::string where = "initial_conditions";
  check_keys(node, where, {"constant", "target_name", "value"});

  InitialConditionOptions options;
  options.name = required<std::string>(node, "constant", where);
  options.targetNames = target_names(node, where);
  options.values = numbers(node["value"], where);
  return options;
}

MaterialPropertyOptions parse_material_properties(const YAML::Node& node)
{
  const std::string where = "material_properties";
  check_keys(node, where, {"target_name", "specifications"});

  MaterialPropertyOptions options;
  options.targetNames = target_names(node, where);
  for (const YAML::Node& spec : node["specifications"]) {
    check_keys(spec, where, {"name", "type", "value"});
    require_value<std::string>(spec, "type", "constant", where);
    options.constants[required<std::string>(spec, "name", where)] =
      required<double>(spec, "value", where);
  }
  return options;
}

void parse_solution_options(const YAML::Node& node, RealmOptions& realm)
{
  const std::string where = "solution_options";
  check_keys(node, where, {"name", "options"});

  for (const YAML::Node& entry : node["options"]) {
    const auto [option, body] = single_entry(entry, where);
    if (option != "pde_contributions") {
      input_error(entry, where, "unknown option '" + option + "'");
    }
    realm.pdeContributions =
      body.as<std::map<std::string, std::vector<std::string>>>();
  }
}

// The value of wall_boundary_condition is a name, as in Mare-Nalu; the type
// follows from the user data.
WallBoundaryConditionOptions parse_wall_bc(const YAML::Node& node)
{
  const std::string where = "boundary_conditions";
  check_keys(node, where,
             {"wall_boundary_condition", "target_name", "wall_user_data"});

  WallBoundaryConditionOptions options;
  options.name = required<std::string>(node, "wall_boundary_condition", where);
  options.targetNames = target_names(node, where);
  options.userData = numbers(node["wall_user_data"], where);

  const std::set<std::string> keys = [&] {
    std::set<std::string> k;
    for (const auto& entry : options.userData) {
      k.insert(entry.first);
    }
    return k;
  }();

  if (keys == std::set<std::string>{"temperature"}) {
    options.type = "temperature";
  }
  else if (keys == std::set<std::string>{"heat_transfer_coefficient",
                                         "reference_temperature"}) {
    options.type = "convection";
  }
  else {
    input_error(node["wall_user_data"], where,
                "wall_user_data must be 'temperature', or "
                "'heat_transfer_coefficient' and 'reference_temperature'");
  }
  return options;
}

OutputOptions parse_output(const YAML::Node& node)
{
  const std::string where = "output";
  check_keys(node, where,
             {"output_data_base_name", "output_frequency", "output_node_set",
              "output_variables"});
  require_value(node, "output_node_set", false, where);

  OutputOptions options;
  options.fileName = required<std::string>(node, "output_data_base_name", where);
  options.frequency = optional(node, "output_frequency", options.frequency, where);
  options.variables =
    required<std::vector<std::string>>(node, "output_variables", where);
  return options;
}

RealmOptions parse_realm(const YAML::Node& node)
{
  const std::string where = "realms";
  check_keys(node, where,
             {"name", "mesh", "use_edges", "equation_systems",
              "initial_conditions", "material_properties", "solution_options",
              "boundary_conditions", "output"});
  require_value(node, "use_edges", false, where);

  RealmOptions realm;
  realm.name = required<std::string>(node, "name", where);
  realm.meshFile = required<std::string>(node, "mesh", where);

  if (!node["equation_systems"]) {
    input_error(node, where, "missing key 'equation_systems'");
  }
  parse_equation_systems(node["equation_systems"], realm);

  for (const YAML::Node& ic : node["initial_conditions"]) {
    realm.initialConditions.push_back(parse_initial_condition(ic));
  }
  if (node["material_properties"]) {
    realm.materialProperties =
      parse_material_properties(node["material_properties"]);
  }
  if (node["solution_options"]) {
    parse_solution_options(node["solution_options"], realm);
  }
  for (const YAML::Node& bc : node["boundary_conditions"]) {
    realm.wallBoundaryConditions.push_back(parse_wall_bc(bc));
  }
  if (node["output"]) {
    realm.output = parse_output(node["output"]);
  }
  return realm;
}

TimeIntegratorOptions parse_time_integrators(const YAML::Node& node)
{
  const std::string where = "Time_Integrators";
  if (!node.IsSequence() || node.size() != 1) {
    input_error(node, where, "expected one time integrator");
  }
  const auto [type, body] = single_entry(node[0], where);
  if (type != "StandardTimeIntegrator") {
    input_error(node[0], where, "unknown time integrator '" + type + "'");
  }
  check_keys(body, type,
             {"name", "start_time", "termination_step_count", "time_step",
              "time_stepping_type", "time_step_count", "second_order_accuracy",
              "realms"});
  require_value<std::string>(body, "time_stepping_type", "fixed", type);
  require_value(body, "second_order_accuracy", false, type);

  TimeIntegratorOptions options;
  options.name = required<std::string>(body, "name", type);
  options.startTime = optional(body, "start_time", options.startTime, type);
  options.startStepCount =
    optional(body, "time_step_count", options.startStepCount, type);
  options.numSteps = required<int>(body, "termination_step_count", type);
  options.timeStep = required<double>(body, "time_step", type);
  options.realmNames = required<std::vector<std::string>>(body, "realms", type);
  return options;
}

SimulationOptions parse_root(const YAML::Node& root)
{
  const std::string where = "the input file";
  check_keys(root, where,
             {"Simulation", "linear_solvers", "realms", "Time_Integrators"});

  SimulationOptions options;

  const YAML::Node simulation = root["Simulation"];
  if (simulation) {
    check_keys(simulation, "Simulation", {"name"});
    options.name = required<std::string>(simulation, "name", "Simulation");
  }

  for (const YAML::Node& solver : root["linear_solvers"]) {
    options.linearSolvers.push_back(parse_linear_solver(solver));
  }

  if (!root["realms"] || !root["realms"].IsSequence()) {
    input_error(root, where, "missing list 'realms'");
  }
  for (const YAML::Node& realm : root["realms"]) {
    options.realms.push_back(parse_realm(realm));
  }

  if (!root["Time_Integrators"]) {
    input_error(root, where, "missing key 'Time_Integrators'");
  }
  options.timeIntegrator = parse_time_integrators(root["Time_Integrators"]);

  // Names that refer to other entries must exist.
  for (const RealmOptions& realm : options.realms) {
    for (const auto& [dof, solverName] : realm.solverSpecification) {
      const bool found =
        std::any_of(options.linearSolvers.begin(), options.linearSolvers.end(),
                    [&](const LinearSolverOptions& s) { return s.name == solverName; });
      if (!found) {
        throw std::runtime_error(
          "input error: realm " + realm.name + " asks for linear solver '"
          + solverName + "' for " + dof + ", which is not defined");
      }
    }
  }
  for (const std::string& realmName : options.timeIntegrator.realmNames) {
    const bool found =
      std::any_of(options.realms.begin(), options.realms.end(),
                  [&](const RealmOptions& r) { return r.name == realmName; });
    if (!found) {
      throw std::runtime_error(
        "input error: the time integrator names realm '" + realmName
        + "', which is not defined");
    }
  }

  return options;
}

void print_names(std::ostream& os, const std::vector<std::string>& names)
{
  for (std::size_t k = 0; k < names.size(); ++k) {
    os << (k == 0 ? "" : ", ") << names[k];
  }
}

void print_numbers(std::ostream& os, const std::map<std::string, double>& values)
{
  bool first = true;
  for (const auto& [name, value] : values) {
    os << (first ? "" : ", ") << name << " = " << value;
    first = false;
  }
}

} // namespace

SimulationOptions parse_input_file(const std::string& fileName)
{
  YAML::Node root;
  try {
    root = YAML::LoadFile(fileName);
  }
  catch (const YAML::Exception& e) {
    throw std::runtime_error(
      "input error: cannot read " + fileName + ": " + e.what());
  }
  return parse_root(root);
}

SimulationOptions parse_input_string(const std::string& text)
{
  return parse_root(YAML::Load(text));
}

void print_options(std::ostream& os, const SimulationOptions& options)
{
  os << "Simulation: " << options.name << "\n";

  for (const LinearSolverOptions& s : options.linearSolvers) {
    os << "  linear solver " << s.name << ": " << s.method << " + "
       << s.preconditioner << ", tolerance " << s.tolerance
       << ", max iterations " << s.maxIterations << ", kspace " << s.kspace
       << "\n";
  }

  for (const RealmOptions& r : options.realms) {
    os << "  realm " << r.name << ": mesh " << r.meshFile << "\n";
    os << "    equation systems " << r.equationSystemsName
       << ", nonlinear iterations " << r.nonlinearIterations << "\n";
    for (const EquationSystemOptions& e : r.systems) {
      os << "      " << e.type << " " << e.name << ": max iterations "
         << e.maxIterations << ", tolerance " << e.convergenceTolerance << "\n";
    }
    for (const auto& [dof, solver] : r.solverSpecification) {
      os << "      " << dof << " solved with " << solver << "\n";
    }
    for (const auto& [dof, terms] : r.pdeContributions) {
      os << "      " << dof << " terms: ";
      print_names(os, terms);
      os << "\n";
    }
    for (const InitialConditionOptions& ic : r.initialConditions) {
      os << "    initial condition " << ic.name << " on ";
      print_names(os, ic.targetNames);
      os << ": ";
      print_numbers(os, ic.values);
      os << "\n";
    }
    os << "    material properties on ";
    print_names(os, r.materialProperties.targetNames);
    os << ": ";
    print_numbers(os, r.materialProperties.constants);
    os << "\n";
    for (const WallBoundaryConditionOptions& bc : r.wallBoundaryConditions) {
      os << "    wall " << bc.name << " (" << bc.type << ") on ";
      print_names(os, bc.targetNames);
      os << ": ";
      print_numbers(os, bc.userData);
      os << "\n";
    }
    os << "    output " << r.output.fileName << " every " << r.output.frequency
       << " steps: ";
    print_names(os, r.output.variables);
    os << "\n";
  }

  const TimeIntegratorOptions& t = options.timeIntegrator;
  os << "  time integrator " << t.name << ": " << t.numSteps << " steps of "
     << t.timeStep << " from t = " << t.startTime << ", realms ";
  print_names(os, t.realmNames);
  os << "\n";
}

} // namespace mare
