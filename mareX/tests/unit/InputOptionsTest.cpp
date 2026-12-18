/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "input/InputOptions.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Parses the heat conduction input and checks values, then checks that a
// misspelled key, an unsupported value and an undefined name are rejected.

namespace{

int failures = 0;

void check(const bool ok, const std::string& what)
{
  if (!ok) {
    std::cout << "FAILED: " << what << std::endl;
    ++failures;
  }
}

// The text must be rejected with a message containing expected.
void check_rejected(const std::string& text, const std::string& expected)
{
  try {
    mare::parse_input_string(text);
    check(false, "accepted input that should fail: " + expected);
  }
  catch (const std::runtime_error& e) {
    const std::string message = e.what();
    check(message.find(expected) != std::string::npos,
          "message '" + message + "' should contain '" + expected + "'");
  }
}

const std::string minimal = R"(
linear_solvers:
  - name: s
    type: tpetra
    method: gmres
    preconditioner: jacobi
realms:
  - name: r
    mesh: m.exo
    equation_systems:
      name: e
      solver_system_specification:
        temperature: s
      systems:
        - HeatConduction:
            name: hc
Time_Integrators:
  - StandardTimeIntegrator:
      name: ti
      termination_step_count: 1
      time_step: 1.0
      realms:
        - r
)";

// minimal with one line replaced.
std::string with(const std::string& from, const std::string& to)
{
  std::string text = minimal;
  text.replace(text.find(from), from.size(), to);
  return text;
}

} // namespace

int
main()
{
  const mare::SimulationOptions options =
    mare::parse_input_file(std::string(MARE_SOURCE_DIR) + "/tests/integrated/cvfemHC/cvfemHC.i");

  mare::print_options(std::cout, options);

  check(options.linearSolvers.size() == 1, "one linear solver");
  check(options.linearSolvers[0].preconditioner == "Jacobi", "Ifpack2 name");
  check(options.linearSolvers[0].tolerance == 1.0e-5, "linear solver tolerance");
  check(options.linearSolvers[0].maxIterations == 50, "linear solver iterations");
  check(options.realms.size() == 1, "one realm");

  const mare::RealmOptions& realm = options.realms[0];
  check(realm.systems.size() == 1 && realm.systems[0].type == "HeatConduction",
        "heat conduction system");
  check(realm.materialProperties.constants.at("specific_heat") == 2.0,
        "specific heat");
  check(realm.wallBoundaryConditions.size() == 2, "two walls");
  check(realm.wallBoundaryConditions[0].type == "temperature", "penalty wall");
  check(realm.wallBoundaryConditions[1].type == "convection", "convection wall");
  check(realm.pdeContributions.at("temperature")
          == std::vector<std::string>{"time", "diffusion"},
        "temperature terms: time, diffusion");
  check(options.timeIntegrator.numSteps == 200, "200 steps");

  // The minimal input parses.
  mare::parse_input_string(minimal);

  check_rejected(with("method: gmres", "methd: gmres"), "unknown key 'methd'");
  check_rejected(with("method: gmres", "method: gmres\n    use_edges: no"),
                 "unknown key 'use_edges'");
  check_rejected(with("preconditioner: jacobi", "preconditioner: ilu"),
                 "preconditioner must be");
  check_rejected(with("temperature: s", "temperature: t"),
                 "linear solver 't'");
  check_rejected(with("        - r\n", "        - q\n"), "realm 'q'");
  check_rejected(with("type: tpetra", "type: epetra"), "not supported yet");

  // PDE terms are read per dof; the terms themselves are checked by the
  // equation system.
  const std::string terms =
    "      systems:\n"
    "        - HeatConduction:\n"
    "            name: hc\n"
    "    solution_options:\n"
    "      name: so\n"
    "      options:\n"
    "        - pde_contributions:\n"
    "            temperature: [time, diffusion]\n";
  const mare::SimulationOptions withTerms = mare::parse_input_string(
    with("      systems:\n        - HeatConduction:\n            name: hc\n",
         terms));
  check(withTerms.realms[0].pdeContributions.at("temperature").size() == 2,
        "pde_contributions in a minimal input");
  check_rejected(
    with("      systems:\n        - HeatConduction:\n            name: hc\n",
         [&] {
           std::string bad = terms;
           bad.replace(bad.find("pde_contributions"), 17, "pde_contribution");
           return bad;
         }()),
    "unknown option 'pde_contribution'");

  std::cout << (failures == 0 ? "PASS" : "FAIL") << std::endl;
  return failures == 0 ? 0 : 1;
}
