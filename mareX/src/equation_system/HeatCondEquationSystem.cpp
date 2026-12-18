/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/HeatCondEquationSystem.h"

#include "algorithm/AlgorithmType.h"
#include "algorithm/SolverAlgDriver.h"
#include "diffusion/AssembleConvectionScsWallAlg.h"
#include "diffusion/AssembleDiffusionScsElemAlg.h"
#include "diffusion/AssembleDiffusionScsPenaltyWallAlg.h"
#include "element/TopologyTraits.h"
#include "simulation/Realm.h"
#include "time/AssembleHeatCondTimeScvElemAlg.h"

#include <stk_mesh/base/NgpFieldBLAS.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stdexcept>

namespace mare{
namespace{

// Penalty factor of the weak wall temperature, as in Mare-Nalu.
constexpr double penaltyFactor = 2.0;

} // namespace

HeatCondEquationSystem::HeatCondEquationSystem(
  Realm& realm,
  const EquationSystemOptions& options)
  : EquationSystem(realm, options)
{
  const auto& contributions = realm_.options().pdeContributions;
  const auto it = contributions.find("temperature");
  if (it == contributions.end()) {
    throw std::runtime_error(
      "HeatConduction " + name() + ": pde_contributions needs temperature");
  }
  terms_ = it->second;

  int numTimeTerms = 0;
  for (const std::string& term : terms_) {
    if (term == "time" || term == "lumped_time") {
      ++numTimeTerms;
    }
    else if (term != "diffusion") {
      throw std::runtime_error(
        "HeatConduction " + name() + ": unknown temperature term " + term);
    }
  }
  if (numTimeTerms > 1) {
    throw std::runtime_error(
      "HeatConduction " + name() + ": one of time and lumped_time only");
  }
}

HeatCondEquationSystem::~HeatCondEquationSystem() = default;

void
HeatCondEquationSystem::register_nodal_fields(const stk::mesh::PartVector& parts)
{
  stk::mesh::MetaData& meta = realm_.meta();

  temperature_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "temperature", 2);
  tTmp_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "tTmp");
  conductivity_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "thermal_conductivity");
  density_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "density");
  specificHeat_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "specific_heat");

  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*temperature_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*tTmp_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*conductivity_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*density_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*specificHeat_, *part, nullptr);
  }

  register_solution("temperature", *temperature_, *tTmp_, parts);
}

void
HeatCondEquationSystem::register_wall_bc_fields(
  stk::mesh::Part& part,
  const WallBoundaryConditionOptions& bc)
{
  stk::mesh::MetaData& meta = realm_.meta();

  if (bc.type == "temperature") {
    // Weak implementation (penalty-based); One value per face integration point.
    wallTemperature_ =
      &meta.declare_field<double>(meta.side_rank(), "wall_temperature");
    stk::mesh::put_field_on_mesh(
      *wallTemperature_, part, num_face_integration_points(part.topology()),
      nullptr);
  }
  else if (bc.type == "convection") {
    // h*(T-Tref) contribution
    heatTransferCoeff_ =
      &meta.declare_field<double>(stk::topology::NODE_RANK,
                                  "heat_transfer_coefficient");
    referenceTemperature_ =
      &meta.declare_field<double>(stk::topology::NODE_RANK,
                                  "reference_temperature");
    stk::mesh::put_field_on_mesh(*heatTransferCoeff_, part, nullptr);
    stk::mesh::put_field_on_mesh(*referenceTemperature_, part, nullptr);
  }
}

void
HeatCondEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  for (const std::string& term : terms_) {
    if (term == "diffusion") {
      driver_->add_algorithm<AssembleDiffusionScsElemAlg>(
        INTERIOR, part, realm_.coordinates(), *temperature_, *conductivity_);
    }
    else if (term == "time" || term == "lumped_time") {
      driver_->add_algorithm<AssembleHeatCondTimeScvElemAlg>(
        INTERIOR, part, realm_.coordinates(), *density_, *specificHeat_,
        *temperature_, realm_.time_step(), term == "lumped_time");
    }
  }
}

void
HeatCondEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& bc)
{
  if (bc.type == "temperature") {
    // Weak implementation (penalty-based); wall temperature set on the device.
    stk::mesh::field_fill<stk::ngp::DeviceSpace>(
      bc.userData.at("temperature"), *wallTemperature_, stk::mesh::Selector(*part));

    driver_->add_algorithm<AssembleDiffusionScsPenaltyWallAlg>(
      WALL, part, realm_.coordinates(), *temperature_, *wallTemperature_,
      *conductivity_, penaltyFactor);
  }
  else if (bc.type == "convection") {
    // h*(T-Tref) contribution; h and Tref set on the device.
    stk::mesh::field_fill<stk::ngp::DeviceSpace>(
      bc.userData.at("heat_transfer_coefficient"), *heatTransferCoeff_,
      stk::mesh::Selector(*part));
    stk::mesh::field_fill<stk::ngp::DeviceSpace>(
      bc.userData.at("reference_temperature"), *referenceTemperature_,
      stk::mesh::Selector(*part));

    driver_->add_algorithm<AssembleConvectionScsWallAlg>(
      WALL, part, realm_.coordinates(), *temperature_, *heatTransferCoeff_,
      *referenceTemperature_);
  }
}

void
HeatCondEquationSystem::solve_and_update()
{
  // Presently calls through to the base class implementation.
  EquationSystem::solve_and_update();
}

} // namespace mare
