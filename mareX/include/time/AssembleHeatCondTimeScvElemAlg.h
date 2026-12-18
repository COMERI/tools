/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_HEAT_COND_TIME_SCV_ELEM_ALG_H
#define ASSEMBLE_HEAT_COND_TIME_SCV_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Assembles the heat conduction time term rho cp dT/dt (backward Euler) into
// the linear system in residual form. At each SCV integration point, owned by
// node n, with volume V_s and shape functions N_c:
//   lhs(n, c) += rho_ip cp_ip V_s N_c / dt
//   rhs[n]    -= rho_ip cp_ip V_s (T_ip - Told_ip) / dt
// with rho, cp, T and Told interpolated from the nodes. T is the
// temperature's new state and Told its old state (a two-state field); rho and
// cp are nodal fields; dt is the time step. The mass is consistent (N_c at the
// integration point) or lumped (N_c shifted to node n, so N_c = delta_nc),
// chosen at construction.
class AssembleHeatCondTimeScvElemAlg
  : public TopologyDispatch<AssembleHeatCondTimeScvElemAlg, SolverAlgorithm>
{
public:

  AssembleHeatCondTimeScvElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& specificHeat,
    stk::mesh::Field<double>& temperature,
    const double dt,
    const bool lumpedMass);

  ~AssembleHeatCondTimeScvElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& specificHeat_;

  stk::mesh::Field<double>& temperatureNp1_;

  stk::mesh::Field<double>& temperatureN_;

  const double dt_;

  const bool lumpedMass_;
};

} // namespace mare

#endif
