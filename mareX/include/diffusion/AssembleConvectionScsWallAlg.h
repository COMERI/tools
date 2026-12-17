/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_CONVECTION_SCS_WALL_ALG_H
#define ASSEMBLE_CONVECTION_SCS_WALL_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Assembles convection to a reference temperature, in residual form, from the
// boundary face alone. At each face integration point, owned by node n, with
// area vector A and shape functions N_c:
//   lhs(n, c) += h_bip |A| N_c
//   rhs[n]    -= h_bip |A| (T_bip - Tref_bip)
// with T, the heat transfer coefficient h and the reference temperature Tref
// interpolated from the face nodes. h and Tref are nodal fields, defined on the
// parts.
class AssembleConvectionScsWallAlg
  : public TopologyDispatch<AssembleConvectionScsWallAlg, SolverAlgorithm>
{
public:

  AssembleConvectionScsWallAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& temperature,
    stk::mesh::Field<double>& heatTransferCoeff,
    stk::mesh::Field<double>& referenceTemperature);

  ~AssembleConvectionScsWallAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& temperature_;

  stk::mesh::Field<double>& heatTransferCoeff_;

  stk::mesh::Field<double>& referenceTemperature_;
};

} // namespace mare

#endif
