/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_DIFFUSION_SCS_ELEM_ALG_H
#define ASSEMBLE_DIFFUSION_SCS_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Assembles -div(k grad T) = 0 into the linear system in residual form: the
// SCS diffusion operator into the matrix and minus the SCS fluxes at the
// current temperature into the right-hand side. The nodal conductivity k is
// interpolated to the SCS integration points.
class AssembleDiffusionScsElemAlg
  : public TopologyDispatch<AssembleDiffusionScsElemAlg, SolverAlgorithm>
{
public:

  AssembleDiffusionScsElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& temperature,
    stk::mesh::Field<double>& conductivity);

  ~AssembleDiffusionScsElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& temperature_;

  stk::mesh::Field<double>& conductivity_;
};

} // namespace mare

#endif
