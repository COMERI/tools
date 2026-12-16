/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef COMPUTE_NODAL_GRAD_SCALAR_SCS_BOUNDARY_ALG_H
#define COMPUTE_NODAL_GRAD_SCALAR_SCS_BOUNDARY_ALG_H

#include "algorithm/Algorithm.h"
#include "element/CVFEMElementTraits.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <vector>

namespace mare{

class ComputeNodalGradScalarScsBoundaryAlg : public Algorithm
{
public:

  ComputeNodalGradScalarScsBoundaryAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& dualNodalVolume,
    stk::mesh::Field<double>& scalarQ,
    stk::mesh::Field<double>& gradScalarQ);

  ~ComputeNodalGradScalarScsBoundaryAlg() = default;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Element>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::BulkData& bulk_;

  // Field data is accessed and modified in the execution space used by this
  // algorithm (host execution space for CPU builds, device execution space for
  // GPU builds). The corresponding memory space is HostSpace or DeviceSpace,
  // respectively. Synchronization between host and device is intentionally
  // managed by the caller. Callers must synchronize before accessing the fields
  // from a different execution space, including host-side output or subsequent
  // host-only algorithms.

  stk::mesh::Field<double>& coordinates_;
  stk::mesh::Field<double>& dualNodalVolume_;
  stk::mesh::Field<double>& scalarQ_;
  stk::mesh::Field<double>& gradScalarQ_;
};

} // namespace mare

#endif
