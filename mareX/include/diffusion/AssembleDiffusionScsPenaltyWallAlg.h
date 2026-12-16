/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_DIFFUSION_SCS_PENALTY_WALL_ALG_H
#define ASSEMBLE_DIFFUSION_SCS_PENALTY_WALL_ALG_H

#include "algorithm/SolverAlgorithm.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <stk_topology/topology.hpp>

namespace mare{

class LinearSystem;

// Imposes a specified wall temperature weakly through the face's element, in
// residual form. At each integration point of a boundary face the outward flux
//   intFlux = -k dT/dx_j A_j + lambda (T_bip - Tspec_bip) |A|
// at the current temperature is subtracted from the right-hand side of the
// element node that owns the point, and its derivative added to the matrix. dT/dx_j is the element
// gradient at the point, T_bip and k are interpolated from the face nodes, and
// lambda = penaltyFactor * k / L with 1/L = sum_faceNodes dN/dx_j A_j / |A|.
// The wall temperature is a face-rank field with one component per face
// integration point. The parts share one face:element topology pair, taken
// from the first part; an unsupported pair throws on construction.
class AssembleDiffusionScsPenaltyWallAlg : public SolverAlgorithm
{
public:

  AssembleDiffusionScsPenaltyWallAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& temperature,
    stk::mesh::Field<double>& wallTemperature,
    stk::mesh::Field<double>& conductivity,
    const double penaltyFactor);

  ~AssembleDiffusionScsPenaltyWallAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  // FaceElement and Element are the face and element classes of the pair.
  template <typename FaceElement, typename Element>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::topology faceTopo_;

  stk::topology elemTopo_;

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& temperature_;

  stk::mesh::Field<double>& wallTemperature_;

  stk::mesh::Field<double>& conductivity_;

  const double penaltyFactor_;
};

} // namespace mare

#endif
