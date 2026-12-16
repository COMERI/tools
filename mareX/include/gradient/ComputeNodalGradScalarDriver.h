/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef COMPUTE_NODAL_GRAD_SCALAR_DRIVER_H
#define COMPUTE_NODAL_GRAD_SCALAR_DRIVER_H

#include "algorithm/AlgorithmDriver.h"

// Nodal scalar gradient: zeroed before and summed across shared nodes after the
// algorithms, using the AlgorithmDriver defaults. The algorithms normalize by
// the dual nodal volume in-line, so no step follows the sum.

namespace mare{

class ComputeNodalGradScalarDriver : public AlgorithmDriver
{
public:

  using AlgorithmDriver::AlgorithmDriver;
};

} // namespace mare

#endif
