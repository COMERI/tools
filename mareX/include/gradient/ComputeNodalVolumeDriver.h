/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef COMPUTE_NODAL_VOLUME_DRIVER_H
#define COMPUTE_NODAL_VOLUME_DRIVER_H

#include "algorithm/AlgorithmDriver.h"

// Dual nodal volume: zeroed before and summed across shared nodes after the
// algorithms, using the AlgorithmDriver defaults.

namespace mare{

class ComputeNodalVolumeDriver : public AlgorithmDriver
{
public:

  using AlgorithmDriver::AlgorithmDriver;
};

} // namespace mare

#endif
