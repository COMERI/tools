#ifndef COMPUTE_NODAL_VOLUME_DRIVER_H
#define COMPUTE_NODAL_VOLUME_DRIVER_H

#include "AlgorithmDriver.h"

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
