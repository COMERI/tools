/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "algorithm/AlgorithmDriver.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <stk_mesh/base/FieldParallel.hpp>

#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpParallelComm.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/NgpFieldBLAS.hpp>
#include <stk_mesh/base/GetNgpMesh.hpp>

namespace
{

using DeviceSpace = stk::ngp::DeviceSpace;

} // namespace

namespace mare{

AlgorithmDriver::
AlgorithmDriver(
  stk::mesh::BulkData& bulk,
  stk::mesh::Field<double>& field)
  : bulk_(bulk),
    field_(field)
{  
  // nothing to do
}

void
AlgorithmDriver::execute()
{
  pre_work();

  for (auto& entry : algMap_) {
    entry.second->execute();
  }

  post_work();

  // Computed field current in device memory; synchronize to host only for I/O.
}

void
AlgorithmDriver::pre_work()
{
  // Update the NGP mesh before the device-side fill.
  stk::mesh::get_updated_ngp_mesh(bulk_);

  // Select all nodes on which the field is defined.
  // Do not restrict this selector to locally owned nodes.
  stk::mesh::Selector s_all_nodes =
    stk::mesh::selectField(field_);

  // Initialize the output field on execution space
  stk::mesh::field_fill<DeviceSpace>(
    0.0,
    field_,
    s_all_nodes);
}

void
AlgorithmDriver::post_work()
{
  // Sum contributions across shared nodes using device execution space.
  stk::mesh::parallel_sum<DeviceSpace>(bulk_,
                                       {&field_});
}

} // namespace mare
