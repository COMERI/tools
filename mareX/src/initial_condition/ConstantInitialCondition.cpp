/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "initial_condition/ConstantInitialCondition.h"

#include <stk_mesh/base/FieldState.hpp>
#include <stk_mesh/base/NgpFieldBLAS.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stdexcept>

namespace mare{

namespace {

stk::mesh::Field<double>&
get_nodal_field(stk::mesh::MetaData& meta, const std::string& fieldName)
{
  stk::mesh::Field<double>* field =
    meta.get_field<double>(stk::topology::NODE_RANK, fieldName);
  if (field == nullptr) {
    throw std::runtime_error(
      "ConstantInitialCondition: " + fieldName + " is not a field of any equation system");
  }
  return *field;
}

} // namespace

ConstantInitialCondition::ConstantInitialCondition(
  stk::mesh::MetaData& meta,
  const std::string& fieldName,
  const double value,
  const stk::mesh::PartVector& parts)
  : field_(get_nodal_field(meta, fieldName)),
    value_(value),
    parts_(parts)
{
}

void
ConstantInitialCondition::execute()
{
  // Every state, on the device, so an old state starts equal to the new one.
  for (unsigned state = 0; state < field_.number_of_states(); ++state) {
    stk::mesh::Field<double>& stateField =
      field_.field_of_state(static_cast<stk::mesh::FieldState>(state));
    stk::mesh::field_fill<stk::ngp::DeviceSpace>(
      value_,
      stateField,
      stk::mesh::selectUnion(parts_) & stk::mesh::selectField(stateField));
  }
}

} // namespace mare
