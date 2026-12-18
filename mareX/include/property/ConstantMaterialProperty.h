/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef CONSTANTMATERIALPROPERTY_H
#define CONSTANTMATERIALPROPERTY_H

#include "property/MaterialProperty.h"

#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Part.hpp>

#include <string>

// A constant value of one nodal property field on a set of parts.

namespace mare{

class ConstantMaterialProperty : public MaterialProperty
{
public:

  // Throws if the field is not declared on the node rank.
  ConstantMaterialProperty(
    stk::mesh::MetaData& meta,
    const std::string& fieldName,
    const double value,
    const stk::mesh::PartVector& parts);

  void execute() override;

private:

  stk::mesh::Field<double>& field_;

  const double value_;

  const stk::mesh::PartVector parts_;
};

} // namespace mare

#endif
