/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MATERIALPROPERTY_H
#define MATERIALPROPERTY_H

// Interface for a material property: execute() sets its field on its parts.

namespace mare{

class MaterialProperty
{
public:

  virtual ~MaterialProperty() = default;

  virtual void execute() = 0;
};

} // namespace mare

#endif
