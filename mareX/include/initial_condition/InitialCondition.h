/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef INITIALCONDITION_H
#define INITIALCONDITION_H

// Interface for an initial condition: execute() sets its field on its parts.

namespace mare{

class InitialCondition
{
public:

  virtual ~InitialCondition() = default;

  virtual void execute() = 0;
};

} // namespace mare

#endif
