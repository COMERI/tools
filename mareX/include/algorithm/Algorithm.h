/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ALGORITHM_H
#define ALGORITHM_H
#include <iostream>

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Part.hpp>

#include <vector>

// Interface for an algorithm that accumulates its contribution into a nodal
// field. An Algorithm neither zeroes the field nor sums it across processors;
// the AlgorithmDriver that owns it does both.

namespace mare{

class Algorithm
{
public:

  Algorithm(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part)
    : bulk_(bulk)
  {
    add_part(part);
  }

  virtual ~Algorithm() = default;

  virtual void execute() = 0;

  // set of parts
  std::vector<stk::mesh::Part*> partVec_;

  void add_part(stk::mesh::Part* thePart) { partVec_.push_back(thePart);};

protected:

  stk::mesh::BulkData& bulk_;
};

} // namespace mare

#endif
