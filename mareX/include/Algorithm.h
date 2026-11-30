#ifndef ALGORITHM_H
#define ALGORITHM_H
#include <iostream>

#include <stk_mesh/base/Part.hpp>

// Interface for an algorithm that accumulates its contribution into a nodal
// field. An Algorithm neither zeroes the field nor sums it across processors;
// the AlgorithmDriver that owns it does both.

namespace mare{

class Algorithm
{
public:

  virtual ~Algorithm() = default;

  virtual void execute() = 0;

  // set of parts
  std::vector<stk::mesh::Part*> partVec_;

  void add_part(stk::mesh::Part* thePart) { partVec_.push_back(thePart);
    std::cout << "in add, name and size: " << thePart->name() << " " << partVec_.size() << std::endl;};
};

} // namespace mare

#endif
