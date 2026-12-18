/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "simulation/Mesh.h"

#include <Ioss_Property.h>

#include <stdexcept>

namespace mare{

Mesh::Mesh(
  stk::ParallelMachine comm,
  const std::string& fileName)
  : io_(comm)
{
  // Decompose the serial mesh when run on more than one rank.
  io_.property_add(Ioss::Property("DECOMPOSITION_METHOD", "RCB"));

  io_.add_mesh_database(fileName, stk::io::READ_MESH);

  io_.create_input_mesh();

  coordinates_ =
    meta().get_field<double>(stk::topology::NODE_RANK, "coordinates");

  if (coordinates_ == nullptr) {
    throw std::runtime_error("Mesh: no coordinates field in " + fileName);
  }
}

void
Mesh::populate()
{
  io_.populate_bulk_data();

  // Coordinates are written on the host by the mesh reader; explicit sync to
  // the device (data<>() would also copy them on first device access).
  coordinates_->sync_to_device();
}

void
Mesh::create_output(
  const std::string& fileName,
  const std::vector<std::string>& variables)
{
  for (const std::string& name : variables) {
    stk::mesh::Field<double>* field =
      meta().get_field<double>(stk::topology::NODE_RANK, name);
    if (field == nullptr) {
      throw std::runtime_error(
        "Mesh: output variable " + name + " is not a nodal field");
    }
    outputFields_.push_back(field);
  }

  outputIndex_ = io_.create_output_mesh(fileName, stk::io::WRITE_RESULTS);

  for (stk::mesh::Field<double>* field : outputFields_) {
    io_.add_field(outputIndex_, *field);
  }

  io_.write_output_mesh(outputIndex_);
}

void
Mesh::write_output(const double time)
{
  // The output fields were last written on the device; explicit sync to the
  // host for output.
  for (stk::mesh::Field<double>* field : outputFields_) {
    field->sync_to_host();
  }

  io_.begin_output_step(outputIndex_, time);
  io_.write_defined_output_fields(outputIndex_);
  io_.end_output_step(outputIndex_);
}

} // namespace mare
