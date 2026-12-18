/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MESH_H
#define MESH_H

#include <stk_io/StkMeshIoBroker.hpp>
#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/MetaData.hpp>

#include <string>
#include <vector>

// The STK side of a realm: reads the mesh (RCB decomposition when run on more
// than one rank), populates it after the fields are declared, and writes
// nodal fields to an Exodus database.

namespace mare{

class Mesh
{
public:

  // Reads the mesh metadata; fields can be declared afterwards.
  Mesh(stk::ParallelMachine comm, const std::string& fileName);

  stk::mesh::MetaData& meta() { return io_.meta_data(); }

  // Valid after populate().
  stk::mesh::BulkData& bulk() { return io_.bulk_data(); }

  stk::mesh::Field<double>& coordinates() { return *coordinates_; }

  // Reads the bulk data; no fields can be declared afterwards.
  void populate();

  // Nodal fields by name; a missing field throws.
  void create_output(
    const std::string& fileName,
    const std::vector<std::string>& variables);

  void write_output(const double time);

private:

  stk::io::StkMeshIoBroker io_;

  stk::mesh::Field<double>* coordinates_ = nullptr;

  std::size_t outputIndex_ = 0;

  std::vector<stk::mesh::Field<double>*> outputFields_;
};

} // namespace mare

#endif
