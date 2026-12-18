/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef LINEAR_SYSTEM_H
#define LINEAR_SYSTEM_H

#include <Kokkos_Core.hpp>

#include <Teuchos_Comm.hpp>
#include <Teuchos_RCP.hpp>

#include <Tpetra_FECrsGraph.hpp>
#include <Tpetra_FECrsMatrix.hpp>
#include <Tpetra_FEMultiVector.hpp>
#include <Tpetra_Import.hpp>
#include <Tpetra_Map.hpp>
#include <Tpetra_MultiVector.hpp>

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Entity.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/Types.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <set>
#include <string>
#include <unordered_map>
#include <vector>

// A matrix and right-hand side assembled from device kernels, one row per
// mesh node. Rows are the locally owned nodes followed by the shared nodes
// that another processor owns. Tpetra holds the storage, and the mapping from
// a mesh node to its row is kept here, so algorithms only deal with nodes.
//
// Call order: register_nodes(), the graph builders or add_connection() for
// every matrix entry (the algorithms do this in initialize_connectivity()),
// finalize(), then for each
// assembly zero(), sum_into() from device kernels through device_handle(), and
// load_complete(). solve() follows load_complete().
//
// The node-to-row mapping lives in a two-component integer nodal field: the
// row local id and the column local id of the node on this processor.
//
// Construction (register_nodes() through finalize()) runs on the host, once
// per connectivity; Tpetra's FECrsGraph is filled only from the host. Every
// assembly and solve afterwards runs on the device.

namespace mare{

class LinearSystem
{
public:

  // Tpetra's default ordinals and Kokkos node.
  using Scalar = double;
  using LO = Tpetra::Map<>::local_ordinal_type;
  using GO = Tpetra::Map<>::global_ordinal_type;
  using Node = Tpetra::Map<>::node_type;

  // FE classes: assembled in the owned+shared state, solved in the owned state.
  using MapType = Tpetra::Map<LO, GO, Node>;
  using ImportType = Tpetra::Import<LO, GO, Node>;
  using GraphType = Tpetra::FECrsGraph<LO, GO, Node>;
  using MatrixType = Tpetra::FECrsMatrix<Scalar, LO, GO, Node>;
  using VectorType = Tpetra::FEMultiVector<Scalar, LO, GO, Node>;
  using MultiVector = Tpetra::MultiVector<Scalar, LO, GO, Node>;

  // Device-side matrix (KokkosSparse) and right-hand side view.
  using LocalMatrix = typename MatrixType::local_matrix_device_type;
  using RhsView = typename VectorType::dual_view_type::t_dev;

  LinearSystem(
    stk::mesh::BulkData& bulk,
    stk::mesh::Field<int>& localIds,
    const Teuchos::RCP<const Teuchos::Comm<int>>& comm);

  // Host: choose the nodes that get rows. Owned nodes get the first rows, in
  // order of global id, and shared nodes owned elsewhere follow.
  void register_nodes(const stk::mesh::Selector& rowSelector);

  // Host: declare that the matrix has an entry at (row node, column node).
  // Repeated declarations are removed.
  void add_connection(
    stk::mesh::Entity rowNode,
    stk::mesh::Entity columnNode);

  // Host: every node of each locally owned element of the parts connects to
  // every node of that element.
  void build_elem_to_node_graph(const stk::mesh::PartVector& parts);

  // Host: every node of each locally owned face of the parts connects to every
  // node of that face.
  void build_face_to_node_graph(const stk::mesh::PartVector& parts);

  // Host: for each locally owned face of the parts, every node of the face's
  // element connects to every node of that element.
  void build_face_elem_to_node_graph(const stk::mesh::PartVector& parts);

  // Host: build the maps, graph, matrix and vectors. No connections can be
  // added afterwards.
  void finalize();

  // Open the owned+shared state and zero values; the graph is fixed.
  void zero();

  // Close the assembly: shared rows are added (ADD export) into their owners'
  // rows, and the matrix and right-hand side switch to the owned state.
  void load_complete();

  // Solve A x = b for the owned rows with a right-preconditioned Belos solver
  // (solverType, e.g. "GMRES") and an Ifpack2 relaxation preconditioner
  // (preconditionerType, e.g. "Jacobi"). x is on owned_map(); it is the initial
  // guess on entry and the solution on exit. krylovSpaceSize is the GMRES
  // restart length; 0 keeps the Belos default. Returns true if converged.
  bool solve(
    MultiVector& x,
    const std::string& solverType,
    const std::string& preconditionerType,
    const double tolerance,
    const int maxIterations,
    int& numIterations,
    const int krylovSpaceSize = 0);

  // Device: copy x (on owned_map(), one column) into a one-component nodal
  // field on every node with a row; shared nodes get their owner's value.
  void copy_tpetra_to_stk(
    const MultiVector& x,
    stk::mesh::Field<double>& field);

  // Accessors, valid after finalize().
  const Teuchos::RCP<const MapType>& owned_map() const { return ownedMap_; }

  const Teuchos::RCP<MatrixType>& matrix() const { return matrix_; }

  const Teuchos::RCP<VectorType>& rhs() const { return rhs_; }

  // What a device kernel needs to add into the system; copy it into the kernel.
  // Valid between zero() and load_complete().
  template <typename IdData>
  struct DeviceHandle
  {
    LocalMatrix matrix;  // owned+shared rows
    RhsView rhs;         // owned+shared rows, one column
    IdData ids;          // row and column local id of each node

    // lhs is the row-major block for the numNodes given nodes, rhsValues its
    // right-hand side. Entries may be added from many threads at once.
    template <int numNodes, typename Nodes>
    KOKKOS_FUNCTION
    void sum_into(
      const Nodes& nodes,
      const double* lhs,
      const double* rhsValues) const
    {
#ifndef NDEBUG
      if (static_cast<int>(nodes.size()) != numNodes) {
        Kokkos::abort("LinearSystem::sum_into: wrong number of nodes");
      }
#endif

      LO rowLid[numNodes];
      LO colLid[numNodes];

      // Node to row and column local ids.
      for (int i = 0; i < numNodes; ++i) {
        auto id = ids.entity_values(nodes[i]);
        rowLid[i] = id(stk::mesh::ComponentIdx(0));
        colLid[i] = id(stk::mesh::ComponentIdx(1));
      }

      // Row i of the block; returns the number of columns found.
      for (int i = 0; i < numNodes; ++i) {

        const LO numUpdated =
          matrix.sumIntoValues(
            rowLid[i],
            colLid,
            numNodes,
            &lhs[i * numNodes],
            false,   // columns not sorted
            true);   // atomic

#ifndef NDEBUG
        // Every column must already be in the row's graph.
        if (numUpdated != numNodes) {
          Kokkos::abort("LinearSystem::sum_into: column not in graph");
        }
#else
        (void)numUpdated;
#endif

        Kokkos::atomic_add(&rhs(rowLid[i], 0), rhsValues[i]);
      }
    }
  };

  // Device views of the system and the local-id field; marks the right-hand
  // side modified on the device.
  auto device_handle()
  {
    auto idData =
      localIds_.data<
        stk::mesh::ReadOnly,
        stk::ngp::DeviceSpace>();

    return DeviceHandle<decltype(idData)>{
      matrix_->getLocalMatrixDevice(),
      rhs_->getLocalViewDevice(Tpetra::Access::ReadWrite),
      idData};
  }

private:

  // Every node of the list connects to every node of the list.
  void connect_all(const stk::mesh::Entity* nodes, const unsigned numNodes);

  stk::mesh::BulkData& bulk_;

  // Row (component 0) and column (component 1) local id of each row node.
  stk::mesh::Field<int>& localIds_;

  Teuchos::RCP<const Teuchos::Comm<int>> comm_;

  // Selector of the nodes that get rows, from register_nodes().
  stk::mesh::Selector rowSelector_;

  // Registered nodes: owned first, then shared, each in order of global id.
  std::vector<stk::mesh::Entity> nodes_;
  std::vector<GO> globalIds_;                  // global id of each row (node id)
  std::unordered_map<GO, LO> rowOfGlobalId_;  // host lookup for add_connection
  std::size_t numOwned_ = 0;                  // rows [0, numOwned_) are owned

  // Column global ids of each row; host only, used by finalize().
  std::vector<std::set<GO>> connections_;

  bool finalized_ = false;

  // The owned map is the leading part of the owned+shared map.
  Teuchos::RCP<const MapType> ownedMap_;
  Teuchos::RCP<const MapType> ownedPlusSharedMap_;
  Teuchos::RCP<const ImportType> importer_;  // owned -> owned+shared
  Teuchos::RCP<GraphType> graph_;
  Teuchos::RCP<MatrixType> matrix_;
  Teuchos::RCP<VectorType> rhs_;
};

} // namespace mare

#endif
