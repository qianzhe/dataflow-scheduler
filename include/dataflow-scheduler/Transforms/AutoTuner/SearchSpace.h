//===-------------------------------------------------------------*- c++ -*-==//
//
// Part of the Dataflow Scheduler project.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// The search space of the auto-tuner: every ktdf.tiling.reserve_size of a
// program, and the values each may take.
//
// There are two kinds of symbol. A tile size tiles one loop of N iterations
// and may take any value T with min_value <= T <= N and T divisible by its
// divisibility; the restrictions then prune those values (see
// pruneDomains() in Restrictions.h), first to the T that divide N, so that
// every tile has the same size. A loop
// position, created by -symbolize-loop-order-and-data-transfer, is one of the
// k positions of a set of loops that can be put in any order; together they
// take the values of a permutation of 0..k-1.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_SEARCHSPACE_H_
#define DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_SEARCHSPACE_H_

#include <cstdint>
#include <optional>
#include <string>

#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

namespace scheduler::autotuner {

/// A value of a tile size that a restriction rules out on its own.
struct PrunedValue {
  int64_t value;
  /// The name of the restriction, and why it rules the value out.
  std::string restriction;
  std::string reason;
};

/// A tile size symbol and the values it may take.
struct TileVar {
  mlir::ktdf::TilingReserveSizeOp op;
  /// N, the number of iterations of the loop the symbol tiles.
  int64_t extent;
  /// The values the symbol may take, in ascending order. Never empty.
  /// Extraction gives those its reserve_size allows; pruning removes those a
  /// restriction rules out on its own.
  llvm::SmallVector<int64_t> values;
  /// The values pruning removed, by restriction in the order of the
  /// restrictions, each in ascending order.
  llvm::SmallVector<PrunedValue> pruned;
};

/// The loop position symbols of one set of loops that can be put in any
/// order. positions[d] is the symbol for depth d of the set. The symbols take
/// the values of a permutation of 0..size()-1.
struct OrderGroup {
  llvm::SmallVector<mlir::ktdf::TilingReserveSizeOp> positions;

  [[nodiscard]] unsigned size() const { return positions.size(); }
};

/// The search space of one program, in the order the symbols appear in it.
struct SearchSpace {
  llvm::SmallVector<TileVar> tiles;
  llvm::SmallVector<OrderGroup> orders;

  [[nodiscard]] bool empty() const { return tiles.empty() && orders.empty(); }

  /// The number of choices of tile sizes, and of loop orders. Saturates at
  /// UINT64_MAX.
  [[nodiscard]] uint64_t getNumTilePoints() const;
  [[nodiscard]] uint64_t getNumOrderPoints() const;

  void print(llvm::raw_ostream& os) const;
};

/// A value for each symbol: the result of each ktdf.tiling.reserve_size maps
/// to the value it is to take.
using Assignment = llvm::DenseMap<mlir::Value, int64_t>;

/// A point in a search space: a value for each of its tile sizes, and an order
/// for each of its sets of loops.
struct Candidate {
  /// tile_indices[i] indexes the values of tiles[i].
  llvm::SmallVector<unsigned> tile_indices;
  /// orders[g][d] is the value of positions[d] of orders[g], i.e. which of
  /// the set's original loops is placed at depth d. A permutation of
  /// 0..orders[g].size()-1.
  llvm::SmallVector<llvm::SmallVector<unsigned>> orders;

  /// The candidate with the smallest value of every tile size, and the
  /// original order of every set.
  [[nodiscard]] static Candidate getStart(const SearchSpace& space);

  /// The values the candidate gives the symbols of `space`.
  [[nodiscard]] Assignment toAssignment(const SearchSpace& space) const;
};

/// What extracting the search space of one program found.
struct Extraction {
  /// Set when the program is to be left alone rather than tuned, which is not
  /// an error. This is the case for a program tiled by the fallback tiling,
  /// whose tile sizes have no ktdf.tiling.derive_size.
  std::optional<std::string> skip_reason;
  /// The search space. Empty when skip_reason is set.
  SearchSpace space;
};

/// Extracts the search space of `program` from the ktdf.tiling.reserve_size
/// ops it contains, leaving out those inside nested modules, which are
/// programs of their own. Emits an error and fails if a symbol is not of a
/// form the auto-tuner supports.
llvm::FailureOr<Extraction> extractSearchSpace(mlir::ModuleOp program);

/// A name for `program` in messages: its symbol name, or "<root>".
std::string getProgramName(mlir::ModuleOp program);

}  // namespace scheduler::autotuner

#endif  // DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_SEARCHSPACE_H_
