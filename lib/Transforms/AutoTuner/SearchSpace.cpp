//===----------------------------------------------------------------------===//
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

#include "dataflow-scheduler/Transforms/AutoTuner/SearchSpace.h"

#include <algorithm>
#include <limits>

#include "dataflow-scheduler/Transforms/Utils/LoopOrderSymbols.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

using namespace mlir;

namespace scheduler::autotuner {

namespace {

uint64_t saturatingMul(uint64_t a, uint64_t b) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
    return std::numeric_limits<uint64_t>::max();
  return a * b;
}

bool isLoopPosition(ktdf::TilingReserveSizeOp op) {
  return op->hasAttr(kLoopOrderDepthAttr);
}

/// A tile size tiles the loop it is a symbol of with two ops: the trip count
/// of the tile loop, ceildivui(N, T), and that of the loop over one tile,
/// derive_size [iv : T], total_size = N. Both carry N.
struct TileUses {
  llvm::SmallVector<arith::CeilDivUIOp> ceil_divs;
  llvm::SmallVector<ktdf::TilingDeriveSizeOp> derive_sizes;
  /// A derive_size in which the symbol is not the first tile size, i.e. one
  /// that tiles a tile.
  ktdf::TilingDeriveSizeOp inner_level;
};

TileUses collectTileUses(ktdf::TilingReserveSizeOp op) {
  TileUses uses;
  Value symbol = op.getResult();
  for (Operation* user : symbol.getUsers()) {
    if (auto ceil_div = dyn_cast<arith::CeilDivUIOp>(user)) {
      if (ceil_div.getRhs() == symbol) uses.ceil_divs.push_back(ceil_div);
      continue;
    }
    if (auto derive_size = dyn_cast<ktdf::TilingDeriveSizeOp>(user)) {
      OperandRange tile_sizes = derive_size.getTileSizes();
      auto it = llvm::find(tile_sizes, symbol);
      if (it == tile_sizes.end()) continue;  // used as an IV or total size
      if (it != tile_sizes.begin())
        uses.inner_level = derive_size;
      else
        uses.derive_sizes.push_back(derive_size);
    }
  }
  return uses;
}

/// Finds N for a tile size symbol and the values it may take. The caller has
/// checked that it has a derive_size.
FailureOr<TileVar> buildTileVar(ktdf::TilingReserveSizeOp op,
                                const TileUses& uses) {
  // A symbol that also tiles a tile has an N of its own that is another tile
  // size, so the values it may take depend on that symbol's value.
  if (ktdf::TilingDeriveSizeOp inner_level = uses.inner_level) {
    InFlightDiagnostic diag = op.emitError(
        "auto-tuner: multi-level tiling is not supported: the "
        "tile size also tiles a tile");
    diag.attachNote(inner_level.getLoc()) << "used here";
    return failure();
  }

  // Every op that carries N must carry the same one.
  llvm::SmallVector<std::pair<Value, Operation*>> extents;
  for (arith::CeilDivUIOp ceil_div : uses.ceil_divs)
    extents.push_back({ceil_div.getLhs(), ceil_div});
  for (ktdf::TilingDeriveSizeOp derive_size : uses.derive_sizes)
    extents.push_back({derive_size.getTotalSize(), derive_size});

  auto isSameExtent = [](Value a, Value b) {
    if (a == b) return true;
    std::optional<int64_t> ca = getConstantIntValue(a);
    std::optional<int64_t> cb = getConstantIntValue(b);
    return ca && cb && *ca == *cb;
  };
  auto [first_extent, first_user] = extents.front();
  for (auto [extent, user] : llvm::drop_begin(extents)) {
    if (isSameExtent(extent, first_extent)) continue;
    InFlightDiagnostic diag = op.emitError(
        "auto-tuner: the tile size is used for loops of different numbers of "
        "iterations");
    diag.attachNote(first_user->getLoc()) << "one is here";
    diag.attachNote(user->getLoc()) << "another is here";
    return failure();
  }

  std::optional<int64_t> extent = getConstantIntValue(first_extent);
  if (!extent) {
    InFlightDiagnostic diag = op.emitError(
        "auto-tuner: the number of iterations the tile size tiles is not a "
        "constant");
    diag.attachNote(first_user->getLoc()) << "it is used here";
    return failure();
  }

  // The values the symbol allows, which are those resolveSymbols() accepts,
  // up to N. The restrictions prune them later.
  int64_t min_value = op.getMinValue().getSExtValue();
  int64_t divisibility = op.getDivisibility().getSExtValue();
  TileVar var{op, *extent, {}, {}};
  for (int64_t value = std::max<int64_t>(min_value, 1); value <= *extent;
       ++value) {
    if (divisibility > 1 && value % divisibility != 0) continue;
    var.values.push_back(value);
  }
  if (var.values.empty()) {
    op.emitError() << "auto-tuner: no tile size of the " << *extent
                   << " iterations of the loop has min_value " << min_value
                   << " and divisibility " << divisibility;
    return failure();
  }
  return var;
}

/// Groups loop position symbols into the sets they order. The symbols of one
/// set are consecutive ops of one block, for depths 0, 1, ..., k-1.
FailureOr<llvm::SmallVector<OrderGroup>> buildOrderGroups(
    ArrayRef<ktdf::TilingReserveSizeOp> positions) {
  llvm::SmallVector<OrderGroup> groups;
  for (ktdf::TilingReserveSizeOp op : positions) {
    // Every permutation of 0..k-1 has to be allowed by every symbol of a set.
    if (op.getMinValue().getSExtValue() > 0 ||
        op.getDivisibility().getSExtValue() > 1) {
      op.emitError(
          "auto-tuner: a loop position must allow every depth of its set, "
          "but min_value or divisibility rules some out");
      return failure();
    }

    auto depth = op->getAttrOfType<IntegerAttr>(kLoopOrderDepthAttr);
    if (!depth) {
      op.emitError() << "auto-tuner: " << kLoopOrderDepthAttr
                     << " is not an integer";
      return failure();
    }
    if (depth.getInt() == 0) {
      groups.push_back({});
      groups.back().positions.push_back(op);
      continue;
    }

    // A deeper position follows the one before it in its set directly.
    if (groups.empty() || op->getPrevNode() != groups.back().positions.back() ||
        depth.getInt() != static_cast<int64_t>(groups.back().size())) {
      op.emitError() << "auto-tuner: the loop position for depth "
                     << depth.getInt()
                     << " does not directly follow the one for depth "
                     << depth.getInt() - 1 << " of its set";
      return failure();
    }
    groups.back().positions.push_back(op);
  }
  return groups;
}

}  // namespace

uint64_t SearchSpace::getNumTilePoints() const {
  uint64_t count = 1;
  for (const TileVar& tile : tiles)
    count = saturatingMul(count, tile.values.size());
  return count;
}

uint64_t SearchSpace::getNumOrderPoints() const {
  uint64_t count = 1;
  for (const OrderGroup& group : orders)
    for (unsigned i = 2; i <= group.size(); ++i)
      count = saturatingMul(count, i);
  return count;
}

void SearchSpace::print(llvm::raw_ostream& os) const {
  // Prints `values`, eliding all but the first few of a long list.
  auto printValues = [&](ArrayRef<int64_t> values) {
    constexpr size_t kMaxPrinted = 8;
    os << "[";
    llvm::interleaveComma(values.take_front(kMaxPrinted), os);
    if (values.size() > kMaxPrinted)
      os << ", ... " << values.size() << " values";
    os << "]";
  };
  for (auto [index, tile] : llvm::enumerate(tiles)) {
    ktdf::TilingReserveSizeOp op = tile.op;
    os << "  tile " << index << ": extent " << tile.extent << ", min_value "
       << op.getMinValue().getSExtValue() << ", divisibility "
       << op.getDivisibility().getSExtValue() << ", values ";
    printValues(tile.values);
    // The pruned values, by restriction.
    llvm::SmallVector<std::pair<StringRef, llvm::SmallVector<int64_t>>> by;
    for (const PrunedValue& pruned : tile.pruned) {
      auto* it = llvm::find_if(by, [&](const auto& entry) {
        return entry.first == pruned.restriction;
      });
      if (it == by.end()) {
        by.push_back({pruned.restriction, {}});
        it = std::prev(by.end());
      }
      it->second.push_back(pruned.value);
    }
    for (const auto& [restriction, values] : by) {
      os << "; pruned by '" << restriction << "': ";
      printValues(values);
    }
    os << "\n";
  }
  for (auto [index, group] : llvm::enumerate(orders))
    os << "  order " << index << ": " << group.size() << " loops\n";
  os << "  points: " << getNumTilePoints() << " tile sizes x "
     << getNumOrderPoints() << " loop orders\n";
}

Candidate Candidate::getStart(const SearchSpace& space) {
  Candidate candidate;
  candidate.tile_indices.assign(space.tiles.size(), 0);
  for (const OrderGroup& group : space.orders)
    candidate.orders.push_back(
        llvm::to_vector(llvm::seq<unsigned>(0, group.size())));
  return candidate;
}

Assignment Candidate::toAssignment(const SearchSpace& space) const {
  assert(tile_indices.size() == space.tiles.size() &&
         orders.size() == space.orders.size() &&
         "the candidate is not of this search space");
  Assignment assignment;
  for (auto [tile, index] : llvm::zip_equal(space.tiles, tile_indices))
    assignment[ktdf::TilingReserveSizeOp(tile.op).getResult()] =
        tile.values[index];
  for (auto [group, order] : llvm::zip_equal(space.orders, orders))
    for (auto [position, value] : llvm::zip_equal(group.positions, order))
      assignment[ktdf::TilingReserveSizeOp(position).getResult()] = value;
  return assignment;
}

FailureOr<Extraction> extractSearchSpace(ModuleOp program) {
  // The symbols of this program, leaving out those of nested programs.
  llvm::SmallVector<ktdf::TilingReserveSizeOp> tile_ops;
  llvm::SmallVector<ktdf::TilingReserveSizeOp> position_ops;
  program->walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (auto module = dyn_cast<ModuleOp>(op); module && module != program)
      return WalkResult::skip();
    if (auto reserve = dyn_cast<ktdf::TilingReserveSizeOp>(op))
      (isLoopPosition(reserve) ? position_ops : tile_ops).push_back(reserve);
    return WalkResult::advance();
  });

  // A program tiled by the fallback tiling has tile sizes without a
  // derive_size. It is left alone.
  llvm::SmallVector<TileUses> tile_uses;
  for (ktdf::TilingReserveSizeOp op : tile_ops) {
    tile_uses.push_back(collectTileUses(op));
    if (tile_uses.back().derive_sizes.empty() &&
        !tile_uses.back().inner_level) {
      std::string reason;
      llvm::raw_string_ostream os(reason);
      os << "a tile size has no ktdf.tiling.derive_size, as with the fallback "
            "tiling, at "
         << op.getLoc();
      return Extraction{std::move(reason), {}};
    }
  }

  Extraction extraction;
  for (auto [op, uses] : llvm::zip_equal(tile_ops, tile_uses)) {
    FailureOr<TileVar> var = buildTileVar(op, uses);
    if (failed(var)) return failure();
    extraction.space.tiles.push_back(std::move(*var));
  }

  FailureOr<llvm::SmallVector<OrderGroup>> groups =
      buildOrderGroups(position_ops);
  if (failed(groups)) return failure();
  extraction.space.orders = std::move(*groups);
  return extraction;
}

std::string getProgramName(ModuleOp program) {
  if (std::optional<StringRef> name = program.getSymName())
    return ("@" + *name).str();
  return "<root>";
}

}  // namespace scheduler::autotuner
