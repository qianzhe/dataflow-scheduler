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
//
// Multicast Creation Pass
//
// Makes a ktdf.data_transfer from global memory into per-core memory multicast
// when several compute tiles read the same source with it. For each candidate
// transfer, every tile of the function's grid is given the transfer's source
// footprint: the source view, offsets, indices and sizes, with the compute-tile
// id replaced by the tile's coordinates. Tiles with equal footprints read the
// same data with the same shape, and form one group. The destination is
// ignored: each tile may receive the data in a buffer of its own.
//
//===----------------------------------------------------------------------===//

#include <cstdint>
#include <vector>

#include "dataflow-scheduler/Analysis/ArchViews/MemoryTree.h"
#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/ResourceKinds.h"
#include "dataflow-scheduler/Dialect/KTDFArch/KTDFArchAttributes.h"
#include "dataflow-scheduler/Dialect/KTDFArch/KTDFArchIntrinsics.h"
#include "dataflow-scheduler/Transforms/Passes.h"
#include "dataflow-scheduler/Utils/SchedulerExtContext.h"
#include "ktir/Dialect/KTDP/KTDP.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#define PASS_NAME "multicast-creation"
#define DEBUG_TYPE PASS_NAME

namespace scheduler {
#define GEN_PASS_DEF_MULTICASTCREATIONPASS
#include "dataflow-scheduler/Transforms/Passes.h.inc"
}  // namespace scheduler

using namespace scheduler;

namespace {

using TilePoint = llvm::SmallVector<int64_t>;

/// More tiles than this are not enumerated.
constexpr int64_t kMaxTiles = 4096;

/// Reads the `grid` attribute of @p func , if it is a list of positive sizes.
auto getGrid(mlir::func::FuncOp func) -> std::optional<TilePoint> {
  auto grid_attr = func->getAttrOfType<mlir::ArrayAttr>("grid");
  if (!grid_attr || grid_attr.empty()) {
    return std::nullopt;
  }
  TilePoint grid;
  for (mlir::Attribute dim : grid_attr) {
    auto int_attr = mlir::dyn_cast<mlir::IntegerAttr>(dim);
    if (!int_attr || int_attr.getInt() <= 0) {
      return std::nullopt;
    }
    grid.push_back(int_attr.getInt());
  }
  return grid;
}

/// Returns the points of @p grid in row-major order.
auto enumerateGrid(llvm::ArrayRef<int64_t> grid)
    -> llvm::SmallVector<TilePoint> {
  llvm::SmallVector<TilePoint> points;
  TilePoint point(grid.size(), 0);
  while (true) {
    points.push_back(point);
    int64_t dim = static_cast<int64_t>(grid.size()) - 1;
    for (; dim >= 0; --dim) {
      if (++point[dim] < grid[dim]) {
        break;
      }
      point[dim] = 0;
    }
    if (dim < 0) {
      return points;
    }
  }
}

/// Returns the op at the root of @p memref 's chain of views, if the chain is
/// made of view-like ops only.
auto getViewRoot(mlir::Value memref) -> mlir::Operation* {
  while (auto* def = memref.getDefiningOp()) {
    if (mlir::isa<mlir::ktdp::ConstructMemoryViewOp,
                  mlir::ktdp::ConstructDistributedMemoryViewOp>(def)) {
      return def;
    }
    if (!mlir::isa<mlir::memref::CastOp, mlir::memref::MemorySpaceCastOp,
                   mlir::memref::ReinterpretCastOp, mlir::memref::SubViewOp>(
            def)) {
      return nullptr;
    }
    memref = def->getOperand(0);
  }
  return nullptr;
}

/// Computes, for one tile at a time, the source footprint of a transfer: a
/// list of uniqued objects (ops' names, attributes, types, and affine
/// expressions) that is equal for two tiles if and only if, as far as the
/// analysis can tell, they read the same data with the same shape.
///
/// Index values are turned into affine expressions in which the compute-tile
/// id is replaced by the tile's coordinates. A value that is the same on every
/// tile (it neither depends on the tile id nor reads memory) is an opaque
/// symbol, so only the parts that vary across tiles have to be understood.
class SourceFootprint {
 public:
  explicit SourceFootprint(mlir::MLIRContext* ctx) : ctx_(ctx) {}

  /// Returns true if @p value may differ between tiles.
  auto isVarying(mlir::Value value) -> bool;

  /// Returns the source footprint of @p transfer on @p tile , or failure if
  /// the source cannot be analyzed.
  auto compute(mlir::ktdf::DataTransferOp transfer,
               llvm::ArrayRef<int64_t> tile)
      -> mlir::FailureOr<std::vector<const void*>>;

 private:
  auto computeIsVarying(mlir::Value value) -> bool;
  auto evalIndex(mlir::Value value) -> mlir::FailureOr<mlir::AffineExpr>;
  auto evalIndexImpl(mlir::Value value) -> mlir::FailureOr<mlir::AffineExpr>;
  auto addMemRef(mlir::Value memref) -> mlir::LogicalResult;
  auto addIndex(mlir::Value value) -> mlir::LogicalResult;
  void add(const void* object) { key_.push_back(object); }

  mlir::MLIRContext* ctx_;
  llvm::DenseMap<mlir::Value, bool> varying_;
  llvm::DenseMap<mlir::Value, unsigned> symbols_;

  // State of the footprint being computed.
  llvm::ArrayRef<int64_t> tile_;
  llvm::DenseMap<mlir::Value, mlir::AffineExpr> exprs_;
  std::vector<const void*> key_;
};

auto SourceFootprint::isVarying(mlir::Value value) -> bool {
  if (auto it = varying_.find(value); it != varying_.end()) {
    return it->second;
  }
  // Values are visited before their uses are; the placeholder only guards
  // against cycles through regions.
  varying_[value] = true;
  const bool result = computeIsVarying(value);
  varying_[value] = result;
  return result;
}

auto SourceFootprint::computeIsVarying(mlir::Value value) -> bool {
  const auto any_varying = [&](mlir::ValueRange values) {
    return llvm::any_of(values, [&](mlir::Value v) { return isVarying(v); });
  };

  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value)) {
    mlir::Operation* parent = arg.getOwner()->getParentOp();
    if (mlir::isa_and_present<mlir::FunctionOpInterface>(parent)) {
      return false;
    }
    // A loop's induction variable takes the same values on every tile if the
    // loop's bounds do.
    if (auto loop = mlir::dyn_cast_if_present<mlir::scf::ForOp>(parent)) {
      return any_varying(loop->getOperands());
    }
    return true;
  }

  mlir::Operation* op = value.getDefiningOp();
  if (mlir::isa<mlir::ktdp::GetComputeTileIdOp>(op)) {
    return true;
  }
  // Anything read from memory, or computed in a region, may differ.
  if (op->getNumRegions() != 0 || !mlir::isMemoryEffectFree(op)) {
    return true;
  }
  return any_varying(op->getOperands());
}

auto SourceFootprint::evalIndex(mlir::Value value)
    -> mlir::FailureOr<mlir::AffineExpr> {
  if (auto it = exprs_.find(value); it != exprs_.end()) {
    return it->second;
  }
  auto expr = evalIndexImpl(value);
  if (failed(expr)) {
    return mlir::failure();
  }
  auto simplified =
      mlir::simplifyAffineExpr(*expr, /*numDims=*/0, symbols_.size());
  exprs_[value] = simplified;
  return simplified;
}

auto SourceFootprint::evalIndexImpl(mlir::Value value)
    -> mlir::FailureOr<mlir::AffineExpr> {
  if (llvm::APInt constant;
      mlir::matchPattern(value, mlir::m_ConstantInt(&constant))) {
    return mlir::getAffineConstantExpr(constant.getSExtValue(), ctx_);
  }
  if (!isVarying(value)) {
    auto [it, inserted] = symbols_.try_emplace(value, symbols_.size());
    return mlir::getAffineSymbolExpr(it->second, ctx_);
  }

  mlir::Operation* op = value.getDefiningOp();
  if (!op) {
    LDBG(2) << "  varying block argument";
    return mlir::failure();
  }

  if (auto tile_id = mlir::dyn_cast<mlir::ktdp::GetComputeTileIdOp>(op)) {
    const unsigned dim = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (dim >= tile_.size()) {
      LDBG(2) << "  tile id has more dimensions than the grid";
      return mlir::failure();
    }
    return mlir::getAffineConstantExpr(tile_[dim], ctx_);
  }

  if (mlir::isa<mlir::arith::IndexCastOp, mlir::arith::IndexCastUIOp>(op)) {
    return evalIndex(op->getOperand(0));
  }

  if (auto apply = mlir::dyn_cast<mlir::affine::AffineApplyOp>(op)) {
    llvm::SmallVector<mlir::AffineExpr> operands;
    for (mlir::Value operand : apply.getMapOperands()) {
      auto expr = evalIndex(operand);
      if (failed(expr)) {
        return mlir::failure();
      }
      operands.push_back(*expr);
    }
    const auto map = apply.getAffineMap();
    const auto dims = llvm::ArrayRef(operands).take_front(map.getNumDims());
    const auto syms = llvm::ArrayRef(operands).drop_front(map.getNumDims());
    return map.getResult(0).replaceDimsAndSymbols(dims, syms);
  }

  if (op->getNumOperands() != 2) {
    LDBG(2) << "  unsupported op on the tile id: " << op->getName();
    return mlir::failure();
  }
  auto lhs = evalIndex(op->getOperand(0));
  auto rhs = evalIndex(op->getOperand(1));
  if (failed(lhs) || failed(rhs)) {
    return mlir::failure();
  }

  if (mlir::isa<mlir::arith::AddIOp>(op)) {
    return *lhs + *rhs;
  }
  if (mlir::isa<mlir::arith::SubIOp>(op)) {
    return *lhs - *rhs;
  }
  if (mlir::isa<mlir::arith::MulIOp>(op)) {
    return *lhs * *rhs;
  }

  // The other ops are only folded on constants, which keeps their exact
  // integer semantics.
  auto lhs_const = mlir::dyn_cast<mlir::AffineConstantExpr>(*lhs);
  auto rhs_const = mlir::dyn_cast<mlir::AffineConstantExpr>(*rhs);
  if (!lhs_const || !rhs_const) {
    LDBG(2) << "  " << op->getName() << " on a non-constant";
    return mlir::failure();
  }
  const int64_t a = lhs_const.getValue();
  const int64_t b = rhs_const.getValue();
  const bool unsigned_ok = a >= 0 && b >= 0;
  const auto result = [&]() -> std::optional<int64_t> {
    if (mlir::isa<mlir::arith::DivUIOp, mlir::arith::RemUIOp>(op) &&
        (!unsigned_ok || b == 0)) {
      return std::nullopt;
    }
    if (mlir::isa<mlir::arith::DivSIOp, mlir::arith::RemSIOp,
                  mlir::arith::FloorDivSIOp, mlir::arith::CeilDivSIOp>(op) &&
        b == 0) {
      return std::nullopt;
    }
    return llvm::TypeSwitch<mlir::Operation*, std::optional<int64_t>>(op)
        .Case<mlir::arith::DivUIOp, mlir::arith::DivSIOp>(
            [&](auto) { return a / b; })
        .Case<mlir::arith::RemUIOp, mlir::arith::RemSIOp>(
            [&](auto) { return a % b; })
        .Case([&](mlir::arith::FloorDivSIOp) {
          return llvm::divideFloorSigned(a, b);
        })
        .Case([&](mlir::arith::CeilDivSIOp) {
          return llvm::divideCeilSigned(a, b);
        })
        .Case<mlir::arith::MinSIOp>([&](auto) { return std::min(a, b); })
        .Case<mlir::arith::MaxSIOp>([&](auto) { return std::max(a, b); })
        .Case<mlir::arith::MinUIOp>([&](auto) -> std::optional<int64_t> {
          if (!unsigned_ok) return std::nullopt;
          return std::min(a, b);
        })
        .Case<mlir::arith::MaxUIOp>([&](auto) -> std::optional<int64_t> {
          if (!unsigned_ok) return std::nullopt;
          return std::max(a, b);
        })
        .Default([](mlir::Operation*) { return std::nullopt; });
  }();
  if (!result) {
    LDBG(2) << "  cannot fold " << op->getName();
    return mlir::failure();
  }
  return mlir::getAffineConstantExpr(*result, ctx_);
}

auto SourceFootprint::addIndex(mlir::Value value) -> mlir::LogicalResult {
  auto expr = evalIndex(value);
  if (failed(expr)) {
    return mlir::failure();
  }
  add(expr->getAsOpaquePointer());
  return mlir::success();
}

auto SourceFootprint::addMemRef(mlir::Value memref) -> mlir::LogicalResult {
  mlir::Operation* op = memref.getDefiningOp();
  if (!op ||
      !mlir::isa<mlir::ktdp::ConstructMemoryViewOp,
                 mlir::ktdp::ConstructDistributedMemoryViewOp,
                 mlir::memref::CastOp, mlir::memref::MemorySpaceCastOp,
                 mlir::memref::ReinterpretCastOp, mlir::memref::SubViewOp>(
          op)) {
    LDBG(2) << "  source is not a chain of views";
    return mlir::failure();
  }

  // The op, its attributes (static offsets, sizes, strides, memory space,
  // coordinate set) and its result type, then its operands.
  add(op->getName().getAsOpaquePointer());
  add(op->getAttrDictionary().getAsOpaquePointer());
  add(memref.getType().getAsOpaquePointer());
  for (mlir::Value operand : op->getOperands()) {
    if (mlir::isa<mlir::MemRefType>(operand.getType())) {
      if (failed(addMemRef(operand))) {
        return mlir::failure();
      }
    } else if (operand.getType().isIndex()) {
      if (failed(addIndex(operand))) {
        return mlir::failure();
      }
    } else {
      LDBG(2) << "  unsupported view operand";
      return mlir::failure();
    }
  }
  return mlir::success();
}

auto SourceFootprint::compute(mlir::ktdf::DataTransferOp transfer,
                              llvm::ArrayRef<int64_t> tile)
    -> mlir::FailureOr<std::vector<const void*>> {
  tile_ = tile;
  exprs_.clear();
  key_.clear();

  if (failed(addMemRef(transfer.getSource()))) {
    return mlir::failure();
  }
  add(transfer.getSourceMapAttr().getAsOpaquePointer());
  add(transfer.getStaticSourceSizesAttr().getAsOpaquePointer());
  add(transfer.getTransferModeAttr().getAsOpaquePointer());
  for (mlir::Value index : transfer.getSourceIndices()) {
    if (failed(addIndex(index))) {
      return mlir::failure();
    }
  }
  for (mlir::Value size : transfer.getSourceSizes()) {
    if (failed(addIndex(size))) {
      return mlir::failure();
    }
  }
  return key_;
}

/// The kind of a memref-to-memref transfer, for multicast.
enum class TransferClass {
  /// Not a multicast candidate.
  None,
  /// From global memory into per-core memory.
  MemoryToCore,
  /// From the per-core memory of a core named by a distributed view into
  /// per-core memory.
  CoreToCore,
};

auto getMemoryKind(mlir::Value memref) -> mlir::ktdf_arch::KindAttr {
  auto type = mlir::dyn_cast<mlir::MemRefType>(memref.getType());
  return type ? mlir::dyn_cast_if_present<mlir::ktdf_arch::KindAttr>(
                    type.getMemorySpace())
              : mlir::ktdf_arch::KindAttr{};
}

auto classify(mlir::ktdf::DataTransferOp transfer,
              const arch_view::MemoryTree& memory_tree,
              const mlir::ktdf_arch::ResourceKinds& resource_kinds)
    -> TransferClass {
  if (!transfer.isSourceMemRef() || !transfer.isDestMemRef()) {
    return TransferClass::None;
  }
  auto source = getMemoryKind(transfer.getSource());
  auto dest = getMemoryKind(transfer.getDestination());
  if (!source || !dest) {
    return TransferClass::None;
  }
  const auto is_per_core = [&](mlir::ktdf_arch::KindAttr kind) {
    return memory_tree.isPerCoreScratchPadMemory(kind) ||
           memory_tree.isBelowScratchPad(kind);
  };
  if (!is_per_core(dest)) {
    return TransferClass::None;
  }
  // An indirect address buffer belongs to the unit that fills it, and
  // indirect-addr-buf-fill-legalization reroutes its fill through staging
  // stages of its own. It is not a multicast destination.
  if (resource_kinds
          .getFeature<mlir::ktdf_arch::feature::IndirectAddressBuffer>(dest)) {
    return TransferClass::None;
  }
  if (memory_tree.isGlobalMemory(source)) {
    return TransferClass::MemoryToCore;
  }
  // The same address in the per-core memory of two cores is two different
  // data, unless the view names the core whose memory it is.
  if (is_per_core(source) &&
      mlir::isa_and_present<mlir::ktdp::ConstructDistributedMemoryViewOp>(
          getViewRoot(transfer.getSource()))) {
    return TransferClass::CoreToCore;
  }
  return TransferClass::None;
}

//===----------------------------------------------------------------------===//
// Multicast Creation Pass
//===----------------------------------------------------------------------===//

struct MulticastCreationPass
    : public impl::MulticastCreationPassBase<MulticastCreationPass> {
  MulticastCreationPass()
      : scheduler_ctx_(&SchedulerExtContext::dummyContext()) {}
  explicit MulticastCreationPass(const SchedulerExtContext& ctx)
      : scheduler_ctx_(&ctx) {}

  void runOnOperation() override;

 private:
  /// Makes the candidate transfers of @p func multicast.
  auto processFunction(mlir::func::FuncOp func,
                       const arch_view::MemoryTree& memory_tree,
                       const mlir::ktdf_arch::ResourceKinds& resource_kinds)
      -> mlir::LogicalResult;

  /// Groups the tiles of @p tiles by the source footprint of @p transfer .
  /// Returns nullopt if the transfer cannot be multicast.
  auto groupTiles(mlir::ktdf::DataTransferOp transfer,
                  llvm::ArrayRef<TilePoint> tiles, SourceFootprint& footprint)
      -> std::optional<llvm::SmallVector<llvm::SmallVector<TilePoint>>>;

  const SchedulerExtContext* scheduler_ctx_;
};

void MulticastCreationPass::runOnOperation() {
  LDBG(1) << "========= " PASS_NAME " =========";
  mlir::ModuleOp module_op = getOperation();

  auto& device_manager = getAnalysis<mlir::ktdf_arch::DeviceManager>();
  auto* const device = device_manager.getOrImportDevice();
  if (!device) {
    module_op->emitError(PASS_NAME ": failed to import the device spec");
    signalPassFailure();
    return;
  }
  auto& memory_tree =
      device_manager.getOrCreateView<arch_view::MemoryTree>(*device);
  auto& resource_kinds =
      device_manager.getOrCreateView<mlir::ktdf_arch::ResourceKinds>(*device);

  llvm::SmallVector<mlir::func::FuncOp> funcs;
  module_op.walk([&](mlir::func::FuncOp func) { funcs.push_back(func); });
  for (mlir::func::FuncOp func : funcs) {
    if (failed(processFunction(func, memory_tree, resource_kinds))) {
      signalPassFailure();
      return;
    }
  }
}

auto MulticastCreationPass::groupTiles(mlir::ktdf::DataTransferOp transfer,
                                       llvm::ArrayRef<TilePoint> tiles,
                                       SourceFootprint& footprint)
    -> std::optional<llvm::SmallVector<llvm::SmallVector<TilePoint>>> {
  // Every tile must execute the transfer the same number of times: the
  // control flow around it must be the same on every tile. Only integer
  // operands (bounds, conditions) steer it; tokens, FIFOs and buffers do not.
  for (mlir::Operation* parent = transfer->getParentOp();
       parent && !mlir::isa<mlir::FunctionOpInterface>(parent);
       parent = parent->getParentOp()) {
    if (!mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp, mlir::ktdf::PipelineOp,
                   mlir::ktdf::StageOp, mlir::ktdf::PrivateOp,
                   mlir::ktdf::ParallelOp>(parent) ||
        llvm::any_of(parent->getOperands(), [&](mlir::Value operand) {
          return operand.getType().isIntOrIndex() &&
                 footprint.isVarying(operand);
        })) {
      LDBG(1) << "  not executed uniformly, under " << parent->getName();
      return std::nullopt;
    }
  }

  // Keys own the storage the map's ArrayRefs point into.
  std::vector<std::vector<const void*>> keys;
  keys.reserve(tiles.size());
  llvm::DenseMap<llvm::ArrayRef<const void*>, unsigned> group_of_key;
  llvm::SmallVector<llvm::SmallVector<TilePoint>> groups;
  for (const TilePoint& tile : tiles) {
    auto key = footprint.compute(transfer, tile);
    if (failed(key)) {
      LDBG(1) << "  source footprint cannot be analyzed";
      return std::nullopt;
    }
    keys.push_back(std::move(*key));
    auto [it, inserted] =
        group_of_key.try_emplace(llvm::ArrayRef(keys.back()), groups.size());
    if (inserted) {
      groups.emplace_back();
    }
    groups[it->second].push_back(tile);
  }

  for (const auto& group : groups) {
    if (group.size() < minGroupSize) {
      LDBG(1) << "  " << groups.size() << " groups, one with " << group.size()
              << " tile(s): below min-group-size " << minGroupSize.getValue();
      return std::nullopt;
    }
  }
  return groups;
}

auto MulticastCreationPass::processFunction(
    mlir::func::FuncOp func, const arch_view::MemoryTree& memory_tree,
    const mlir::ktdf_arch::ResourceKinds& resource_kinds)
    -> mlir::LogicalResult {
  const auto grid = getGrid(func);
  if (!grid) {
    return mlir::success();
  }
  int64_t num_tiles = 1;
  for (int64_t size : *grid) {
    num_tiles *= size;
    if (num_tiles > kMaxTiles) {
      LDBG(1) << "Skipping @" << func.getSymName() << ": more than "
              << kMaxTiles << " tiles";
      return mlir::success();
    }
  }
  const auto tiles = enumerateGrid(*grid);
  LDBG(1) << "Function @" << func.getSymName() << ": " << tiles.size()
          << " tiles";

  llvm::SmallVector<mlir::ktdf::DataTransferOp> transfers;
  func.walk([&](mlir::ktdf::DataTransferOp transfer) {
    transfers.push_back(transfer);
  });

  SourceFootprint footprint(func.getContext());
  for (mlir::ktdf::DataTransferOp transfer : transfers) {
    const auto transfer_class = classify(transfer, memory_tree, resource_kinds);
    if (transfer_class == TransferClass::None) {
      continue;
    }
    LDBG(1) << "Candidate transfer at " << transfer.getLoc();
    if (transfer.hasMulticast()) {
      LDBG(1) << "  already multicast";
      continue;
    }

    auto groups = groupTiles(transfer, tiles, footprint);
    if (!groups) {
      continue;
    }
    if (transfer_class == TransferClass::CoreToCore) {
      return transfer.emitError("core-to-core multicast is not supported yet");
    }

    LDBG(1) << "  " << groups->size() << " multicast group(s)";
    mlir::OpBuilder builder(transfer);
    llvm::SmallVector<mlir::Value> multicast_info;
    for (const auto& group : *groups) {
      auto consumers = mlir::ktdf::ConstructComputeTileGroupOp::create(
          builder, transfer.getLoc(), group);
      multicast_info.push_back(mlir::ktdf::ConstructMulticastGroupOp::create(
          builder, transfer.getLoc(), consumers.getResult()));
    }
    transfer.setMulticastInfo(multicast_info);
  }
  return mlir::success();
}

}  // namespace

//===----------------------------------------------------------------------===//
// Pass Registration
//===----------------------------------------------------------------------===//

std::unique_ptr<mlir::Pass> scheduler::createMulticastCreationPass() {
  return std::make_unique<MulticastCreationPass>();
}

std::unique_ptr<mlir::Pass> scheduler::createMulticastCreationPass(
    const SchedulerExtContext& scheduler_ctx) {
  return std::make_unique<MulticastCreationPass>(scheduler_ctx);
}
