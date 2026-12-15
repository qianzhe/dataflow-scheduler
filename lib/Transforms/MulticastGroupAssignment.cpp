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
// MulticastGroupAssignment: replace each ktdf multicast group with operand-free
// ktdf_lowering groups that carry its hardware id, one right before each
// transfer that uses it.
//
//===----------------------------------------------------------------------===//

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <utility>

#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "dataflow-scheduler/Dialect/KTDFLowering/KTDFLowering.h"
#include "dataflow-scheduler/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

#define PASS_NAME "multicast-group-assignment"
#define DEBUG_TYPE PASS_NAME

using namespace scheduler;

namespace scheduler {
#define GEN_PASS_DEF_MULTICASTGROUPASSIGNMENTPASS
#include "dataflow-scheduler/Transforms/Passes.h.inc"
}  // namespace scheduler

namespace {

using TilePoint = llvm::SmallVector<int64_t>;

/// What makes two groups the same group: the producer, if any, and the set of
/// consumers.
using GroupKey =
    std::pair<std::optional<TilePoint>, llvm::SmallVector<TilePoint>>;

/// The most multicast groups one program may use on @p device , if the device
/// says. `ktdf_arch` does not describe the limit yet, so there is none; this is
/// the one place to change once it does.
auto getMaxMulticastGroups(const mlir::ktdf_arch::Device& /*device*/)
    -> std::optional<unsigned> {
  return std::nullopt;
}

struct MulticastGroupAssignmentPass
    : public impl::MulticastGroupAssignmentPassBase<
          MulticastGroupAssignmentPass> {
  void runOnOperation() override {
    LDBG(1) << "========= " PASS_NAME " =========";
    mlir::ModuleOp module_op = getOperation();

    std::optional<unsigned> max_groups;
    bool device_queried = false;
    llvm::SmallVector<mlir::func::FuncOp> funcs;
    module_op.walk([&](mlir::func::FuncOp func) { funcs.push_back(func); });
    for (mlir::func::FuncOp func : funcs) {
      bool has_groups = false;
      func.walk([&](mlir::ktdf::ConstructMulticastGroupOp) {
        has_groups = true;
        return mlir::WalkResult::interrupt();
      });
      if (!has_groups) continue;
      if (!device_queried) {
        device_queried = true;
        auto& device_manager = getAnalysis<mlir::ktdf_arch::DeviceManager>();
        const auto* device = device_manager.getOrImportDevice();
        if (!device) {
          module_op->emitError(PASS_NAME ": failed to import the device spec");
          return signalPassFailure();
        }
        max_groups = getMaxMulticastGroups(*device);
      }
      if (mlir::failed(checkTransfers(func)) ||
          mlir::failed(assignGroups(func, max_groups))) {
        return signalPassFailure();
      }
    }
  }

 private:
  /// Every multicast_info operand of a transfer is a ktdf multicast group, and
  /// the transfer is inside a stage.
  static auto checkTransfers(mlir::func::FuncOp func) -> mlir::LogicalResult;

  /// Gives each distinct group its id, dense from 0 in program order, checks
  /// their number against @p max_groups , and replaces the groups with
  /// ktdf_lowering groups, one copy right before each transfer that uses it.
  static auto assignGroups(mlir::func::FuncOp func,
                           std::optional<unsigned> max_groups)
      -> mlir::LogicalResult;
};

auto MulticastGroupAssignmentPass::checkTransfers(mlir::func::FuncOp func)
    -> mlir::LogicalResult {
  mlir::WalkResult result =
      func.walk([&](mlir::ktdf::DataTransferOp transfer) -> mlir::WalkResult {
        if (!transfer.hasMulticast()) return mlir::WalkResult::advance();
        if (!transfer->getParentOfType<mlir::ktdf::StageOp>()) {
          transfer.emitOpError(
              "carries multicast_info but is not inside a ktdf.stage");
          return mlir::WalkResult::interrupt();
        }
        for (mlir::Value info : transfer.getMulticastInfo()) {
          if (!info.getDefiningOp<mlir::ktdf::ConstructMulticastGroupOp>()) {
            transfer.emitOpError(
                "expects every multicast_info operand to be defined by "
                "ktdf.construct_multicast_group");
            return mlir::WalkResult::interrupt();
          }
        }
        return mlir::WalkResult::advance();
      });
  return mlir::failure(result.wasInterrupted());
}

auto MulticastGroupAssignmentPass::assignGroups(
    mlir::func::FuncOp func, std::optional<unsigned> max_groups)
    -> mlir::LogicalResult {
  llvm::SmallVector<mlir::ktdf::ConstructMulticastGroupOp> groups;
  func.walk(
      [&](mlir::ktdf::ConstructMulticastGroupOp op) { groups.push_back(op); });

  // What a lowered group is made of: its id, consumer points, and producer.
  struct Lowered {
    int32_t id;
    llvm::SmallVector<TilePoint> consumers;
    std::optional<TilePoint> producer;
  };
  std::map<GroupKey, int32_t> ids;
  llvm::DenseMap<mlir::Operation*, Lowered> lowered;
  for (mlir::ktdf::ConstructMulticastGroupOp group : groups) {
    if (group->use_empty()) continue;
    auto consumers = group.getConsumerTileGroup();
    if (!consumers) {
      return group.emitOpError(
          "expects its consumers to be defined by "
          "ktdf.construct_compute_tile_group");
    }
    std::optional<TilePoint> producer;
    if (group.getProducer()) {
      auto producer_tile = group.getProducerTile();
      if (!producer_tile) {
        return group.emitOpError(
            "expects its producer to be defined by "
            "ktdf.construct_compute_tile_group");
      }
      // The verifier ensures a single producer tile. A producer is carried
      // through, for the lowering to DFIR to reject.
      producer = llvm::to_vector(producer_tile.getTilePoint(0));
    }

    llvm::SmallVector<TilePoint> points = consumers.getTilePoints();
    llvm::SmallVector<TilePoint> sorted = points;
    llvm::sort(sorted);
    const auto next_id = static_cast<int32_t>(ids.size());
    const int32_t id =
        ids.try_emplace({producer, std::move(sorted)}, next_id).first->second;
    lowered[group] = {id, std::move(points), std::move(producer)};
  }

  // The hardware (re)initialises a group's state for the transfer that
  // follows it, so each transfer gets its own copies, right before it. The
  // copies move with the stage body, and the lowering to DFIR then emits them
  // in each program unit next to the transfer.
  func.walk([&](mlir::ktdf::DataTransferOp transfer) {
    mlir::OpBuilder builder(transfer);
    for (mlir::OpOperand& operand : transfer.getMulticastInfoMutable()) {
      auto group =
          operand.get().getDefiningOp<mlir::ktdf::ConstructMulticastGroupOp>();
      const Lowered& info = lowered.at(group);
      auto op = mlir::ktdf_lowering::ConstructMulticastGroupOp::create(
          builder, group.getLoc(), info.consumers, info.id,
          info.producer ? std::optional<llvm::ArrayRef<int64_t>>(*info.producer)
                        : std::nullopt);
      LDBG(1) << "  multicast group " << info.id << ": " << op;
      operand.set(op.getResult());
    }
  });
  for (mlir::ktdf::ConstructMulticastGroupOp group : groups) group.erase();

  // The compute-tile groups only named the tiles of the groups above.
  func.walk([](mlir::ktdf::ConstructComputeTileGroupOp op) {
    if (op->use_empty()) op.erase();
  });

  const auto num_ids = static_cast<unsigned>(ids.size());
  if (max_groups && num_ids > *max_groups) {
    return func.emitError(PASS_NAME ": ")
           << num_ids << " multicast groups, but the device supports at most "
           << *max_groups;
  }
  LDBG(1) << "@" << func.getSymName() << ": " << num_ids
          << " multicast group id(s)";
  return mlir::success();
}

}  // namespace

std::unique_ptr<mlir::Pass> scheduler::createMulticastGroupAssignmentPass() {
  return std::make_unique<MulticastGroupAssignmentPass>();
}
