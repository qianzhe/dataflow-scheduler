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
// Pass: -optimize-loop-order-and-tiling
//
// Chooses values for the symbols (ktdf.tiling.reserve_size ops) left in the IR
// by -symbolize-loop-order-and-data-transfer, i.e. the loop order of each
// candidate set and the tile sizes, and applies them to the IR.
//
// The values are to be chosen by the auto-tuner, of which the extraction of
// the search space and the restrictions are in place. Until the search is, a
// fixed test input is applied, or the values given by the `assignment` option
// once they are checked.
//
//===----------------------------------------------------------------------===//

#include "dataflow-scheduler/Analysis/MemoryTrackerAnalysis.h"
#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "dataflow-scheduler/Transforms/AddressAssignmentUtils.h"
#include "dataflow-scheduler/Transforms/AutoTuner/Restrictions.h"
#include "dataflow-scheduler/Transforms/AutoTuner/SearchSpace.h"
#include "dataflow-scheduler/Transforms/AutoTuner/TargetInfo.h"
#include "dataflow-scheduler/Transforms/Passes.h"
#include "dataflow-scheduler/Transforms/Utils/LoopOrderSymbols.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"

#define PASS_NAME "optimize-loop-order-and-tiling"
#define DEBUG_TYPE PASS_NAME

using namespace mlir;

namespace scheduler {
#define GEN_PASS_DEF_OPTIMIZELOOPORDERANDTILINGPASS
#include "dataflow-scheduler/Transforms/Passes.h.inc"
}  // namespace scheduler

namespace {

static LogicalResult resolveSymbols(
    const llvm::DenseMap<Value, int64_t>& symbolValues) {
  // Applies values to symbols in the IR. Each key of `symbolValues` must be the
  // result of a ktdf.tiling.reserve_size op (a tile size or a loop position
  // created by -symbolize-loop-order-and-data-transfer). It is replaced with an
  // index constant holding the given value, and the reserve_size op is erased.
  SmallVector<std::pair<mlir::ktdf::TilingReserveSizeOp, int64_t>> resolved;
  // Step 1: Check every symbol before changing anything.
  for (auto [symbol, value] : symbolValues) {
    auto reserveOp = symbol.getDefiningOp<mlir::ktdf::TilingReserveSizeOp>();
    if (!reserveOp) {
      mlir::emitError(symbol.getLoc())
          << "resolveSymbols: value is not the result of a "
             "ktdf.tiling.reserve_size";
      return failure();
    }
    int64_t minValue = reserveOp.getMinValue().getSExtValue();
    int64_t divisibility = reserveOp.getDivisibility().getSExtValue();
    if (value < minValue) {
      reserveOp.emitError() << "resolveSymbols: value " << value
                            << " is below the symbol's min_value " << minValue;
      return failure();
    }
    if (divisibility > 1 && value % divisibility != 0) {
      reserveOp.emitError()
          << "resolveSymbols: value " << value
          << " is not divisible by the symbol's divisibility " << divisibility;
      return failure();
    }
    resolved.push_back({reserveOp, value});
  }

  // Step 2: Replace each symbol with a constant.
  for (auto [reserveOp, value] : resolved) {
    OpBuilder builder(reserveOp);
    Value constant =
        arith::ConstantIndexOp::create(builder, reserveOp.getLoc(), value);
    reserveOp.getResult().replaceAllUsesWith(constant);
    reserveOp.erase();
  }
  return success();
}

static llvm::DenseMap<Value, int64_t> makeTestSymbolValues(Operation* root) {
  // [TEMP FUNCTION] Generate a test input for resolveSymbols(). Every tile size
  // is 2, and every candidate set keeps its original loop order, i.e.
  // positions[d] = d.
  llvm::DenseMap<Value, int64_t> symbolValues;
  root->walk([&](mlir::ktdf::TilingReserveSizeOp reserveOp) {
    // Loop position symbols are tagged with their depth in the candidate set.
    if (auto depth = reserveOp->getAttrOfType<IntegerAttr>(
            scheduler::kLoopOrderDepthAttr))
      symbolValues[reserveOp.getResult()] = depth.getInt();
    else  // Everything else is a tile size.
      symbolValues[reserveOp.getResult()] = 2;
  });
  return symbolValues;
}

namespace autotuner = scheduler::autotuner;

/// Turns the values of the `assignment` option into a candidate for each
/// tuned program, i.e. each program with a search space. The values are one
/// per symbol of the tuned programs, in pre-order of the whole module. Emits
/// an error and fails if they do not fit the search spaces.
static FailureOr<SmallVector<std::optional<autotuner::Candidate>>>
parseAssignment(ModuleOp module, ArrayRef<ModuleOp> programs,
                ArrayRef<std::optional<autotuner::SearchSpace>> spaces,
                ArrayRef<int64_t> values) {
  llvm::DenseSet<Operation*> tuned;
  for (auto [program, space] : llvm::zip_equal(programs, spaces))
    if (space) tuned.insert(program);
  SmallVector<ktdf::TilingReserveSizeOp> symbols;
  module->walk<WalkOrder::PreOrder>([&](ktdf::TilingReserveSizeOp op) {
    if (tuned.contains(op->getParentOfType<ModuleOp>())) symbols.push_back(op);
  });
  if (symbols.size() != values.size()) {
    module.emitError() << "auto-tuner: the assignment has " << values.size()
                       << " values, but the tuned programs have "
                       << symbols.size() << " symbols";
    return failure();
  }
  llvm::DenseMap<Operation*, int64_t> value_of;
  for (auto [symbol, value] : llvm::zip_equal(symbols, values))
    value_of[symbol] = value;

  SmallVector<std::optional<autotuner::Candidate>> candidates;
  for (const std::optional<autotuner::SearchSpace>& space : spaces) {
    if (!space) {
      candidates.push_back(std::nullopt);
      continue;
    }
    autotuner::Candidate candidate;
    for (const autotuner::TileVar& tile : space->tiles) {
      int64_t value = value_of.lookup(tile.op);
      const auto* it = llvm::find(tile.values, value);
      if (it == tile.values.end()) {
        InFlightDiagnostic diag = ktdf::TilingReserveSizeOp(tile.op).emitError()
                                  << "auto-tuner: the assignment gives the "
                                     "tile size "
                                  << value
                                  << ", which is not one of its legal values [";
        llvm::interleaveComma(tile.values, diag);
        diag << "]";
        return failure();
      }
      candidate.tile_indices.push_back(it - tile.values.begin());
    }
    for (const autotuner::OrderGroup& group : space->orders) {
      SmallVector<int64_t> order = llvm::map_to_vector(
          group.positions, [&](ktdf::TilingReserveSizeOp position) {
            return value_of.lookup(position);
          });
      SmallVector<bool> seen(group.size(), false);
      bool is_permutation = llvm::all_of(order, [&](int64_t value) {
        if (value < 0 || value >= static_cast<int64_t>(group.size()) ||
            seen[value])
          return false;
        return seen[value] = true;
      });
      if (!is_permutation) {
        InFlightDiagnostic diag =
            ktdf::TilingReserveSizeOp(group.positions.front()).emitError()
            << "auto-tuner: the assignment gives the loop positions of this "
               "set the values [";
        llvm::interleaveComma(order, diag);
        diag << "], which are not a permutation of 0.." << group.size() - 1;
        return failure();
      }
      candidate.orders.push_back(llvm::map_to_vector(
          order, [](int64_t value) { return static_cast<unsigned>(value); }));
    }
    candidates.push_back(std::move(candidate));
  }
  return candidates;
}

struct OptimizeLoopOrderAndTilingPass
    : public scheduler::impl::OptimizeLoopOrderAndTilingPassBase<
          OptimizeLoopOrderAndTilingPass> {
  using OptimizeLoopOrderAndTilingPassBase<
      OptimizeLoopOrderAndTilingPass>::OptimizeLoopOrderAndTilingPassBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    // Step 1: Extract the search space of each program. A symbol of a form
    // the auto-tuner does not support is an error.
    // The programs are the module and the modules nested in it, as for
    // AddressAssignment. spaces[i] is set for the programs that are tuned.
    llvm::SmallVector<mlir::ModuleOp> programs{module};
    llvm::append_range(programs, module.getOps<mlir::ModuleOp>());
    llvm::SmallVector<std::optional<autotuner::SearchSpace>> spaces;
    for (mlir::ModuleOp program : programs) {
      FailureOr<autotuner::Extraction> extraction =
          autotuner::extractSearchSpace(program);
      if (failed(extraction)) return signalPassFailure();
      std::string name = autotuner::getProgramName(program);
      if (extraction->skip_reason)
        LDBG() << "skipping program " << name << ": "
               << *extraction->skip_reason;
      if (dumpSpace) {
        if (extraction->skip_reason) {
          llvm::errs() << "search space of program " << name
                       << ": skipped: " << *extraction->skip_reason << "\n";
        } else if (!extraction->space.empty()) {
          llvm::errs() << "search space of program " << name << ":\n";
          extraction->space.print(llvm::errs());
        }
      }
      if (extraction->skip_reason || extraction->space.empty())
        spaces.push_back(std::nullopt);
      else
        spaces.push_back(std::move(extraction->space));
    }

    // Step 2: Apply values to the symbols: those given, once checked, or
    // until the values are chosen, a fixed test input.
    if (!assignment.empty()) {
      if (failed(applyAssignment(module, programs, spaces)))
        signalPassFailure();
      return;
    }
    llvm::DenseMap<Value, int64_t> symbolValues = makeTestSymbolValues(module);
    if (failed(resolveSymbols(symbolValues))) return signalPassFailure();
  }

 private:
  /// Checks the values of the `assignment` option against the restrictions
  /// of each program, and applies them.
  LogicalResult applyAssignment(
      ModuleOp module, ArrayRef<ModuleOp> programs,
      ArrayRef<std::optional<autotuner::SearchSpace>> spaces) {
    FailureOr<SmallVector<std::optional<autotuner::Candidate>>> candidates =
        parseAssignment(module, programs, spaces, assignment);
    if (failed(candidates)) return failure();

    // The memory the programs allocate from. One tracker follows what is live
    // from program to program. It starts from what earlier passes have
    // allocated, and is a copy, so the tracker AddressAssignment uses later
    // is left alone.
    SmallVector<SmallVector<Operation*>> allocs =
        llvm::map_to_vector(programs, [](ModuleOp program) {
          return scheduler::collectAddressedAllocations(program);
        });
    std::optional<scheduler::MemoryTracker> memory;
    const scheduler::arch_view::MemoryTree* memory_tree = nullptr;
    if (llvm::any_of(allocs, [](const auto& list) { return !list.empty(); })) {
      if (!getAnalysis<ktdf_arch::DeviceManager>().getOrImportDevice()) {
        module.emitError(
            "auto-tuner: unable to import the device specification, which "
            "gives the memory capacities");
        return failure();
      }
      auto& tracker = getAnalysis<scheduler::MemoryTrackerAnalysis>();
      memory = tracker.getTracker();
      memory_tree = &tracker.getMemoryTree();
    }

    std::unique_ptr<autotuner::TargetInfo> target;
    if (maxTripCount > 0)
      target = std::make_unique<autotuner::FixedTargetInfo>(maxTripCount);
    else
      target = std::make_unique<autotuner::DeviceTargetInfo>();

    // The programs run in order, so each starts from what the ones before it
    // left in memory.
    llvm::DenseMap<Value, int64_t> symbolValues;
    for (auto [program, space, candidate, program_allocs] :
         llvm::zip_equal(programs, spaces, *candidates, allocs)) {
      ModuleOp program_op = program;
      if (memory)
        scheduler::enterProgram(*memory, *memory_tree, program_allocs);

      autotuner::Assignment values;
      if (candidate) {
        values = candidate->toAssignment(*space);
        FailureOr<autotuner::RestrictionSet> restrictions =
            autotuner::makeRestrictions(program_op, *target,
                                        memory ? &*memory : nullptr,
                                        program_allocs);
        if (failed(restrictions)) return failure();
        auto violations = restrictions->check(values);
        for (auto& [restriction, violation] : violations) {
          InFlightDiagnostic diag =
              mlir::emitError(violation.loc)
              << "auto-tuner: the assignment does not satisfy the restriction '"
              << restriction->name() << "': " << violation.message;
          diag.attachNote(program_op.getLoc())
              << "in program " << autotuner::getProgramName(program_op);
        }
        if (!violations.empty()) return failure();
      }

      // What the program allocates stays allocated in global memory for the
      // programs after it. The allocations of a program that is not tuned are
      // made as far as their sizes are known.
      if (memory) {
        FailureOr<autotuner::ProgramAllocations> allocations =
            autotuner::ProgramAllocations::analyze(program_allocs,
                                                   /*skip_unknown=*/!candidate);
        if (failed(allocations)) return failure();
        (void)allocations->allocate(*memory, values);
      }
      symbolValues.insert(values.begin(), values.end());
    }
    return resolveSymbols(symbolValues);
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> scheduler::createOptimizeLoopOrderAndTilingPass() {
  return std::make_unique<OptimizeLoopOrderAndTilingPass>();
}
