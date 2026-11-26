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
// The values are chosen by the auto-tuner: for each program, it extracts the
// search space of its symbols and the restrictions on them, and searches the
// space with a cost model. The `assignment` option gives values instead,
// which are only checked.
//
//===----------------------------------------------------------------------===//

#include "dataflow-scheduler/Analysis/MemoryTrackerAnalysis.h"
#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "dataflow-scheduler/Transforms/AddressAssignmentUtils.h"
#include "dataflow-scheduler/Transforms/AutoTuner/CostModel.h"
#include "dataflow-scheduler/Transforms/AutoTuner/Restrictions.h"
#include "dataflow-scheduler/Transforms/AutoTuner/SearchSpace.h"
#include "dataflow-scheduler/Transforms/AutoTuner/SearchStrategy.h"
#include "dataflow-scheduler/Transforms/AutoTuner/TargetInfo.h"
#include "dataflow-scheduler/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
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

namespace autotuner = scheduler::autotuner;

/// The values of the `option` option (`assignment` or `synthetic-target`),
/// by symbol. They are one per symbol of the tuned programs, i.e. of the
/// programs with a search space, in pre-order of the whole module. Emits an
/// error and fails if their number does not match.
static FailureOr<llvm::DenseMap<Operation*, int64_t>> collectGivenValues(
    ModuleOp module, ArrayRef<ModuleOp> programs,
    ArrayRef<std::optional<autotuner::SearchSpace>> spaces,
    ArrayRef<int64_t> values, StringRef option) {
  llvm::DenseSet<Operation*> tuned;
  for (auto [program, space] : llvm::zip_equal(programs, spaces))
    if (space) tuned.insert(program);
  SmallVector<ktdf::TilingReserveSizeOp> symbols;
  module->walk<WalkOrder::PreOrder>([&](ktdf::TilingReserveSizeOp op) {
    if (tuned.contains(op->getParentOfType<ModuleOp>())) symbols.push_back(op);
  });
  if (symbols.size() != values.size()) {
    module.emitError() << "auto-tuner: the " << option << " has "
                       << values.size()
                       << " values, but the tuned programs have "
                       << symbols.size() << " symbols";
    return failure();
  }
  llvm::DenseMap<Operation*, int64_t> value_of;
  for (auto [symbol, value] : llvm::zip_equal(symbols, values))
    value_of[symbol] = value;
  return value_of;
}

/// The candidate of `space` that `value_of` gives, from the `option` option.
/// Emits an error and fails if a value is not in the search space, saying
/// why when a restriction pruned it.
static FailureOr<autotuner::Candidate> makeCandidate(
    const autotuner::SearchSpace& space,
    const llvm::DenseMap<Operation*, int64_t>& value_of, StringRef option) {
  autotuner::Candidate candidate;
  for (const autotuner::TileVar& tile : space.tiles) {
    int64_t value = value_of.lookup(tile.op);
    const auto* it = llvm::find(tile.values, value);
    if (it != tile.values.end()) {
      candidate.tile_indices.push_back(it - tile.values.begin());
      continue;
    }
    InFlightDiagnostic diag = ktdf::TilingReserveSizeOp(tile.op).emitError()
                              << "auto-tuner: the " << option
                              << " gives the tile size " << value;
    const auto* pruned =
        llvm::find_if(tile.pruned, [&](const autotuner::PrunedValue& entry) {
          return entry.value == value;
        });
    if (pruned != tile.pruned.end()) {
      diag << ", which the restriction '" << pruned->restriction
           << "' rules out: " << pruned->reason;
    } else {
      diag << ", which is not one of its legal values [";
      llvm::interleaveComma(tile.values, diag);
      diag << "]";
    }
    return failure();
  }
  for (const autotuner::OrderGroup& group : space.orders) {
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
          << "auto-tuner: the " << option
          << " gives the loop positions of this set the values [";
      llvm::interleaveComma(order, diag);
      diag << "], which are not a permutation of 0.." << group.size() - 1;
      return failure();
    }
    candidate.orders.push_back(llvm::map_to_vector(
        order, [](int64_t value) { return static_cast<unsigned>(value); }));
  }
  return candidate;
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
      if (extraction->skip_reason || extraction->space.empty())
        spaces.push_back(std::nullopt);
      else
        spaces.push_back(std::move(extraction->space));
    }

    // Step 2: Choose the values of the symbols of each program, and apply
    // them.
    if (failed(tunePrograms(module, programs, spaces))) signalPassFailure();
  }

 private:
  /// Chooses the values of the symbols of each tuned program, or with the
  /// `assignment` option checks the given ones, and applies them. A program
  /// that is not tuned is left alone.
  LogicalResult tunePrograms(
      ModuleOp module, ArrayRef<ModuleOp> programs,
      MutableArrayRef<std::optional<autotuner::SearchSpace>> spaces) {
    // The given values, if any. They become candidates once each program's
    // search space is pruned.
    std::optional<llvm::DenseMap<Operation*, int64_t>> given;
    if (!assignment.empty()) {
      auto values = collectGivenValues(module, programs, spaces, assignment,
                                       "assignment");
      if (failed(values)) return failure();
      given = std::move(*values);
    }

    // The targets of the test-only synthetic cost model.
    std::optional<llvm::DenseMap<Operation*, int64_t>> targets;
    if (costModel == "synthetic") {
      auto values = collectGivenValues(module, programs, spaces,
                                       syntheticTarget, "synthetic-target");
      if (failed(values)) return failure();
      targets = std::move(*values);
    } else if (costModel != "dummy") {
      module.emitError() << "auto-tuner: unknown cost-model '" << costModel
                         << "', expected 'dummy' or 'synthetic'";
      return failure();
    }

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
    for (auto [program, space, program_allocs] :
         llvm::zip_equal(programs, spaces, allocs)) {
      ModuleOp program_op = program;
      if (memory)
        scheduler::enterProgram(*memory, *memory_tree, program_allocs);

      autotuner::Assignment values;
      if (space) {
        FailureOr<autotuner::RestrictionSet> restrictions =
            autotuner::makeRestrictions(program_op, *target,
                                        memory ? &*memory : nullptr,
                                        program_allocs);
        if (failed(restrictions)) return failure();

        // What a restriction rules out about one tile size on its own never
        // enters the search space.
        if (failed(autotuner::pruneDomains(*space, *restrictions)))
          return failure();
        LLVM_DEBUG({
          llvm::dbgs() << "search space of program "
                       << autotuner::getProgramName(program_op) << ":\n";
          space->print(llvm::dbgs());
        });

        std::optional<autotuner::Candidate> synthetic_target;
        if (targets) {
          FailureOr<autotuner::Candidate> target_candidate =
              makeCandidate(*space, *targets, "synthetic-target");
          if (failed(target_candidate)) return failure();
          synthetic_target = std::move(*target_candidate);
        }

        autotuner::Candidate chosen;
        if (given) {
          FailureOr<autotuner::Candidate> given_candidate =
              makeCandidate(*space, *given, "assignment");
          if (failed(given_candidate)) return failure();
          auto violations =
              restrictions->check(given_candidate->toAssignment(*space));
          reportViolations(program_op, violations,
                           "the assignment does not satisfy");
          if (!violations.empty()) return failure();
          chosen = std::move(*given_candidate);
        } else {
          FailureOr<autotuner::Candidate> found =
              search(program_op, *space, *restrictions, synthetic_target);
          if (failed(found)) return failure();
          chosen = std::move(*found);
        }
        values = chosen.toAssignment(*space);
      }

      // What the program allocates stays allocated in global memory for the
      // programs after it. The allocations of a program that is not tuned are
      // made as far as their sizes are known.
      if (memory) {
        FailureOr<autotuner::ProgramAllocations> allocations =
            autotuner::ProgramAllocations::analyze(program_allocs,
                                                   /*skip_unknown=*/!space);
        if (failed(allocations)) return failure();
        (void)allocations->allocate(*memory, values);
      }
      symbolValues.insert(values.begin(), values.end());
    }
    return resolveSymbols(symbolValues);
  }

  /// Searches the space of `program` for the best legal candidate.
  FailureOr<autotuner::Candidate> search(
      ModuleOp program, const autotuner::SearchSpace& space,
      const autotuner::RestrictionSet& restrictions,
      const std::optional<autotuner::Candidate>& synthetic_target) {
    std::unique_ptr<autotuner::CostModel> model;
    if (synthetic_target)
      model = std::make_unique<autotuner::SyntheticCostModel>(
          space, *synthetic_target);
    else
      model = std::make_unique<autotuner::DummyCostModel>();
    autotuner::CandidateEvaluator evaluator(*model, program, space,
                                            maxEvaluations);
    autotuner::GreedyDescent strategy(maxEvaluations);

    std::string name = autotuner::getProgramName(program);
    LLVM_DEBUG(llvm::dbgs() << "search of program " << name << ":\n");
    FailureOr<autotuner::Candidate> best =
        strategy.search(space, restrictions, evaluator);
    if (failed(best)) {
      // Say why the start point is not legal.
      auto violations = restrictions.check(
          autotuner::Candidate::getStart(space).toAssignment(space));
      reportViolations(program, violations,
                       "no legal candidate found; the start point does not "
                       "satisfy");
      return failure();
    }
    LLVM_DEBUG({
      llvm::dbgs() << "  result: ";
      autotuner::printCandidate(space, *best, llvm::dbgs());
      llvm::dbgs() << " after " << evaluator.getNumEvaluations()
                   << " evaluations\n";
    });
    return best;
  }

  /// Reports each violation on its op, as "auto-tuner: <what> the restriction
  /// ...", with a note at `program`.
  static void reportViolations(
      ModuleOp program,
      ArrayRef<std::pair<const autotuner::Restriction*, autotuner::Violation>>
          violations,
      StringRef what) {
    for (const auto& [restriction, violation] : violations) {
      InFlightDiagnostic diag = mlir::emitError(violation.loc)
                                << "auto-tuner: " << what
                                << " the restriction '" << restriction->name()
                                << "': " << violation.message;
      diag.attachNote(program.getLoc())
          << "in program " << autotuner::getProgramName(program);
    }
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> scheduler::createOptimizeLoopOrderAndTilingPass() {
  return std::make_unique<OptimizeLoopOrderAndTilingPass>();
}
