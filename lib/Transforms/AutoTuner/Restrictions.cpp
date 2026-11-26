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

#include "dataflow-scheduler/Transforms/AutoTuner/Restrictions.h"

#include <limits>

#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Transforms/AddressAssignmentUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#define DEBUG_TYPE "optimize-loop-order-and-tiling"

using namespace mlir;

namespace scheduler::autotuner {

//===----------------------------------------------------------------------===//
// SymbolicEvaluator
//===----------------------------------------------------------------------===//

namespace {

bool isEvaluatedOp(Operation* op) {
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivUIOp,
             arith::DivSIOp, arith::CeilDivUIOp, arith::CmpIOp,
             arith::SelectOp>(op);
}

}  // namespace

bool SymbolicEvaluator::dependsOnSymbol(Value value) {
  llvm::SmallVector<Value> worklist{value};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!visited.insert(current).second) continue;
    Operation* op = current.getDefiningOp();
    if (!op) continue;
    if (isa<ktdf::TilingReserveSizeOp>(op)) return true;
    llvm::append_range(worklist, op->getOperands());
  }
  return false;
}

LogicalResult SymbolicEvaluator::verify(Value value, Operation* user,
                                        StringRef what) {
  llvm::SmallVector<Value> worklist{value};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!visited.insert(current).second) continue;
    if (getConstantIntValue(current)) continue;

    Operation* op = current.getDefiningOp();
    if (!op) {
      InFlightDiagnostic diag = user->emitError()
                                << "auto-tuner: cannot evaluate " << what
                                << ": it depends on a block argument";
      diag.attachNote(current.getLoc()) << "the block argument";
      return failure();
    }
    if (isa<ktdf::TilingReserveSizeOp>(op)) continue;
    if (auto derive_size = dyn_cast<ktdf::TilingDeriveSizeOp>(op)) {
      worklist.push_back(derive_size.getTileSizes().back());
      continue;
    }
    if (!isEvaluatedOp(op)) {
      InFlightDiagnostic diag =
          user->emitError() << "auto-tuner: cannot evaluate " << what << ": '"
                            << op->getName() << "' is not supported";
      diag.attachNote(op->getLoc()) << "the unsupported op";
      return failure();
    }
    llvm::append_range(worklist, op->getOperands());
  }
  return success();
}

FailureOr<int64_t> SymbolicEvaluator::evaluate(Value value) {
  if (std::optional<int64_t> constant = getConstantIntValue(value))
    return *constant;
  if (auto it = cache_.find(value); it != cache_.end()) return it->second;

  Operation* op = value.getDefiningOp();
  if (!op) return failure();

  // Evaluates both operands of a binary op.
  auto evaluateOperands =
      [&](Operation* binary) -> FailureOr<std::pair<int64_t, int64_t>> {
    FailureOr<int64_t> lhs = evaluate(binary->getOperand(0));
    if (failed(lhs)) return failure();
    FailureOr<int64_t> rhs = evaluate(binary->getOperand(1));
    if (failed(rhs)) return failure();
    return std::make_pair(*lhs, *rhs);
  };

  FailureOr<int64_t> result =
      llvm::TypeSwitch<Operation*, FailureOr<int64_t>>(op)
          .Case([&](ktdf::TilingReserveSizeOp reserve) -> FailureOr<int64_t> {
            auto it = assignment_.find(reserve.getResult());
            if (it == assignment_.end()) return failure();
            return it->second;
          })
          // Every tile has the same size, so the size of the current one is
          // the tile size.
          .Case([&](ktdf::TilingDeriveSizeOp derive_size) {
            return evaluate(derive_size.getTileSizes().back());
          })
          .Case([&](arith::SelectOp select) -> FailureOr<int64_t> {
            FailureOr<int64_t> condition = evaluate(select.getCondition());
            if (failed(condition)) return failure();
            return evaluate(*condition ? select.getTrueValue()
                                       : select.getFalseValue());
          })
          .Case([&](arith::CmpIOp cmp) -> FailureOr<int64_t> {
            auto operands = evaluateOperands(cmp);
            if (failed(operands)) return failure();
            return static_cast<int64_t>(arith::applyCmpPredicate(
                cmp.getPredicate(), APInt(64, operands->first, true),
                APInt(64, operands->second, true)));
          })
          .Case([&](arith::AddIOp) -> FailureOr<int64_t> {
            auto operands = evaluateOperands(op);
            int64_t sum;
            if (failed(operands) ||
                __builtin_add_overflow(operands->first, operands->second, &sum))
              return failure();
            return sum;
          })
          .Case([&](arith::SubIOp) -> FailureOr<int64_t> {
            auto operands = evaluateOperands(op);
            int64_t difference;
            if (failed(operands) ||
                __builtin_sub_overflow(operands->first, operands->second,
                                       &difference))
              return failure();
            return difference;
          })
          .Case([&](arith::MulIOp) -> FailureOr<int64_t> {
            auto operands = evaluateOperands(op);
            int64_t product;
            if (failed(operands) ||
                __builtin_mul_overflow(operands->first, operands->second,
                                       &product))
              return failure();
            return product;
          })
          .Case([&](arith::DivSIOp) -> FailureOr<int64_t> {
            auto operands = evaluateOperands(op);
            if (failed(operands) || operands->second == 0 ||
                (operands->first == std::numeric_limits<int64_t>::min() &&
                 operands->second == -1))
              return failure();
            return operands->first / operands->second;
          })
          .Case<arith::DivUIOp, arith::CeilDivUIOp>(
              [&](Operation* division) -> FailureOr<int64_t> {
                auto operands = evaluateOperands(division);
                // Index values here are sizes, so a negative one is a value
                // the evaluator does not model, not a large unsigned one.
                if (failed(operands) || operands->first < 0 ||
                    operands->second <= 0)
                  return failure();
                auto [lhs, rhs] = *operands;
                if (isa<arith::DivUIOp>(division)) return lhs / rhs;
                return lhs == 0 ? 0 : (lhs - 1) / rhs + 1;
              })
          .Default([](Operation*) { return failure(); });

  if (succeeded(result)) cache_[value] = *result;
  return result;
}

//===----------------------------------------------------------------------===//
// RestrictionSet
//===----------------------------------------------------------------------===//

llvm::SmallVector<std::pair<const Restriction*, Violation>>
RestrictionSet::check(const Assignment& assignment) const {
  llvm::SmallVector<std::pair<const Restriction*, Violation>> violations;
  for (const std::unique_ptr<Restriction>& restriction : restrictions_)
    if (std::optional<Violation> violation = restriction->check(assignment))
      violations.push_back({restriction.get(), std::move(*violation)});
  return violations;
}

//===----------------------------------------------------------------------===//
// ProgramAllocations
//===----------------------------------------------------------------------===//

FailureOr<ProgramAllocations> ProgramAllocations::analyze(
    ArrayRef<Operation*> allocs, bool skip_unknown) {
  ProgramAllocations result;
  for (Operation* op : allocs) {
    auto type = cast<MemRefType>(op->getResult(0).getType());
    Allocation alloc{op,
                     cast<ResourceType>(type.getMemorySpace()),
                     getAllocationAlignment(op),
                     llvm::to_vector(type.getShape()),
                     {}};

    bool known = true;
    OperandRange dynamic_sizes = getAllocationDynamicSizes(op);
    unsigned dynamic_index = 0;
    for (auto [dim, size] : llvm::enumerate(alloc.shape)) {
      if (ShapedType::isStatic(size)) continue;
      Value dynamic_size = dynamic_sizes[dynamic_index++];
      if (SymbolicEvaluator::dependsOnSymbol(dynamic_size)) {
        if (skip_unknown) {
          known = false;
          break;
        }
        if (failed(SymbolicEvaluator::verify(dynamic_size, op,
                                             "the size of the buffer")))
          return failure();
        alloc.symbolic_sizes.push_back({dim, dynamic_size});
        continue;
      }
      FailureOr<int64_t> bound = getDynamicSizeUpperBound(dynamic_size);
      if (failed(bound)) {
        if (skip_unknown) {
          known = false;
          break;
        }
        op->emitError(
            "auto-tuner: cannot bound the size of the buffer, which does not "
            "depend on a symbol");
        return failure();
      }
      size = *bound;
    }

    if (!known) {
      LDBG() << "leaving out an allocation of unknown size: " << *op;
      continue;
    }
    result.allocations_.push_back(std::move(alloc));
  }
  return result;
}

FailureOr<size_t> ProgramAllocations::getSize(const Allocation& alloc,
                                              SymbolicEvaluator& evaluator) {
  llvm::SmallVector<int64_t> shape = alloc.shape;
  for (auto [dim, size] : alloc.symbolic_sizes) {
    FailureOr<int64_t> value = evaluator.evaluate(size);
    if (failed(value) || *value < 0) return failure();
    shape[dim] = *value;
  }
  return getAllocationSizeInBytes(
      cast<MemRefType>(alloc.op->getResult(0).getType()), shape);
}

std::optional<Violation> ProgramAllocations::allocate(
    MemoryTracker& tracker, const Assignment& assignment) const {
  const MemoryTracker entry = tracker;
  SymbolicEvaluator evaluator(assignment);

  auto printMemory = [](ResourceType memory) {
    std::string str;
    llvm::raw_string_ostream os(str);
    memory.print(os);
    return str;
  };

  for (const Allocation& alloc : allocations_) {
    std::optional<size_t> capacity = tracker.getCapacity(alloc.memory);
    if (!capacity) {
      return Violation{alloc.op->getLoc(),
                       "the device gives no capacity for the memory " +
                           printMemory(alloc.memory) + " of this buffer"};
    }

    FailureOr<size_t> size = getSize(alloc, evaluator);
    if (failed(size)) {
      return Violation{alloc.op->getLoc(),
                       "cannot compute the size of this buffer under the "
                       "assignment"};
    }

    llvm::Expected<size_t> address =
        tracker.allocate(alloc.memory, *size, alloc.alignment.value());
    if (address) continue;
    llvm::consumeError(address.takeError());

    // The total the program's buffers in this memory need, for the message.
    size_t needed = 0;
    for (const Allocation& other : allocations_) {
      if (other.memory != alloc.memory) continue;
      FailureOr<size_t> other_size = getSize(other, evaluator);
      if (succeeded(other_size)) needed += *other_size;
    }
    size_t free_bytes = *capacity - entry.getNextAvailableAddress(alloc.memory);

    std::string message;
    llvm::raw_string_ostream os(message);
    os << "the buffers in " << printMemory(alloc.memory) << " need " << needed
       << " bytes";
    if (needed <= free_bytes) os << " plus alignment";
    os << ", but only " << free_bytes << " of its " << *capacity
       << " bytes are free on entry to the program; this buffer is the first "
          "that does not fit";
    return Violation{alloc.op->getLoc(), std::move(message)};
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// EqualTileSizeRestriction
//===----------------------------------------------------------------------===//

std::optional<std::string> EqualTileSizeRestriction::excludes(
    const TileVar& tile, int64_t value) const {
  if (tile.extent % value == 0) return std::nullopt;
  std::string reason;
  llvm::raw_string_ostream os(reason);
  os << "it does not divide the " << tile.extent
     << " iterations of the loop, so the last tile would be partial";
  return reason;
}

/// The assignment that gives `tile` the value `value`, and no other symbol
/// any value. A value evaluated under it depends on `tile` alone.
static Assignment getPartialAssignment(const TileVar& tile, int64_t value) {
  Assignment assignment;
  assignment[ktdf::TilingReserveSizeOp(tile.op).getResult()] = value;
  return assignment;
}

//===----------------------------------------------------------------------===//
// TripCountRestriction
//===----------------------------------------------------------------------===//

FailureOr<std::unique_ptr<TripCountRestriction>> TripCountRestriction::create(
    ModuleOp program, int64_t max_trip_count) {
  llvm::SmallVector<scf::ForOp> loops;
  WalkResult result = program->walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (auto module = dyn_cast<ModuleOp>(op); module && module != program)
      return WalkResult::skip();
    auto loop = dyn_cast<scf::ForOp>(op);
    if (!loop) return WalkResult::advance();
    Value bounds[] = {loop.getLowerBound(), loop.getUpperBound(),
                      loop.getStep()};
    if (llvm::none_of(bounds, SymbolicEvaluator::dependsOnSymbol))
      return WalkResult::advance();
    for (Value bound : bounds)
      if (failed(SymbolicEvaluator::verify(bound, loop,
                                           "the trip count of the loop")))
        return WalkResult::interrupt();
    loops.push_back(loop);
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) return failure();
  return std::unique_ptr<TripCountRestriction>(
      new TripCountRestriction(std::move(loops), max_trip_count));
}

std::optional<Violation> TripCountRestriction::check(
    const Assignment& assignment) const {
  SymbolicEvaluator evaluator(assignment);
  for (scf::ForOp loop : loops_) {
    FailureOr<int64_t> lower = evaluator.evaluate(loop.getLowerBound());
    FailureOr<int64_t> upper = evaluator.evaluate(loop.getUpperBound());
    FailureOr<int64_t> step = evaluator.evaluate(loop.getStep());
    if (failed(lower) || failed(upper) || failed(step) || *step <= 0) {
      return Violation{loop.getLoc(),
                       "cannot compute the trip count of this loop under the "
                       "assignment"};
    }
    int64_t trip_count =
        *upper <= *lower ? 0 : (*upper - *lower - 1) / *step + 1;
    if (trip_count <= max_trip_count_) continue;

    std::string message;
    llvm::raw_string_ostream os(message);
    os << "this loop runs " << trip_count
       << " iterations, more than the limit of " << max_trip_count_;
    return Violation{loop.getLoc(), std::move(message)};
  }
  return std::nullopt;
}

std::optional<std::string> TripCountRestriction::excludes(const TileVar& tile,
                                                          int64_t value) const {
  Assignment assignment = getPartialAssignment(tile, value);
  SymbolicEvaluator evaluator(assignment);
  for (scf::ForOp loop : loops_) {
    // A bound that needs another symbol fails to evaluate, and is left to
    // the check of each candidate.
    FailureOr<int64_t> lower = evaluator.evaluate(loop.getLowerBound());
    FailureOr<int64_t> upper = evaluator.evaluate(loop.getUpperBound());
    FailureOr<int64_t> step = evaluator.evaluate(loop.getStep());
    if (failed(lower) || failed(upper) || failed(step) || *step <= 0) continue;
    int64_t trip_count =
        *upper <= *lower ? 0 : (*upper - *lower - 1) / *step + 1;
    if (trip_count <= max_trip_count_) continue;

    std::string reason;
    llvm::raw_string_ostream os(reason);
    os << "a loop would run " << trip_count
       << " iterations, more than the limit of " << max_trip_count_;
    return reason;
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// ParallelDistributionRestriction
//===----------------------------------------------------------------------===//

FailureOr<std::unique_ptr<ParallelDistributionRestriction>>
ParallelDistributionRestriction::create(ModuleOp program) {
  llvm::SmallVector<ktdf::ParallelOp> loops;
  WalkResult result = program->walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (auto module = dyn_cast<ModuleOp>(op); module && module != program)
      return WalkResult::skip();
    auto loop = dyn_cast<ktdf::ParallelOp>(op);
    if (!loop) return WalkResult::advance();
    if (llvm::none_of(loop.getUpperBounds(),
                      SymbolicEvaluator::dependsOnSymbol))
      return WalkResult::advance();
    for (Value bound : loop.getUpperBounds())
      if (failed(SymbolicEvaluator::verify(
              bound, loop, "the upper bound of the parallel loop")))
        return WalkResult::interrupt();
    loops.push_back(loop);
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) return failure();
  return std::unique_ptr<ParallelDistributionRestriction>(
      new ParallelDistributionRestriction(std::move(loops)));
}

std::optional<Violation> ParallelDistributionRestriction::check(
    const Assignment& assignment) const {
  SymbolicEvaluator evaluator(assignment);
  for (ktdf::ParallelOp loop : loops_) {
    int64_t num_instances = loop.getNumInstances();
    for (Value bound : loop.getUpperBounds()) {
      FailureOr<int64_t> upper = evaluator.evaluate(bound);
      if (failed(upper)) {
        return Violation{loop.getLoc(),
                         "cannot compute the upper bound of this parallel "
                         "loop under the assignment"};
      }
      if (num_instances > 0 && *upper % num_instances == 0) continue;

      std::string message;
      llvm::raw_string_ostream os(message);
      os << "the upper bound " << *upper
         << " of this parallel loop is not a multiple of its " << num_instances
         << " instances";
      return Violation{loop.getLoc(), std::move(message)};
    }
  }
  return std::nullopt;
}

std::optional<std::string> ParallelDistributionRestriction::excludes(
    const TileVar& tile, int64_t value) const {
  Assignment assignment = getPartialAssignment(tile, value);
  SymbolicEvaluator evaluator(assignment);
  for (ktdf::ParallelOp loop : loops_) {
    int64_t num_instances = loop.getNumInstances();
    for (Value bound : loop.getUpperBounds()) {
      // A bound that needs another symbol is left to the check of each
      // candidate.
      FailureOr<int64_t> upper = evaluator.evaluate(bound);
      if (failed(upper)) continue;
      if (num_instances > 0 && *upper % num_instances == 0) continue;

      std::string reason;
      llvm::raw_string_ostream os(reason);
      os << "the upper bound " << *upper
         << " of a parallel loop would not be a multiple of its "
         << num_instances << " instances";
      return reason;
    }
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// makeRestrictions
//===----------------------------------------------------------------------===//

FailureOr<RestrictionSet> makeRestrictions(ModuleOp program,
                                           const TargetInfo& target,
                                           const MemoryTracker* entry,
                                           ArrayRef<Operation*> allocs) {
  RestrictionSet restrictions;
  restrictions.add(std::make_unique<EqualTileSizeRestriction>());
  if (std::optional<int64_t> limit = target.getMaxLoopTripCount()) {
    auto trip_count = TripCountRestriction::create(program, *limit);
    if (failed(trip_count)) return failure();
    restrictions.add(std::move(*trip_count));
  }
  auto parallel = ParallelDistributionRestriction::create(program);
  if (failed(parallel)) return failure();
  if (!(*parallel)->empty()) restrictions.add(std::move(*parallel));
  if (entry && !allocs.empty()) {
    FailureOr<ProgramAllocations> allocations =
        ProgramAllocations::analyze(allocs, /*skip_unknown=*/false);
    if (failed(allocations)) return failure();
    restrictions.add(
        std::make_unique<MemoryRestriction>(std::move(*allocations), *entry));
  }
  return restrictions;
}

//===----------------------------------------------------------------------===//
// pruneDomains
//===----------------------------------------------------------------------===//

LogicalResult pruneDomains(SearchSpace& space,
                           const RestrictionSet& restrictions) {
  ArrayRef<std::unique_ptr<Restriction>> list = restrictions.getRestrictions();
  for (TileVar& tile : space.tiles) {
    llvm::SmallVector<int64_t> kept;
    // The pruned values of each restriction, in ascending order.
    llvm::SmallVector<llvm::SmallVector<PrunedValue>> pruned(list.size());
    for (int64_t value : tile.values) {
      bool excluded = false;
      for (auto [index, restriction] : llvm::enumerate(list)) {
        if (std::optional<std::string> reason =
                restriction->excludes(tile, value)) {
          pruned[index].push_back(
              {value, restriction->name().str(), std::move(*reason)});
          excluded = true;
          break;
        }
      }
      if (!excluded) kept.push_back(value);
    }
    tile.values = std::move(kept);
    for (auto& values : pruned)
      for (PrunedValue& value : values) tile.pruned.push_back(std::move(value));
    if (!tile.values.empty()) continue;

    // Say how many values each restriction ruled out, in restriction order.
    InFlightDiagnostic diag =
        ktdf::TilingReserveSizeOp(tile.op).emitError()
        << "auto-tuner: no tile size of the " << tile.extent
        << " iterations of the loop satisfies the restrictions:";
    llvm::SmallVector<std::pair<StringRef, unsigned>> counts;
    for (const std::unique_ptr<Restriction>& restriction :
         restrictions.getRestrictions()) {
      auto count = llvm::count_if(tile.pruned, [&](const PrunedValue& entry) {
        return entry.restriction == restriction->name();
      });
      if (count > 0)
        counts.push_back({restriction->name(), static_cast<unsigned>(count)});
    }
    llvm::interleave(
        counts,
        [&](const auto& entry) {
          diag << " '" << entry.first << "' rules out " << entry.second
               << (entry.second == 1 ? " value" : " values");
        },
        [&] { diag << ";"; });
    return failure();
  }
  return success();
}

}  // namespace scheduler::autotuner
