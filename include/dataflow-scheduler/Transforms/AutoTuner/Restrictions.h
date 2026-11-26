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
// The restrictions a candidate of the auto-tuner has to satisfy beyond those
// its reserve_size ops give: every tile has the same size (R3), every loop
// runs no more iterations than the hardware allows (R5), the buffers fit in
// memory (R6), and the iterations of a parallel loop divide evenly among its
// instances (R7).
//
// What a restriction rules out about one tile size on its own is pruned from
// that tile size's values before the search (pruneDomains()). The rest is
// checked for each candidate.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_RESTRICTIONS_H_
#define DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_RESTRICTIONS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "dataflow-scheduler/Analysis/ArchViews/MemoryTree.h"
#include "dataflow-scheduler/Analysis/MemoryTracker.h"
#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Transforms/AutoTuner/SearchSpace.h"
#include "dataflow-scheduler/Transforms/AutoTuner/TargetInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Alignment.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/Support/LLVM.h"

namespace scheduler::autotuner {

/// Evaluates index values that depend on symbols, with an assignment's values
/// in place of the symbols, by walking their definitions.
///
/// The ops it evaluates are arith.constant, addi, subi, muli, divui, divsi,
/// ceildivui, cmpi and select, ktdf.tiling.reserve_size, and
/// ktdf.tiling.derive_size, which is the last of its tile sizes because every
/// tile has the same size.
class SymbolicEvaluator {
 public:
  explicit SymbolicEvaluator(const Assignment& assignment)
      : assignment_(assignment) {}

  /// Whether `value` depends on a ktdf.tiling.reserve_size.
  [[nodiscard]] static bool dependsOnSymbol(mlir::Value value);

  /// Checks that `value` is made only of ops the evaluator supports. If not,
  /// emits an error at `user`, which uses `value` as `what`, and fails.
  static mlir::LogicalResult verify(mlir::Value value, mlir::Operation* user,
                                    llvm::StringRef what);

  /// The value of `value` under the assignment. Fails on an overflow, a
  /// division by zero, or a symbol the assignment has no value for.
  [[nodiscard]] mlir::FailureOr<int64_t> evaluate(mlir::Value value);

 private:
  const Assignment& assignment_;
  llvm::DenseMap<mlir::Value, int64_t> cache_;
};

/// Why a candidate does not satisfy a restriction.
struct Violation {
  /// Where: the op that does not satisfy the restriction.
  mlir::Location loc;
  /// What is wrong there.
  std::string message;
};

/// A restriction that has to be checked for each candidate.
class Restriction {
 public:
  virtual ~Restriction() = default;
  [[nodiscard]] virtual llvm::StringRef name() const = 0;
  /// nullopt if `assignment` satisfies the restriction.
  [[nodiscard]] virtual std::optional<Violation> check(
      const Assignment& assignment) const = 0;

  /// Why `value` of `tile` violates the restriction whatever the values of
  /// the other symbols are. nullopt if it does not, or if that depends on
  /// them. Only asked about values that the restrictions before it kept.
  [[nodiscard]] virtual std::optional<std::string> excludes(
      const TileVar& /*tile*/, int64_t /*value*/) const {
    return std::nullopt;
  }
};

/// The restrictions of one program.
class RestrictionSet {
 public:
  void add(std::unique_ptr<Restriction> restriction) {
    restrictions_.push_back(std::move(restriction));
  }

  /// The restrictions `assignment` does not satisfy, with why, in the order
  /// they were added. Empty if it satisfies all.
  [[nodiscard]] llvm::SmallVector<std::pair<const Restriction*, Violation>>
  check(const Assignment& assignment) const;

  [[nodiscard]] llvm::ArrayRef<std::unique_ptr<Restriction>> getRestrictions()
      const {
    return restrictions_;
  }

 private:
  llvm::SmallVector<std::unique_ptr<Restriction>> restrictions_;
};

/// The allocations of one program, as -address-assignment will make them: in
/// program order, each of the size and alignment it gives them.
class ProgramAllocations {
 public:
  /// Analyzes `allocs` (see collectAddressedAllocations()). A size that
  /// depends on a symbol is evaluated under the assignment; any other takes
  /// its ValueBounds upper bound, as in -address-assignment.
  ///
  /// With `skip_unknown`, an allocation whose size cannot be found is left
  /// out. Otherwise, an error is emitted on it and analysis fails.
  static mlir::FailureOr<ProgramAllocations> analyze(
      llvm::ArrayRef<mlir::Operation*> allocs, bool skip_unknown);

  /// Makes the allocations on `tracker`, with `assignment`'s values for the
  /// symbols. Stops at the first that does not fit, and says why.
  [[nodiscard]] std::optional<Violation> allocate(
      MemoryTracker& tracker, const Assignment& assignment) const;

 private:
  struct Allocation {
    mlir::Operation* op;
    ResourceType memory;
    llvm::Align alignment;
    /// The shape, with the dynamic sizes that do not depend on a symbol at
    /// their upper bound.
    llvm::SmallVector<int64_t> shape;
    /// The dimensions whose size depends on a symbol, and that size.
    llvm::SmallVector<std::pair<unsigned, mlir::Value>> symbolic_sizes;
  };

  /// The size of `alloc` in bytes under `evaluator`'s assignment.
  static mlir::FailureOr<size_t> getSize(const Allocation& alloc,
                                         SymbolicEvaluator& evaluator);

  llvm::SmallVector<Allocation> allocations_;
};

/// R3: every tile of a loop has the same size, i.e. no tile size leaves a
/// partial last tile. It concerns each tile size on its own, so it is only
/// ever pruned, never checked. The symbolic evaluator relies on it (a
/// derive_size is its tile size), so it comes first.
class EqualTileSizeRestriction : public Restriction {
 public:
  [[nodiscard]] llvm::StringRef name() const override {
    return "equal tile sizes";
  }
  [[nodiscard]] std::optional<Violation> check(
      const Assignment& /*assignment*/) const override {
    return std::nullopt;
  }
  [[nodiscard]] std::optional<std::string> excludes(
      const TileVar& tile, int64_t value) const override;
};

/// R5: every scf.for whose bounds depend on a symbol runs at most a given
/// number of iterations.
class TripCountRestriction : public Restriction {
 public:
  /// Fails, with an error emitted, if the bounds of a loop of `program` that
  /// depend on a symbol cannot be evaluated.
  static mlir::FailureOr<std::unique_ptr<TripCountRestriction>> create(
      mlir::ModuleOp program, int64_t max_trip_count);

  [[nodiscard]] llvm::StringRef name() const override {
    return "loop trip count";
  }
  [[nodiscard]] std::optional<Violation> check(
      const Assignment& assignment) const override;
  /// Rules out `value` if, with it, a loop whose trip count depends on `tile`
  /// alone runs too many iterations.
  [[nodiscard]] std::optional<std::string> excludes(
      const TileVar& tile, int64_t value) const override;

 private:
  TripCountRestriction(llvm::SmallVector<mlir::scf::ForOp> loops,
                       int64_t max_trip_count)
      : loops_(std::move(loops)), max_trip_count_(max_trip_count) {}

  llvm::SmallVector<mlir::scf::ForOp> loops_;
  int64_t max_trip_count_;
};

/// R7: every ktdf.parallel whose upper bound depends on a symbol has an upper
/// bound that is a multiple of its num_instances, so that each instance gets
/// the same number of iterations, as its lowering requires.
class ParallelDistributionRestriction : public Restriction {
 public:
  /// Fails, with an error emitted, if an upper bound of a ktdf.parallel of
  /// `program` that depends on a symbol cannot be evaluated.
  static mlir::FailureOr<std::unique_ptr<ParallelDistributionRestriction>>
  create(mlir::ModuleOp program);

  [[nodiscard]] llvm::StringRef name() const override {
    return "parallel loop divides evenly";
  }
  [[nodiscard]] std::optional<Violation> check(
      const Assignment& assignment) const override;
  /// Rules out `value` if, with it, a parallel loop whose upper bound depends
  /// on `tile` alone does not divide evenly.
  [[nodiscard]] std::optional<std::string> excludes(
      const TileVar& tile, int64_t value) const override;

  /// Whether there is no loop to check.
  [[nodiscard]] bool empty() const { return loops_.empty(); }

 private:
  explicit ParallelDistributionRestriction(
      llvm::SmallVector<mlir::ktdf::ParallelOp> loops)
      : loops_(std::move(loops)) {}

  llvm::SmallVector<mlir::ktdf::ParallelOp> loops_;
};

/// R6: the buffers of a program fit in memory, from the state of the memory
/// on entry to the program.
class MemoryRestriction : public Restriction {
 public:
  MemoryRestriction(ProgramAllocations allocations, MemoryTracker entry)
      : allocations_(std::move(allocations)), entry_(std::move(entry)) {}

  [[nodiscard]] llvm::StringRef name() const override {
    return "buffers fit in memory";
  }
  /// Allocates on a copy of the entry state, which is thrown away, so every
  /// candidate starts from the same state.
  [[nodiscard]] std::optional<Violation> check(
      const Assignment& assignment) const override {
    MemoryTracker tracker = entry_;
    return allocations_.allocate(tracker, assignment);
  }

 private:
  ProgramAllocations allocations_;
  MemoryTracker entry_;
};

/// Makes the restrictions of `program`, R3 first. `entry` is the state of
/// memory on entry to the program, and `allocs` its allocations; R6 is left
/// out when either is missing. R5 is left out when `target` has no trip-count
/// limit, and R7 when no ktdf.parallel depends on a symbol.
/// Fails, with an error emitted, if a value a restriction needs cannot be
/// evaluated.
mlir::FailureOr<RestrictionSet> makeRestrictions(
    mlir::ModuleOp program, const TargetInfo& target,
    const MemoryTracker* entry, llvm::ArrayRef<mlir::Operation*> allocs);

/// Removes from the values of each tile size of `space` those a restriction of
/// `restrictions` rules out on its own, asking the restrictions in order and
/// recording the first that rules a value out. Emits an error and fails if no
/// value of a tile size is left.
mlir::LogicalResult pruneDomains(SearchSpace& space,
                                 const RestrictionSet& restrictions);

}  // namespace scheduler::autotuner

#endif  // DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_RESTRICTIONS_H_
