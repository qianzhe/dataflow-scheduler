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
// How the auto-tuner evaluates candidates. The cost model, which says what a
// candidate costs and which of two costs is better, is separate work; the
// auto-tuner only calls it through CostModel, and keeps the best candidate.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_COSTMODEL_H_
#define DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_COSTMODEL_H_

#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "dataflow-scheduler/Transforms/AutoTuner/SearchSpace.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"

namespace scheduler::autotuner {

/// The cost of a candidate. What it means is up to the cost model that gives
/// it: the auto-tuner only keeps it and hands it back to the model's
/// isBetter().
struct Cost {
  double value = 0;
};

/// Evaluates candidates, and says which of two costs is better.
class CostModel {
 public:
  virtual ~CostModel() = default;

  /// The cost of `assignment`, a legal candidate of `program`. The IR is not
  /// to be changed: a model that needs the candidate applied works on its own
  /// copy.
  virtual Cost evaluate(mlir::ModuleOp program,
                        const Assignment& assignment) = 0;

  /// The acceptance rule: whether `a` is better than `b`.
  [[nodiscard]] virtual bool isBetter(const Cost& a, const Cost& b) const = 0;

  /// Prints `cost`, for the search trace.
  virtual void print(const Cost& cost, llvm::raw_ostream& os) const = 0;
};

/// Stands in until the real cost model exists: every candidate costs the
/// same, so the search keeps its start point.
class DummyCostModel : public CostModel {
 public:
  Cost evaluate(mlir::ModuleOp /*program*/,
                const Assignment& /*assignment*/) override {
    return {};
  }
  [[nodiscard]] bool isBetter(const Cost& /*a*/,
                              const Cost& /*b*/) const override {
    return false;
  }
  void print(const Cost& /*cost*/, llvm::raw_ostream& os) const override {
    os << "-";
  }
};

/// For tests only: the cost of a candidate is its distance from a target
/// candidate, and lower is better.
///
/// The distance is the sum over the tile sizes of how many values of its
/// domain lie between the candidate's and the target's, and over the sets of
/// loops of the number of pairs of loops the two orders put the other way
/// round. A step of one tile size to the next value of its domain, or a swap
/// of two adjacent loops, changes it by exactly 1, so from any candidate a
/// descent by such steps reaches the target unless a restriction is in the
/// way.
class SyntheticCostModel : public CostModel {
 public:
  SyntheticCostModel(const SearchSpace& space, Candidate target)
      : space_(space), target_(std::move(target)) {}

  Cost evaluate(mlir::ModuleOp program, const Assignment& assignment) override;
  [[nodiscard]] bool isBetter(const Cost& a, const Cost& b) const override {
    return a.value < b.value;
  }
  void print(const Cost& cost, llvm::raw_ostream& os) const override {
    os << llvm::format("%g", cost.value);
  }

 private:
  const SearchSpace& space_;
  Candidate target_;
};

/// Evaluates candidates of one program with a cost model, at most a given
/// number of times, and keeps the best candidate.
class CandidateEvaluator {
 public:
  CandidateEvaluator(CostModel& model, mlir::ModuleOp program,
                     const SearchSpace& space, uint64_t max_evaluations)
      : model_(model),
        program_(program),
        space_(space),
        max_evaluations_(max_evaluations) {}

  /// The cost of `candidate`, which is legal. A candidate evaluated before is
  /// not evaluated again. nullopt if it was not evaluated before and the
  /// budget is spent.
  std::optional<Cost> evaluate(const Candidate& candidate);

  /// Whether `a` is better than `b` by the cost model.
  [[nodiscard]] bool isBetter(const Cost& a, const Cost& b) const {
    return model_.isBetter(a, b);
  }

  [[nodiscard]] bool isExhausted() const {
    return num_evaluations_ >= max_evaluations_;
  }
  [[nodiscard]] uint64_t getNumEvaluations() const { return num_evaluations_; }

  /// The best candidate evaluated so far: the first evaluated, replaced only
  /// by one that is better, so ties keep the earlier.
  [[nodiscard]] const std::optional<Candidate>& getBest() const {
    return best_;
  }

  [[nodiscard]] const CostModel& getModel() const { return model_; }

 private:
  CostModel& model_;
  mlir::ModuleOp program_;
  const SearchSpace& space_;
  uint64_t max_evaluations_;
  uint64_t num_evaluations_ = 0;
  std::map<std::vector<unsigned>, Cost> cache_;
  std::optional<Candidate> best_;
  Cost best_cost_;
};

/// A key that identifies `candidate` among those of one search space.
std::vector<unsigned> getCandidateKey(const Candidate& candidate);

/// Prints the values `candidate` gives the symbols of `space`.
void printCandidate(const SearchSpace& space, const Candidate& candidate,
                    llvm::raw_ostream& os);

}  // namespace scheduler::autotuner

#endif  // DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_COSTMODEL_H_
