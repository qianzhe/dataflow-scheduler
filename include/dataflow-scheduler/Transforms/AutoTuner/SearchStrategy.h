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
// How the auto-tuner walks a search space.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_SEARCHSTRATEGY_H_
#define DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_SEARCHSTRATEGY_H_

#include <cstdint>

#include "dataflow-scheduler/Transforms/AutoTuner/CostModel.h"
#include "dataflow-scheduler/Transforms/AutoTuner/Restrictions.h"
#include "dataflow-scheduler/Transforms/AutoTuner/SearchSpace.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Support/LLVM.h"

namespace scheduler::autotuner {

/// A way to walk a search space.
class SearchStrategy {
 public:
  virtual ~SearchStrategy() = default;

  /// The best legal candidate found, or failure if no legal one was found.
  virtual mlir::FailureOr<Candidate> search(const SearchSpace& space,
                                            const RestrictionSet& restrictions,
                                            CandidateEvaluator& evaluator) = 0;
};

/// Steepest descent: from the start point, move to the best legal neighbor
/// while it is better, until none is or the evaluation budget is spent.
///
/// The start point is the original order of every set and the smallest value
/// of every tile size. If that is not legal, it is the first legal candidate
/// of a scan of the tile sizes in lexicographic order of their value indices,
/// the first tile size most significant, with the original orders. The scan
/// checks at most `max_checks` candidates.
///
/// The neighbors of a candidate are, in this order: for each tile size, its
/// next value and then its previous one; then for each set, each swap of the
/// loops at two adjacent depths, outermost first. Of equally good neighbors,
/// the first is taken.
class GreedyDescent : public SearchStrategy {
 public:
  /// With `trace`, each step is printed to it.
  GreedyDescent(uint64_t max_checks, llvm::raw_ostream* trace)
      : max_checks_(max_checks), trace_(trace) {}

  mlir::FailureOr<Candidate> search(const SearchSpace& space,
                                    const RestrictionSet& restrictions,
                                    CandidateEvaluator& evaluator) override;

 private:
  uint64_t max_checks_;
  llvm::raw_ostream* trace_;
};

}  // namespace scheduler::autotuner

#endif  // DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_SEARCHSTRATEGY_H_
