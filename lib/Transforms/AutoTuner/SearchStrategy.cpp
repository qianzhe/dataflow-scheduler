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

#include "dataflow-scheduler/Transforms/AutoTuner/SearchStrategy.h"

#include <utility>

#include "llvm/Support/Debug.h"
#include "llvm/Support/DebugLog.h"

#define DEBUG_TYPE "optimize-loop-order-and-tiling"

using namespace mlir;

namespace scheduler::autotuner {

namespace {

/// The neighbors of `candidate`, in the order they are visited.
llvm::SmallVector<Candidate> getNeighbors(const SearchSpace& space,
                                          const Candidate& candidate) {
  llvm::SmallVector<Candidate> neighbors;
  for (auto [i, tile] : llvm::enumerate(space.tiles)) {
    unsigned index = candidate.tile_indices[i];
    if (index + 1 < tile.values.size()) {
      neighbors.push_back(candidate);
      ++neighbors.back().tile_indices[i];
    }
    if (index > 0) {
      neighbors.push_back(candidate);
      --neighbors.back().tile_indices[i];
    }
  }
  for (auto [g, group] : llvm::enumerate(space.orders)) {
    for (unsigned d = 0; d + 1 < group.size(); ++d) {
      neighbors.push_back(candidate);
      auto& order = neighbors.back().orders[g];
      std::swap(order[d], order[d + 1]);
    }
  }
  return neighbors;
}

/// Moves `candidate` to the next tile point of the scan, with the last tile
/// size least significant. False after the last point.
bool advanceTiles(const SearchSpace& space, Candidate& candidate) {
  for (unsigned i = space.tiles.size(); i-- > 0;) {
    if (++candidate.tile_indices[i] < space.tiles[i].values.size()) return true;
    candidate.tile_indices[i] = 0;
  }
  return false;
}

}  // namespace

FailureOr<Candidate> GreedyDescent::search(const SearchSpace& space,
                                           const RestrictionSet& restrictions,
                                           CandidateEvaluator& evaluator) {
  auto isLegal = [&](const Candidate& candidate) {
    return restrictions.check(candidate.toAssignment(space)).empty();
  };
  const CostModel& model = evaluator.getModel();
  auto print = [&](StringRef what, const Candidate& candidate,
                   std::optional<Cost> cost) {
    LLVM_DEBUG({
      llvm::dbgs() << "  " << what << ": ";
      printCandidate(space, candidate, llvm::dbgs());
      llvm::dbgs() << ", cost ";
      if (cost)
        model.print(*cost, llvm::dbgs());
      else
        llvm::dbgs() << "not evaluated";
      llvm::dbgs() << "\n";
    });
  };

  // The start point, or else the first legal one of the scan.
  Candidate current = Candidate::getStart(space);
  uint64_t num_checks = 1;
  bool found = isLegal(current);
  while (!found && num_checks < max_checks_ && advanceTiles(space, current)) {
    ++num_checks;
    found = isLegal(current);
  }
  if (!found) {
    LDBG() << "no legal start point in " << num_checks << " checks";
    return failure();
  }

  std::optional<Cost> current_cost = evaluator.evaluate(current);
  print(num_checks == 1 ? "start" : "start (scanned)", current, current_cost);
  if (!current_cost) {
    LLVM_DEBUG(llvm::dbgs() << "  stop: evaluation budget spent\n");
    return current;
  }

  while (true) {
    std::optional<Candidate> best;
    std::optional<Cost> best_cost;
    bool cut = false;
    for (const Candidate& neighbor : getNeighbors(space, current)) {
      if (!isLegal(neighbor)) continue;
      std::optional<Cost> cost = evaluator.evaluate(neighbor);
      if (!cost) {
        cut = true;
        break;
      }
      if (!best || evaluator.isBetter(*cost, *best_cost)) {
        best = neighbor;
        best_cost = cost;
      }
    }
    if (!best || !evaluator.isBetter(*best_cost, *current_cost)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "  stop: "
                 << (cut ? "evaluation budget spent" : "no better neighbor")
                 << "\n");
      break;
    }
    current = std::move(*best);
    current_cost = best_cost;
    print("move", current, current_cost);
    if (evaluator.isExhausted()) {
      LLVM_DEBUG(llvm::dbgs() << "  stop: evaluation budget spent\n");
      break;
    }
  }
  return current;
}

}  // namespace scheduler::autotuner
