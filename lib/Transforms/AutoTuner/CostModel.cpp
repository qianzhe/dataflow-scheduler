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

#include "dataflow-scheduler/Transforms/AutoTuner/CostModel.h"

#include <cstdlib>

#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace scheduler::autotuner {

Cost SyntheticCostModel::evaluate(ModuleOp /*program*/,
                                  const Assignment& assignment) {
  int64_t distance = 0;
  for (auto [tile, target_index] :
       llvm::zip_equal(space_.tiles, target_.tile_indices)) {
    int64_t value =
        assignment.lookup(ktdf::TilingReserveSizeOp(tile.op).getResult());
    int64_t index = llvm::find(tile.values, value) - tile.values.begin();
    distance += std::abs(index - static_cast<int64_t>(target_index));
  }
  for (auto [group, target_order] :
       llvm::zip_equal(space_.orders, target_.orders)) {
    // depth_of[l] is the depth the order puts original loop l at.
    llvm::SmallVector<unsigned> depth_of(group.size());
    llvm::SmallVector<unsigned> target_depth_of(group.size());
    for (auto [depth, position] : llvm::enumerate(group.positions)) {
      depth_of[assignment.lookup(
          ktdf::TilingReserveSizeOp(position).getResult())] = depth;
      target_depth_of[target_order[depth]] = depth;
    }
    for (unsigned a = 0; a < group.size(); ++a)
      for (unsigned b = a + 1; b < group.size(); ++b)
        if ((depth_of[a] < depth_of[b]) !=
            (target_depth_of[a] < target_depth_of[b]))
          ++distance;
  }
  return {static_cast<double>(distance)};
}

std::vector<unsigned> getCandidateKey(const Candidate& candidate) {
  std::vector<unsigned> key(candidate.tile_indices.begin(),
                            candidate.tile_indices.end());
  for (const auto& order : candidate.orders)
    key.insert(key.end(), order.begin(), order.end());
  return key;
}

std::optional<Cost> CandidateEvaluator::evaluate(const Candidate& candidate) {
  std::vector<unsigned> key = getCandidateKey(candidate);
  if (auto it = cache_.find(key); it != cache_.end()) return it->second;
  if (isExhausted()) return std::nullopt;

  Cost cost = model_.evaluate(program_, candidate.toAssignment(space_));
  ++num_evaluations_;
  cache_.emplace(std::move(key), cost);
  if (!best_ || model_.isBetter(cost, best_cost_)) {
    best_ = candidate;
    best_cost_ = cost;
  }
  return cost;
}

void printCandidate(const SearchSpace& space, const Candidate& candidate,
                    llvm::raw_ostream& os) {
  os << "tiles [";
  llvm::interleaveComma(llvm::zip_equal(space.tiles, candidate.tile_indices),
                        os, [&](auto pair) {
                          auto [tile, index] = pair;
                          os << tile.values[index];
                        });
  os << "] orders [";
  llvm::interleaveComma(candidate.orders, os, [&](const auto& order) {
    os << "[";
    llvm::interleaveComma(order, os);
    os << "]";
  });
  os << "]";
}

}  // namespace scheduler::autotuner
