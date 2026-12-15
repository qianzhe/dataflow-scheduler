//===-- MulticastInvariant.h ------------------------------------*- c++ -*-===//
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
// A debugging check that no pass drops the multicast_info of a transfer.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_TRANSFORMS_MULTICASTINVARIANT_H_
#define DATAFLOW_SCHEDULER_TRANSFORMS_MULTICASTINVARIANT_H_

#include <string>
#include <utility>

#include "llvm/ADT/SmallVector.h"

namespace mlir {
class Operation;
class PassManager;
}  // namespace mlir

namespace scheduler {

/// The number of multicast-carrying transfers of each function in `root`
/// (`root` included), keyed by the function's symbol path. Functions without
/// one are left out.
using MulticastTransferCounts =
    llvm::SmallVector<std::pair<std::string, unsigned>>;
auto countMulticastTransfers(mlir::Operation* root) -> MulticastTransferCounts;

/// Makes every pass that `pm` runs check that it leaves each function with at
/// least as many multicast-carrying transfers as it found. A pass that leaves
/// fewer, or removes such a function, is reported as an error on the function,
/// and the process exits. Transfers may be split or cloned, so the count may
/// grow. Meant for debugging (`-verify-multicast-preserved`); it walks the IR
/// twice per pass.
void addMulticastPreservedInstrumentation(mlir::PassManager& pm);

}  // namespace scheduler

#endif  // DATAFLOW_SCHEDULER_TRANSFORMS_MULTICASTINVARIANT_H_
