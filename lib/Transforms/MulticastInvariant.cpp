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
// MulticastInvariant: check that no pass drops the multicast_info of a
// transfer.
//
//===----------------------------------------------------------------------===//

#include "dataflow-scheduler/Transforms/MulticastInvariant.h"

#include <algorithm>
#include <memory>
#include <mutex>

#include "dataflow-scheduler/Dialect/Agen/Agen.h"
#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"

using namespace scheduler;

namespace {

// `@outer::@inner::@func`, from the symbol names of the function and the
// operations around it. Unnamed modules are left out.
auto symbolPath(mlir::Operation* op) -> std::string {
  std::string path;
  for (; op; op = op->getParentOp()) {
    auto name = op->getAttrOfType<mlir::StringAttr>(
        mlir::SymbolTable::getSymbolAttrName());
    if (!name) continue;
    path = path.empty() ? ("@" + name.getValue()).str()
                        : ("@" + name.getValue() + "::" + path).str();
  }
  return path;
}

class MulticastPreservedInstrumentation : public mlir::PassInstrumentation {
 public:
  void runBeforePass(mlir::Pass* pass, mlir::Operation* op) override {
    MulticastTransferCounts counts = countMulticastTransfers(op);
    if (counts.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    before_[{pass, op}] = std::move(counts);
  }

  void runAfterPass(mlir::Pass* pass, mlir::Operation* op) override {
    MulticastTransferCounts before = take(pass, op);
    if (before.empty()) return;

    llvm::StringMap<unsigned> after;
    llvm::StringMap<mlir::Operation*> funcs;
    for (auto& [path, count] : countMulticastTransfers(op)) {
      after[path] = count;
    }
    op->walk([&](mlir::func::FuncOp func) { funcs[symbolPath(func)] = func; });

    // A pass may move a function's body into a new function (wrap-program-dfir
    // renames @f to @f_body in a nested module). Transfers in functions that
    // did not exist before the pass can make up for that many lost ones.
    llvm::StringMap<unsigned> before_map;
    for (auto& [path, count] : before) before_map[path] = count;
    unsigned moved = 0;
    for (auto& entry : after) {
      if (!before_map.contains(entry.getKey())) moved += entry.getValue();
    }
    unsigned lost = 0;
    for (auto& [path, count] : before) {
      lost += count - std::min(count, after.lookup(path));
    }
    if (lost <= moved) return;

    bool dropped = false;
    for (auto& [path, count] : before) {
      const unsigned now = after.lookup(path);
      if (now >= count) continue;
      dropped = true;
      mlir::Operation* at = funcs.lookup(path);
      (at ? at : op)->emitError("pass '")
          << passName(pass) << "' dropped multicast_info: function " << path
          << (at ? "" : " (removed by the pass)") << " had " << count
          << " multicast transfer(s) before it and " << now << " after it";
    }
    if (dropped) {
      llvm::report_fatal_error("-verify-multicast-preserved failed",
                               /*gen_crash_diag=*/false);
    }
  }

  void runAfterPassFailed(mlir::Pass* pass, mlir::Operation* op) override {
    take(pass, op);
  }

 private:
  static auto passName(mlir::Pass* pass) -> llvm::StringRef {
    llvm::StringRef argument = pass->getArgument();
    return argument.empty() ? pass->getName() : argument;
  }

  auto take(mlir::Pass* pass, mlir::Operation* op) -> MulticastTransferCounts {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = before_.find({pass, op});
    if (it == before_.end()) return {};
    MulticastTransferCounts counts = std::move(it->second);
    before_.erase(it);
    return counts;
  }

  // Nested pass managers run on functions in parallel.
  std::mutex mutex_;
  llvm::DenseMap<std::pair<mlir::Pass*, mlir::Operation*>,
                 MulticastTransferCounts>
      before_;
};

}  // namespace

auto scheduler::countMulticastTransfers(mlir::Operation* root)
    -> MulticastTransferCounts {
  MulticastTransferCounts counts;
  root->walk([&](mlir::func::FuncOp func) {
    unsigned count = 0;
    // A ktdf.data_transfer, and after ktdflowering-to-dfir the agen transfers
    // it lowers to.
    func.walk([&](mlir::Operation* op) {
      if (auto transfer = mlir::dyn_cast<mlir::ktdf::DataTransferOp>(op)) {
        if (transfer.hasMulticast()) ++count;
      } else if (auto composite =
                     mlir::dyn_cast<mlir::agen::CompositeLoadAndStoreOp>(op)) {
        if (composite.getMulticastInfo()) ++count;
      } else if (auto indirect = mlir::dyn_cast<
                     mlir::agen::CompositeIndirectLoadAndStoreOp>(op)) {
        if (indirect.getMulticastInfo()) ++count;
      } else if (auto load = mlir::dyn_cast<mlir::agen::VectorLoadOp>(op)) {
        if (load.getMulticastInfo()) ++count;
      }
    });
    if (count != 0) counts.emplace_back(symbolPath(func), count);
  });
  return counts;
}

void scheduler::addMulticastPreservedInstrumentation(mlir::PassManager& pm) {
  pm.addInstrumentation(std::make_unique<MulticastPreservedInstrumentation>());
}
