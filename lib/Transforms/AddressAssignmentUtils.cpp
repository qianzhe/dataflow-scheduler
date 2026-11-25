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

#include "dataflow-scheduler/Transforms/AddressAssignmentUtils.h"

#include "dataflow-scheduler/Analysis/Utils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/AlignmentAttrInterface.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

#define DEBUG_TYPE "address-assignment"

namespace scheduler {

auto collectAddressedAllocations(mlir::ModuleOp scope)
    -> llvm::SmallVector<mlir::Operation*> {
  llvm::SmallVector<mlir::Operation*> allocs;
  scope.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op) {
    if (op != scope.getOperation() && llvm::isa<mlir::ModuleOp>(op)) {
      return mlir::WalkResult::skip();
    }
    if (llvm::isa<mlir::memref::AllocOp, mlir::memref::AllocaOp>(op)) {
      auto type = llvm::cast<mlir::MemRefType>(op->getResult(0).getType());
      if (type.getMemorySpace()) {
        allocs.push_back(op);
      } else {
        LDBG(1) << "Skipping allocation with missing memory space: " << *op;
      }
    }
    return mlir::WalkResult::advance();
  });
  return allocs;
}

auto getAllocationDynamicSizes(mlir::Operation* alloc) -> mlir::OperandRange {
  if (auto op = llvm::dyn_cast<mlir::memref::AllocOp>(alloc)) {
    return op.getDynamicSizes();
  }
  return llvm::cast<mlir::memref::AllocaOp>(alloc).getDynamicSizes();
}

auto getDynamicSizeUpperBound(mlir::Value size) -> llvm::FailureOr<int64_t> {
  LDBG(1) << "  Dynamic dim: SSA value " << size;
  const auto maybe_bound = mlir::ValueBoundsConstraintSet::computeConstantBound(
      mlir::presburger::BoundType::UB, size, nullptr, true);
  if (llvm::failed(maybe_bound)) {
    LDBG(1) << "    Failed to compute constant upper bound";
    LDBG(1) << "    Note: ValueBoundsConstraintSet could not resolve the bound "
               "to a constant value.";
    LDBG(1) << "    This may require more sophisticated analysis or manual "
               "annotation.";
    return llvm::failure();
  }
  LDBG(1) << "    Computed upper bound: " << *maybe_bound;
  return *maybe_bound;
}

auto getAllocationSizeInBytes(mlir::MemRefType type,
                              llvm::ArrayRef<int64_t> shape)
    -> llvm::FailureOr<size_t> {
  llvm::SmallVector<int64_t> strides;
  int64_t offset;
  if (llvm::failed(
          type.getLayout().getStridesAndOffset(shape, strides, offset)) ||
      offset < 0 ||
      llvm::any_of(strides, [](int64_t stride) { return stride < 0; })) {
    LDBG() << "unsupported layout: " << type.getLayout();
    return llvm::failure();
  }

  // The largest element offset.
  auto max_offset = static_cast<size_t>(offset);
  for (auto [sz, stride] : llvm::zip_equal(shape, strides)) {
    size_t temp;
    if (__builtin_mul_overflow(sz - 1, stride, &temp) ||
        __builtin_add_overflow(max_offset, temp, &max_offset)) {
      LDBG() << "allocation too large";
      return llvm::failure();
    }
  }

  const auto element_bytes = tryGetSizeInBytes(type.getElementType());
  if (!element_bytes) {
    LDBG() << "unsupported element type";
    return llvm::failure();
  }

  size_t total_bytes;
  if (__builtin_mul_overflow(max_offset + 1, *element_bytes, &total_bytes)) {
    LDBG() << "allocation too large";
    return llvm::failure();
  }

  LDBG(1) << "  Total size: " << total_bytes << " bytes (" << max_offset + 1
          << " elements * " << *element_bytes << " bytes/element)";
  return total_bytes;
}

auto getAllocationAlignment(mlir::Operation* alloc) -> llvm::Align {
  if (auto iface = llvm::dyn_cast<mlir::AlignmentAttrOpInterface>(alloc)) {
    return iface.getMaybeAlign().valueOrOne();
  }
  return llvm::Align(1);
}

void enterProgram(MemoryTracker& tracker,
                  const arch_view::MemoryTree& memory_tree,
                  llvm::ArrayRef<mlir::Operation*> allocs) {
  llvm::SmallDenseSet<ResourceType> reusable;
  for (mlir::Operation* alloc : allocs) {
    const auto space = llvm::cast<ResourceType>(
        llvm::cast<mlir::MemRefType>(alloc->getResult(0).getType())
            .getMemorySpace());
    if (!memory_tree.isGlobalMemory(space)) {
      reusable.insert(space);
    }
  }
  tracker.reset(llvm::to_vector(reusable));
}

}  // namespace scheduler
