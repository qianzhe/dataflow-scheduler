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
// The rules by which -address-assignment gives memory to allocations: which
// allocations it places, how large each is, how it is aligned, and what is
// free when a program starts. They are shared with the auto-tuner, which has
// to know before the tile sizes are chosen whether the buffers will fit.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_TRANSFORMS_ADDRESSASSIGNMENTUTILS_H_
#define DATAFLOW_SCHEDULER_TRANSFORMS_ADDRESSASSIGNMENTUTILS_H_

#include <cstddef>
#include <cstdint>

#include "dataflow-scheduler/Analysis/ArchViews/MemoryTree.h"
#include "dataflow-scheduler/Analysis/MemoryTracker.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Alignment.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"

namespace scheduler {

/// Gets the allocations of \p scope that -address-assignment places: the
/// memref.alloc and memref.alloca ops that name a memory space, in pre-order,
/// stopping at a nested module so each program is collected on its own.
[[nodiscard]] auto collectAddressedAllocations(mlir::ModuleOp scope)
    -> llvm::SmallVector<mlir::Operation*>;

/// Gets the dynamic sizes of \p alloc, a memref.alloc or memref.alloca.
[[nodiscard]] auto getAllocationDynamicSizes(mlir::Operation* alloc)
    -> mlir::OperandRange;

/// Tries to get a constant upper bound of the dynamic size \p size from
/// ValueBounds.
[[nodiscard]] auto getDynamicSizeUpperBound(mlir::Value size)
    -> llvm::FailureOr<int64_t>;

/// Tries to get the number of bytes an allocation of \p type with the static
/// shape \p shape spans: (largest element offset + 1) x element bytes. The
/// largest offset follows from the layout's strides and offset, so it is not
/// simply the product of the shape.
[[nodiscard]] auto getAllocationSizeInBytes(mlir::MemRefType type,
                                            llvm::ArrayRef<int64_t> shape)
    -> llvm::FailureOr<size_t>;

/// Gets the alignment \p alloc asks for, or 1.
[[nodiscard]] auto getAllocationAlignment(mlir::Operation* alloc)
    -> llvm::Align;

/// Turns \p tracker from the state after the previous program into the state
/// on entry to the program whose allocations are \p allocs.
///
/// The non-global memories the program allocates from start over at their
/// reserved offset, because nothing is kept in them from one program to the
/// next. Global memory is how one program hands its results to the next, so
/// it keeps what earlier programs allocated in it.
void enterProgram(MemoryTracker& tracker,
                  const arch_view::MemoryTree& memory_tree,
                  llvm::ArrayRef<mlir::Operation*> allocs);

}  // namespace scheduler

#endif  // DATAFLOW_SCHEDULER_TRANSFORMS_ADDRESSASSIGNMENTUTILS_H_
