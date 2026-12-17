//===------------------------------------------------------------*- c++ -*-===//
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
/// Lowering of the `multicast_info` of a memory-to-core `ktdf.data_transfer`
/// to DFIR multicast groups.
///
/// A multicast transfer sits in one body shared by all cores of a program
/// unit. Each of its `ktdf_lowering.construct_multicast_group`s becomes, right
/// before the transfer,
///
///   %p = uniform.query_map(map:<same-core store unit>, key:%iter_arg)
///   %g = dataflow.create_multicast_group(%p -> ())
///          {count = 0, group_id = <id>, num_consumers = <size>}
///
/// and, with more than one group, a `def_immutable_mapping` + `query_map`
/// picks the group of each core. The picked value is the transfer's
/// `multicast_info`.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_CONVERSION_KTDFLOWTODFIR_MULTICASTLOWERING_H_
#define DATAFLOW_SCHEDULER_CONVERSION_KTDFLOWTODFIR_MULTICASTLOWERING_H_

#include <optional>

#include "dataflow-scheduler/Analysis/ArchViews/RoutingGraph.h"
#include "dataflow-scheduler/Conversion/backend/ScheduleIRToDFIR/KTDFLowToDFIR/UnitTypeDiscovery.h"
#include "dataflow-scheduler/Dialect/Dataflow/Dataflow.h"
#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDFLowering/KTDFLowering.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"

namespace scheduler {

/// What `emitMulticastInfo` needs to lower the groups of one transfer. Built
/// and checked by `planMulticast` before any IR is created.
struct MulticastPlan {
  mlir::dataflow::ProgramUnitOp program_unit;
  /// The distinct groups of the transfer, in `multicast_info` order.
  llvm::SmallVector<mlir::ktdf_lowering::ConstructMulticastGroupOp> groups;
  /// For each unit of the program unit, the index of its group in `groups`.
  llvm::SmallVector<unsigned> group_of_unit;
  /// The store units the producers are selected from, one per core.
  const llvm::SmallVector<mlir::Value, 4>* producer_units = nullptr;
};

/// Checks the `multicast_info` of @p op and plans its lowering. Returns
/// `std::nullopt` for a transfer without `multicast_info`.
///
/// Fails, with an error on @p op or its group, when:
///   - a group is not a `ktdf_lowering.construct_multicast_group` (no group
///     id) or has a producer tile (core-to-core, not supported yet);
///   - @p op is not inside a `dataflow.program_unit`, or two of its units
///     share a core;
///   - the groups do not partition the cores of the program unit;
///   - the device has no unique store unit paired with the program unit's
///     load unit, or the function has no unit of it on some core;
///   - the cores of a group do not provably read the same source.
llvm::FailureOr<std::optional<MulticastPlan>> planMulticast(
    mlir::ktdf::DataTransferOp op, const ResourceToUnits& components,
    const arch_view::RoutingGraph& routing_graph);

/// Creates the DFIR groups of @p plan at @p builder's insertion point and
/// returns the value to use as the transfer's `multicast_info`.
mlir::Value emitMulticastInfo(mlir::OpBuilder& builder, mlir::Location loc,
                              const MulticastPlan& plan);

}  // namespace scheduler

#endif  // DATAFLOW_SCHEDULER_CONVERSION_KTDFLOWTODFIR_MULTICASTLOWERING_H_
