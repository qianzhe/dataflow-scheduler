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

#include "dataflow-scheduler/Conversion/backend/ScheduleIRToDFIR/KTDFLowToDFIR/MulticastLowering.h"

#include "dataflow-scheduler/Conversion/Utils/Utils.h"
#include "dataflow-scheduler/Conversion/backend/ScheduleIRToDFIR/KTDFLowToDFIR/Utils.h"
#include "dataflow-scheduler/Dialect/Uniform/Uniform.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#define DEBUG_TYPE "ktdflowering-to-dfir"

using namespace scheduler;

namespace {

using RoutingGraph = arch_view::RoutingGraph;
using ResourceKind = RoutingGraph::ResourceNode::ResourceKind;

/// Returns the flat core id of a program-unit unit, or nullopt if the unit is
/// not a `dataflow.get_unit` with a `core` attribute.
std::optional<int64_t> getUnitCore(mlir::Value unit) {
  auto get_unit = unit.getDefiningOp<mlir::dataflow::GetUnitOp>();
  if (!get_unit) return std::nullopt;
  auto core = get_unit->getAttrOfType<mlir::IntegerAttr>("core");
  if (!core) return std::nullopt;
  return core.getInt();
}

bool isNodeOfKind(const RoutingGraph& graph, RoutingGraph::NodeId id,
                  ResourceKind kind) {
  auto node = graph.getNode(id);
  return node && node->kind == kind;
}

/// Returns the kinds of the load/store units that store back what
/// @p load_kind loads: units S with a datapath from a memory @p load_kind
/// writes into to S, and from S to a memory @p load_kind reads from. For
/// MNILU (DDR -> MNILU -> L1) on `sample_device` that is MNISU
/// (L1 -> MNISU -> DDR).
llvm::SmallVector<ResourceType> findPairedStoreKinds(const RoutingGraph& graph,
                                                     ResourceType load_kind) {
  llvm::DenseSet<RoutingGraph::NodeId> read_from;   // memory -> load unit
  llvm::DenseSet<RoutingGraph::NodeId> written_to;  // load unit -> memory
  for (RoutingGraph::NodeId load : graph.getNodeIdsForResource(load_kind)) {
    for (RoutingGraph::NodeId next : graph.getNeighbors(load)) {
      if (isNodeOfKind(graph, next, ResourceKind::Memory))
        written_to.insert(next);
    }
    for (RoutingGraph::NodeId node : graph.getAllNodeIds()) {
      if (!isNodeOfKind(graph, node, ResourceKind::Memory)) continue;
      if (llvm::is_contained(graph.getNeighbors(node), load))
        read_from.insert(node);
    }
  }

  llvm::SetVector<ResourceType> kinds;
  for (RoutingGraph::NodeId node : graph.getAllNodeIds()) {
    auto info = graph.getNode(node);
    if (!info || info->kind != ResourceKind::LoadStoreUnit ||
        info->resource == load_kind) {
      continue;
    }
    const bool fed_by_dst = llvm::any_of(written_to, [&](auto mem) {
      return llvm::is_contained(graph.getNeighbors(mem), node);
    });
    const bool feeds_src = llvm::any_of(graph.getNeighbors(node), [&](auto n) {
      return read_from.contains(n);
    });
    if (fed_by_dst && feeds_src) kinds.insert(info->resource);
  }
  return kinds.takeVector();
}

/// Returns true if @p a and @p b are the same value or equal constants.
bool isSameValue(mlir::Value a, mlir::Value b) {
  if (a == b) return true;
  auto ca = mlir::getConstantIntValue(a);
  auto cb = mlir::getConstantIntValue(b);
  return ca && cb && *ca == *cb;
}

/// Resolves @p value as the core of program-unit unit @p unit sees it: the
/// iteration argument becomes @p unit, and a `query_map` over a
/// `def_immutable_mapping` becomes the entry of its resolved key. Values
/// defined outside @p body are the same for every core. Returns null for any
/// other value computed inside @p body.
mlir::Value resolveForUnit(mlir::Value value, mlir::Value unit,
                           mlir::Region& body) {
  mlir::Value iter_arg = body.front().getArgument(0);
  if (value == iter_arg) return unit;
  if (!body.isAncestor(value.getParentRegion())) return value;

  auto query = value.getDefiningOp<mlir::uniform::QueryMapOp>();
  if (!query) return nullptr;
  auto map =
      query.getMap().getDefiningOp<mlir::uniform::DefImmutableMappingOp>();
  if (!map) return nullptr;
  mlir::Value key = resolveForUnit(query.getKey(), unit, body);
  if (!key) return nullptr;
  for (auto [k, v] : llvm::zip(map.getKeys(), map.getValues())) {
    mlir::Value resolved_key = resolveForUnit(k, unit, body);
    if (resolved_key && isSameValue(resolved_key, key))
      return resolveForUnit(v, unit, body);
  }
  return nullptr;
}

/// Checks that all cores of each group read the same source: the source
/// memref and subscripts of @p op are computed in the shared body, and differ
/// between cores only through the iteration argument, which the body reads
/// through `query_map`s. Every such query (and any direct use of the
/// iteration argument) reached from the source must resolve to the same value
/// for all cores of a group. Destinations are free and not looked at.
mlir::LogicalResult checkSameSource(mlir::ktdf::DataTransferOp op,
                                    const MulticastPlan& plan) {
  mlir::dataflow::ProgramUnitOp program_unit = plan.program_unit;
  mlir::Region& body = program_unit.getRegion();
  mlir::Value iter_arg = body.front().getArgument(0);

  // The per-core leaves of the source's backward slice inside the body.
  llvm::SetVector<mlir::Value> leaves;
  llvm::SmallVector<mlir::Value> worklist{op.getSource()};
  llvm::append_range(worklist, op.getSourceIndices());
  llvm::DenseSet<mlir::Value> visited;
  while (!worklist.empty()) {
    mlir::Value value = worklist.pop_back_val();
    if (!visited.insert(value).second) continue;
    if (!body.isAncestor(value.getParentRegion())) continue;
    if (value == iter_arg || value.getDefiningOp<mlir::uniform::QueryMapOp>()) {
      leaves.insert(value);
      continue;
    }
    // A value computed in the body depends on its operands; a block argument
    // of a nested op (a loop induction variable) on the op's operands.
    mlir::Operation* producer = value.getDefiningOp();
    if (!producer) producer = value.getParentRegion()->getParentOp();
    llvm::append_range(worklist, producer->getOperands());
  }

  mlir::ValueRange units = program_unit.getUnits();
  for (auto [index, group_op] : llvm::enumerate(plan.groups)) {
    mlir::ktdf_lowering::ConstructMulticastGroupOp group = group_op;
    // The first unit of the group sets the reference.
    std::optional<unsigned> first;
    for (auto [u, g] : llvm::enumerate(plan.group_of_unit)) {
      if (g != index) continue;
      if (!first) {
        first = u;
        continue;
      }
      for (mlir::Value leaf : leaves) {
        mlir::Value ref = resolveForUnit(leaf, units[*first], body);
        mlir::Value other = resolveForUnit(leaf, units[u], body);
        if (!ref || !other) {
          return op.emitError()
                 << "multicast group " << group.getGroupId()
                 << ": cannot resolve the source of the transfer per core";
        }
        if (!isSameValue(ref, other)) {
          return op.emitError()
                 << "multicast group " << group.getGroupId() << ": cores "
                 << *getUnitCore(units[*first]) << " and "
                 << *getUnitCore(units[u]) << " read different sources";
        }
      }
    }
  }
  return mlir::success();
}

}  // namespace

llvm::FailureOr<std::optional<MulticastPlan>> scheduler::planMulticast(
    mlir::ktdf::DataTransferOp op, const ResourceToUnits& components,
    const arch_view::RoutingGraph& routing_graph) {
  if (op.getMulticastInfo().empty()) return std::optional<MulticastPlan>{};

  MulticastPlan plan;
  for (mlir::Value info : op.getMulticastInfo()) {
    auto group =
        info.getDefiningOp<mlir::ktdf_lowering::ConstructMulticastGroupOp>();
    if (!group) {
      return op.emitError(
          "multicast_info must be a ktdf_lowering.construct_multicast_group "
          "(run multicast-group-assignment before ktdf-to-ktdflowering)");
    }
    if (!group.isMemoryToComputeTile()) {
      return group.emitOpError("core-to-core multicast is not supported yet");
    }
    if (!llvm::is_contained(plan.groups, group)) plan.groups.push_back(group);
  }

  plan.program_unit = op->getParentOfType<mlir::dataflow::ProgramUnitOp>();
  if (!plan.program_unit) {
    return op.emitError("multicast transfer must be inside a program unit");
  }

  // Each core of the program unit must be in exactly one group, and each
  // consumer of a group must be a core of the program unit: num_consumers
  // counts the cores that issue the load.
  mlir::ValueRange units = plan.program_unit.getUnits();
  llvm::DenseSet<int64_t> cores;
  for (mlir::Value unit : units) {
    auto core = getUnitCore(unit);
    if (!core) {
      return op.emitError(
          "multicast transfer: program unit operand must be a "
          "dataflow.get_unit with a 'core' attribute");
    }
    if (!cores.insert(*core).second) {
      return op.emitError() << "multicast transfer: more than one unit of the "
                               "program unit is on core "
                            << *core;
    }
    std::optional<unsigned> found;
    for (auto [index, group] : llvm::enumerate(plan.groups)) {
      if (!group.hasConsumer({*core})) continue;
      if (found) {
        return op.emitError() << "multicast transfer: core " << *core
                              << " is in more than one group ("
                              << plan.groups[*found].getGroupId() << " and "
                              << group.getGroupId() << ")";
      }
      found = index;
    }
    if (!found) {
      return op.emitError()
             << "multicast transfer: core " << *core << " is in no group";
    }
    plan.group_of_unit.push_back(*found);
  }
  for (auto group : plan.groups) {
    for (unsigned i = 0, e = group.getNumConsumers(); i < e; ++i) {
      llvm::ArrayRef<int64_t> point = group.getConsumerPoint(i);
      if (point.size() != 1 || !cores.contains(point.front())) {
        return group.emitOpError()
               << "consumer " << i
               << " is not a core of the program unit of its transfer";
      }
    }
  }

  // Producer: the store unit of the same core, from the device.
  auto load_kind = getUnitResourceType(units.front());
  if (!load_kind) {
    return op.emitError("multicast transfer: cannot resolve the unit type");
  }
  auto store_kinds = findPairedStoreKinds(routing_graph, *load_kind);
  if (store_kinds.size() != 1) {
    return op.emitError() << "multicast transfer: expected one store unit "
                             "paired with "
                          << *load_kind << " on the device, found "
                          << store_kinds.size();
  }
  auto store_units = components.find(store_kinds.front());
  if (store_units == components.end()) {
    return op.emitError() << "multicast transfer: no " << store_kinds.front()
                          << " units to act as group producers";
  }
  llvm::DenseSet<int64_t> store_cores;
  for (mlir::Value unit : store_units->second) {
    if (auto core = getUnitCore(unit)) store_cores.insert(*core);
  }
  for (int64_t core : cores) {
    if (!store_cores.contains(core)) {
      return op.emitError()
             << "multicast transfer: no " << store_kinds.front()
             << " unit on core " << core << " to act as group producer";
    }
  }
  plan.producer_units = &store_units->second;

  if (mlir::failed(checkSameSource(op, plan))) return mlir::failure();
  return std::optional<MulticastPlan>{std::move(plan)};
}

mlir::Value scheduler::emitMulticastInfo(mlir::OpBuilder& builder,
                                         mlir::Location loc,
                                         const MulticastPlan& plan) {
  mlir::dataflow::ProgramUnitOp program_unit = plan.program_unit;
  mlir::Value producer = createQueryMapForComponent(builder, program_unit,
                                                    *plan.producer_units, loc);

  llvm::SmallVector<mlir::Value> group_values;
  for (auto group : plan.groups) {
    auto created = mlir::dataflow::CreateMulticastGroupOp::create(
        builder, loc, builder.getIndexType(), producer,
        /*consumers=*/mlir::ValueRange{},
        builder.getI32IntegerAttr(group.getNumConsumers()),
        builder.getI32IntegerAttr(group.getGroupId()),
        /*count=*/builder.getI32IntegerAttr(0));
    group_values.push_back(created.getResult());
  }
  if (group_values.size() == 1) return group_values.front();

  llvm::SmallVector<mlir::Value> keys(program_unit.getUnits());
  llvm::SmallVector<mlir::Value> values;
  for (unsigned group : plan.group_of_unit)
    values.push_back(group_values[group]);
  auto map = mlir::uniform::DefImmutableMappingOp::create(
      builder, loc, builder.getIndexType(), keys, values);
  mlir::Value iter_arg = program_unit.getRegion().front().getArgument(0);
  return mlir::uniform::QueryMapOp::create(builder, loc, builder.getIndexType(),
                                           map.getResult(), iter_arg)
      .getResult();
}
