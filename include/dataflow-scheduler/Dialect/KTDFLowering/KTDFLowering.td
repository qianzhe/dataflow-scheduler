//===-- KTDFLowering.td ------------------------------------*- tablegen -*-===//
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
// This file defines KTDFLowering operations in the MLIR operation set.
// These are intermediate operations used only during the lowering from
// KTIR into Dataflow IR.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_DIALECT_KTDFLOWERING_KTDFLOWERING_TD
#define DATAFLOW_SCHEDULER_DIALECT_KTDFLOWERING_KTDFLOWERING_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"

include "dataflow-scheduler/Dialect/KTDFLowering/KTDFLoweringDialect.td"
include "dataflow-scheduler/Dialect/KTDF/KTDFEnums.td"
include "dataflow-scheduler/Dialect/KTDF/KTDFAttributes.td"
include "dataflow-scheduler/Dialect/KTDF/KTDFTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class KTDFLowering_Op<string mnemonic, list<Trait> traits = []> :
    Op<KTDFLowering_Dialect, mnemonic, traits> {
}

def KTDFLowering_ExecuteOnOp : KTDFLowering_Op<"execute_on", [
    NoTerminator,
    SingleBlock
  ]> {
  let summary = "Represents execution on one or more hardware units with a body region";
  let description = [{
    The `ktdf_lowering.execute_on` operation represents execution on one or more
    hardware units. It wraps a body region containing operations that should be
    executed on the specified units.

    This operation takes index-typed SSA values as operands representing the units
    to execute on. These are typically results from dataflow.get_unit operations
    and uniform.query_map results in Phase 1.5.

    This is a temporary operation used during the lowering process from KTIR to
    Dataflow IR. In Phase 2, pipelines and stages are replaced with execute_on
    operations. In Phase 3, these are used to create separate program_unit
    operations for each unit type.

    Example:
    ```mlir
    // Single unit operand
    ktdf_lowering.execute_on(%sfu_unit) {
      %result = arith.addf %a, %b : f32
    }

    // Multiple unit operands
    ktdf_lowering.execute_on(%mnilu_unit, %mnisu_unit) {
      // Operations for multiple units
    }
    ```
  }];

  let arguments = (ins
    Variadic<Index>:$units
  );

  let regions = (region SizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    /// Get the block containing the body.
    Block *getBodyBlock() { return &getBody().front(); }

    /// Get the number of unit operands
    size_t getNumUnits() { return getUnits().size(); }
  }];
}

def KTDFLowering_SignalOp : KTDFLowering_Op<"signal", []> {
  let summary = "Synchronization signal between units";
  let description = [{
    The `ktdf_lowering.signal` operation represents a synchronization point
    between hardware units. It takes index-typed SSA values as operands representing
    the units that need to synchronize.

    This is a temporary operation used during the lowering process. In Phase 2,
    signals are inserted between stages based on their dependencies and scratchpad
    conflicts. In Phase 3, they are lowered to dataflow.sync_send/recv operations.

    This operation has side effects to prevent DCE (Dead Code Elimination) from
    removing it before it can be lowered to sync operations.

    Example:
    ```mlir
    // Signal between MNILU and L1LU
    ktdf_lowering.signal(%mnilu_unit, %l1lu_unit)

    // Signal between L1LU and SFU
    ktdf_lowering.signal(%l1lu_unit, %sfu_unit)
    ```
  }];

  let arguments = (ins
    Variadic<Index>:$units
  );

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    /// Get the number of unit operands
    size_t getNumUnits() { return getUnits().size(); }
  }];
}

def KTDFLowering_TilePointArrayAttr
    : TypedArrayAttrBase<DenseI64ArrayAttr, "array of compute-tile points">;

def KTDFLowering_ConstructMulticastGroupOp
    : KTDFLowering_Op<"construct_multicast_group", [Pure]> {
  let summary = "A self-contained multicast group (producer -> consumers)";
  let description = [{
    The `ktdf_lowering.construct_multicast_group` operation is the lowered form
    of `ktdf.construct_multicast_group`. The compute-tile groups are folded
    into attributes, so the op has no operands: it can be hoisted, cloned into
    every program unit, and lowered without chasing definitions.

    - `consumers`: the consumer compute tiles, one point each (flat core ids
      after grid normalization, e.g. `[[0], [1], [2]]`);
    - `producer` (optional): the single producer tile. Without it the group is
      memory-to-core, with it core-to-core;
    - `group_id`: the hardware group id, a non-negative integer. Groups with
      the same producer and consumers share an id.

    If the enclosing function has a `grid` attribute, every point must have
    the grid's rank and lie inside the grid.

    The result reuses `!ktdf.multicast_group`, so the op can feed the
    `multicast_info` operands of `ktdf.data_transfer`.

    Example:

    ```mlir
    // memory-to-core
    %g0 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1], [2], [3]]>
            {group_id = 0 : i32} : !ktdf.multicast_group
    // core-to-core
    %g1 = ktdf_lowering.construct_multicast_group<producer = [0], consumers = [[2], [4]]>
            {group_id = 1 : i32} : !ktdf.multicast_group
    ```
  }];

  let arguments = (ins
    OptionalAttr<DenseI64ArrayAttr>:$producer,
    KTDFLowering_TilePointArrayAttr:$consumers,
    ConfinedAttr<I32Attr, [IntNonNegative]>:$group_id
  );
  let results = (outs KTDF_MulticastGroupType:$result);

  let assemblyFormat = [{
    `<` custom<MulticastEndpoints>($producer, $consumers) `>`
    attr-dict `:` type($result)
  }];

  let hasVerifier = 1;

  let builders = [
    OpBuilder<(ins "ArrayRef<SmallVector<int64_t>>":$consumers,
      "int32_t":$group_id,
      CArg<"std::optional<ArrayRef<int64_t>>", "std::nullopt">:$producer)>
  ];

  let extraClassDeclaration = [{
    /// Returns true if the group has no producer: its data comes from memory.
    bool isMemoryToComputeTile() { return !getProducer(); }

    /// Returns the consumer points, in IR order.
    SmallVector<SmallVector<int64_t>> getConsumerPoints();

    /// Returns the `index`-th consumer point.
    ArrayRef<int64_t> getConsumerPoint(unsigned index) {
      return llvm::cast<DenseI64ArrayAttr>(getConsumers()[index]).asArrayRef();
    }

    /// Returns the number of consumers.
    unsigned getNumConsumers() { return getConsumers().size(); }

    /// Returns true if @p point is a consumer.
    bool hasConsumer(ArrayRef<int64_t> point);
  }];
}

#endif // DATAFLOW_SCHEDULER_DIALECT_KTDFLOWERING_KTDFLOWERING_TD
