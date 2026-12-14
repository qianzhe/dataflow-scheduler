// RUN: dataflow-scheduler-opt -allow-unregistered-dialect %s | dataflow-scheduler-opt -allow-unregistered-dialect | FileCheck %s
// RUN: dataflow-scheduler-opt -allow-unregistered-dialect --cse %s | FileCheck %s --check-prefix=CSE

// Memory-to-core (no producer), core-to-core (single-tile producer), a legal
// 1-consumer group, and N-D points.

// CHECK-LABEL: func.func @groups()
// CHECK-NEXT:    %[[G0:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[0], [1], [2], [3]]> {group_id = 0 : i32} : !ktdf.multicast_group
// CHECK-NEXT:    %[[G1:.*]] = ktdf_lowering.construct_multicast_group<producer = [0], consumers = {{\[}}[2], [4]]> {group_id = 1 : i32} : !ktdf.multicast_group
// CHECK-NEXT:    %[[G2:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[7]]> {group_id = 2 : i32} : !ktdf.multicast_group
// CHECK-NEXT:    %[[G3:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[0, 0], [0, 1]]> {group_id = 3 : i32} : !ktdf.multicast_group
// CHECK-NEXT:    "test.use"(%[[G0]], %[[G1]], %[[G2]], %[[G3]])
func.func @groups() {
  %g0 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1], [2], [3]]> {group_id = 0 : i32} : !ktdf.multicast_group
  %g1 = ktdf_lowering.construct_multicast_group<producer = [0], consumers = [[2], [4]]> {group_id = 1 : i32} : !ktdf.multicast_group
  %g2 = ktdf_lowering.construct_multicast_group<consumers = [[7]]> {group_id = 2 : i32} : !ktdf.multicast_group
  %g3 = ktdf_lowering.construct_multicast_group<consumers = [[0, 0], [0, 1]]> {group_id = 3 : i32} : !ktdf.multicast_group
  "test.use"(%g0, %g1, %g2, %g3) : (!ktdf.multicast_group, !ktdf.multicast_group, !ktdf.multicast_group, !ktdf.multicast_group) -> ()
  return
}

// Points inside the function's (flattened) grid, including its last tile.

// CHECK-LABEL: func.func @in_grid()
// CHECK-NEXT:    ktdf_lowering.construct_multicast_group<producer = [0], consumers = {{\[}}[1], [31]]> {group_id = 0 : i32}
func.func @in_grid() attributes {grid = [32 : index]} {
  %g = ktdf_lowering.construct_multicast_group<producer = [0], consumers = [[1], [31]]> {group_id = 0 : i32} : !ktdf.multicast_group
  "test.use"(%g) : (!ktdf.multicast_group) -> ()
  return
}

// The result feeds the multicast_info of a ktdf.data_transfer.

// CHECK-LABEL: func.func @feeds_data_transfer(
// CHECK:         %[[G:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[0], [1]]> {group_id = 0 : i32}
// CHECK:         ktdf.data_transfer {{.*}} multicast_info = [%[[G]]] : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
func.func @feeds_data_transfer(%i: index) {
  %c0 = arith.constant 0 : index
  %A = memref.alloc() : memref<4x64xf16, "DDR">
  %l1 = memref.alloc() : memref<64xf16, "L1">
  %g = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
  ktdf.data_transfer from %A[%i, %c0] size [1, 64] to %l1[%c0] size [64]
    multicast_info = [%g]
    : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
  return
}

// Pure: identical groups (same attributes) CSE; a different group_id does not.

// CSE-LABEL: func.func @cse()
// CSE-NEXT:    %[[A:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[0], [1]]> {group_id = 0 : i32}
// CSE-NEXT:    %[[B:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[0], [1]]> {group_id = 1 : i32}
// CSE-NEXT:    "test.use"(%[[A]], %[[A]], %[[B]])
func.func @cse() {
  %a0 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
  %a1 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
  %b = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 1 : i32} : !ktdf.multicast_group
  "test.use"(%a0, %a1, %b) : (!ktdf.multicast_group, !ktdf.multicast_group, !ktdf.multicast_group) -> ()
  return
}
