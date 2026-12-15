// RUN: dataflow-scheduler-opt -verify-multicast-preserved -pass-pipeline="builtin.module(multicast-group-assignment,ktdf-to-ktdflowering)" %s | FileCheck %s --implicit-check-not=construct_multicast_group --implicit-check-not=ktdf.construct_compute_tile_group

// The lowering carries the groups multicast-group-assignment gives their ids
// through untouched: they move with the stage body into the execute_on, right
// before their transfers, and the transfers keep their multicast_info.
// (Input: single-stage.mlir on a grid of four tiles, with multicast loads.)

// CHECK-LABEL: func.func @single_stage_pipeline(
// CHECK:         scf.for
// CHECK:           scf.for
// CHECK:             ktdf_lowering.execute_on
// CHECK:               ktdf_lowering.execute_on
// CHECK-NEXT:            %[[A:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
// CHECK-NEXT:            %[[C:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[2], [3]]> {group_id = 1 : i32} : !ktdf.multicast_group
// CHECK-NEXT:            ktdf.data_transfer {{.*}} multicast_info = [%[[A]], %[[C]]]
// CHECK-NEXT:            %[[B:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[1], [0]]> {group_id = 0 : i32} : !ktdf.multicast_group
// CHECK-NEXT:            ktdf.data_transfer {{.*}} multicast_info = [%[[B]]]
// CHECK-NEXT:            %[[D:.*]] = ktdf_lowering.construct_multicast_group<producer = [0], consumers = {{\[}}[2], [3]]> {group_id = 2 : i32} : !ktdf.multicast_group
// CHECK-NEXT:            ktdf.data_transfer {{.*}} multicast_info = [%[[D]]]

#map = affine_map<(d0) -> (d0)>
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 95 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @single_stage_pipeline(%arg0: index) attributes {grid = [4]} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c3 = arith.constant 3 : index
    %c1024 = arith.constant 1024 : index

    %0 = ktdp.get_compute_tile_id : index
    %1 = arith.muli %0, %c3 : index
    %2 = arith.addi %1, %arg0 : index
    %c0_1 = arith.constant 0 : index
    %c1_2 = arith.constant 1 : index
    %c0_2 = arith.constant 0 : index
    %c64_3 = arith.constant 64 : index

    %3 = ktdp.construct_memory_view %c1024, sizes: [96, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<96x64xf16, "DDR">
    %c64_4 = arith.constant 64 : index
    %4 = arith.muli %2, %c64_4 : index
    %reinterpret_cast = memref.reinterpret_cast %3 to offset: [%4], sizes: [1, 64], strides: [64, 1] : memref<96x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">

    // Hoisted out of the pipeline, as HoistInvariants does.
    %ct_a = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
    %mc_a = ktdf.construct_multicast_group<consumers = %ct_a> : !ktdf.multicast_group

    scf.for %arg1 = %c0_1 to %c1_2 step %c1 {
      scf.for %arg2 = %c0_2 to %c64_3 step %c64 {
        ktdf.pipeline {
          %5:2 = ktdf.private -> (memref<1x64xf16, "L1">, !ktdf.token) {
            %alloc = memref.alloc() : memref<1x64xf16, "L1">
            %token = ktdf.create_token : !ktdf.token
            ktdf.private_yield %alloc, %token : memref<1x64xf16, "L1">, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%5#1) {
            // The same set as %mc_a, in another order: the same id.
            %ct_b = ktdf.construct_compute_tile_group<[[1], [0]]> : !ktdf.compute_tile_group
            %mc_b = ktdf.construct_multicast_group<consumers = %ct_b> : !ktdf.multicast_group
            %ct_c = ktdf.construct_compute_tile_group<[[2], [3]]> : !ktdf.compute_tile_group
            %mc_c = ktdf.construct_multicast_group<consumers = %ct_c> : !ktdf.multicast_group
            // A producer is carried through; the lowering to DFIR rejects it.
            %p = ktdf.construct_compute_tile_group<[[0]]> : !ktdf.compute_tile_group
            %mc_d = ktdf.construct_multicast_group<producer = %p, consumers = %ct_c> : !ktdf.multicast_group
            ktdf.data_transfer from %reinterpret_cast[%arg1, %arg2] size [1, 64] to %5#0[%c0, %c0] size [1, 64] multicast_info = [%mc_a, %mc_c] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast[%arg1, %arg2] size [1, 64] to %5#0[%c0, %c0] size [1, 64] multicast_info = [%mc_b] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast[%arg1, %arg2] size [1, 64] to %5#0[%c0, %c0] size [1, 64] multicast_info = [%mc_d] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
          } {applicable_units = ["MNILU"]}
        }
      } {loop_type = #ktdf.loop_type<parallel_loop>}
    } {loop_type = #ktdf.loop_type<parallel_loop>}
    return
  }
}

