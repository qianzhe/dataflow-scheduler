// RUN: dataflow-scheduler-opt -verify-multicast-preserved -multicast-group-assignment %s | FileCheck %s --implicit-check-not=construct_multicast_group --implicit-check-not=ktdf.construct_compute_tile_group

// Each ktdf multicast group becomes operand-free ktdf_lowering groups, with
// the points of its compute-tile groups as attributes. Groups with the same
// producer and the same set of consumers share an id; ids are dense from 0, in
// program order. The hardware (re)initialises a group for the transfer that
// follows it, so every transfer gets its own copies right before it, even of a
// group defined outside the loop. A group no transfer uses is erased (and gets
// no id), and so are the compute-tile groups.

// CHECK-LABEL: func.func @placement(
// CHECK:         scf.for
// CHECK:           ktdf.pipeline
// CHECK:             ktdf.stage
// CHECK-NEXT:          %[[A:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
// CHECK-NEXT:          %[[C:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[2], [3]]> {group_id = 1 : i32} : !ktdf.multicast_group
// CHECK-NEXT:          ktdf.data_transfer {{.*}} multicast_info = [%[[A]], %[[C]]]
// CHECK-NEXT:          %[[B:.*]] = ktdf_lowering.construct_multicast_group<consumers = {{\[}}[1], [0]]> {group_id = 0 : i32} : !ktdf.multicast_group
// CHECK-NEXT:          ktdf.data_transfer {{.*}} multicast_info = [%[[B]]]
// CHECK-NEXT:          %[[D:.*]] = ktdf_lowering.construct_multicast_group<producer = [0], consumers = {{\[}}[2], [3]]> {group_id = 2 : i32} : !ktdf.multicast_group
// CHECK-NEXT:          ktdf.data_transfer {{.*}} multicast_info = [%[[D]]]
// CHECK-NEXT:        } {applicable_units = ["MNILU"]}

#set = affine_set<(d0) : (d0 >= 0, -d0 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @placement() attributes {grid = [4]} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c1024 = arith.constant 1024 : index
    %src = ktdp.construct_memory_view %c1024, sizes: [64], strides: [1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<64xf16, "DDR">

    // Hoisted out of the pipeline, as HoistInvariants does.
    %ct_a = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
    %mc_a = ktdf.construct_multicast_group<consumers = %ct_a> : !ktdf.multicast_group
    // No transfer uses this one: erased, and given no id.
    %ct_u = ktdf.construct_compute_tile_group<[[0], [3]]> : !ktdf.compute_tile_group
    %mc_u = ktdf.construct_multicast_group<consumers = %ct_u> : !ktdf.multicast_group

    scf.for %i = %c0 to %c4 step %c1 {
      ktdf.pipeline {
        %p:2 = ktdf.private -> (memref<64xf16, "L1">, !ktdf.token) {
          %alloc = memref.alloc() : memref<64xf16, "L1">
          %token = ktdf.create_token : !ktdf.token
          ktdf.private_yield %alloc, %token : memref<64xf16, "L1">, !ktdf.token
        }
        ktdf.stage depends_in(none) depends_out(%p#1) {
          // The same set as %mc_a, in another order: the same id.
          %ct_b = ktdf.construct_compute_tile_group<[[1], [0]]> : !ktdf.compute_tile_group
          %mc_b = ktdf.construct_multicast_group<consumers = %ct_b> : !ktdf.multicast_group
          %ct_c = ktdf.construct_compute_tile_group<[[2], [3]]> : !ktdf.compute_tile_group
          %mc_c = ktdf.construct_multicast_group<consumers = %ct_c> : !ktdf.multicast_group
          // A producer is carried through; the lowering to DFIR rejects it.
          %ct_p = ktdf.construct_compute_tile_group<[[0]]> : !ktdf.compute_tile_group
          %mc_d = ktdf.construct_multicast_group<producer = %ct_p, consumers = %ct_c> : !ktdf.multicast_group
          ktdf.data_transfer from %src[%c0] size [64] to %p#0[%c0] size [64] multicast_info = [%mc_a, %mc_c] : memref<64xf16, "DDR">, memref<64xf16, "L1">
          ktdf.data_transfer from %src[%c0] size [64] to %p#0[%c0] size [64] multicast_info = [%mc_b] : memref<64xf16, "DDR">, memref<64xf16, "L1">
          ktdf.data_transfer from %src[%c0] size [64] to %p#0[%c0] size [64] multicast_info = [%mc_d] : memref<64xf16, "DDR">, memref<64xf16, "L1">
        } {applicable_units = ["MNILU"]}
      }
    }
    return
  }
}
