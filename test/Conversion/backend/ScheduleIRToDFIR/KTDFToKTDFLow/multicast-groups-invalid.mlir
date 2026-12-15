// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdf-to-ktdflowering)" -verify-diagnostics %s

// multicast-group-assignment must run first: a ktdf multicast group has no
// hardware id yet.

#set = affine_set<(d0) : (d0 >= 0, -d0 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @unassigned(%dst: memref<64xf16, "L1">) attributes {grid = [2]} {
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %src = ktdp.construct_memory_view %c1024, sizes: [64], strides: [1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<64xf16, "DDR">
    %ct = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
    // expected-error@+1 {{has no group id: run multicast-group-assignment before ktdf-to-ktdflowering}}
    %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        ktdf.data_transfer from %src[%c0] size [64] to %dst[%c0] size [64] multicast_info = [%mc] : memref<64xf16, "DDR">, memref<64xf16, "L1">
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}
