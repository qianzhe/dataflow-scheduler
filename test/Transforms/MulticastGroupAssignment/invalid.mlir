// RUN: dataflow-scheduler-opt -multicast-group-assignment -split-input-file -verify-diagnostics %s

// The compute-tile groups must be known, to be folded into attributes. (A
// producer of several tiles is already rejected by the verifier.)

#set = affine_set<(d0) : (d0 >= 0, -d0 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @consumers_not_constructed(%ct: !ktdf.compute_tile_group, %dst: memref<64xf16, "L1">) attributes {grid = [2]} {
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %src = ktdp.construct_memory_view %c1024, sizes: [64], strides: [1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<64xf16, "DDR">
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        // expected-error@+1 {{expects its consumers to be defined by ktdf.construct_compute_tile_group}}
        %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
        ktdf.data_transfer from %src[%c0] size [64] to %dst[%c0] size [64] multicast_info = [%mc] : memref<64xf16, "DDR">, memref<64xf16, "L1">
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}

// -----

#set = affine_set<(d0) : (d0 >= 0, -d0 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @not_a_ktdf_group(%g: !ktdf.multicast_group, %dst: memref<64xf16, "L1">) attributes {grid = [4]} {
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %src = ktdp.construct_memory_view %c1024, sizes: [64], strides: [1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<64xf16, "DDR">
    %ct = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
    %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        // expected-error@+1 {{expects every multicast_info operand to be defined by ktdf.construct_multicast_group}}
        ktdf.data_transfer from %src[%c0] size [64] to %dst[%c0] size [64] multicast_info = [%mc, %g] : memref<64xf16, "DDR">, memref<64xf16, "L1">
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}

// -----

#set = affine_set<(d0) : (d0 >= 0, -d0 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @outside_stage(%dst: memref<64xf16, "L1">) attributes {grid = [4]} {
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %src = ktdp.construct_memory_view %c1024, sizes: [64], strides: [1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<64xf16, "DDR">
    %ct = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
    %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
    // expected-error@+1 {{carries multicast_info but is not inside a ktdf.stage}}
    ktdf.data_transfer from %src[%c0] size [64] to %dst[%c0] size [64] multicast_info = [%mc] : memref<64xf16, "DDR">, memref<64xf16, "L1">
    return
  }
}
