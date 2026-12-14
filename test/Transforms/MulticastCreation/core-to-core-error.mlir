// RUN: dataflow-scheduler-opt -multicast-creation --split-input-file --verify-diagnostics %s

// Every tile reads the same row of a distributed view over two cores' L1: that
// is core-to-core multicast, which is not supported yet. The pass must fail
// rather than leave or drop it silently.

#set0 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 - 2 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

func.func @remote_l1_shared() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %v0 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set0, memory_space = #ktdp.memory_space<ct_local>} : memref<2x64xf16>
  %v1 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<ct_local>} : memref<2x64xf16>
  %dview = ktdp.construct_distributed_memory_view(%v0, %v1 : memref<2x64xf16>, memref<2x64xf16>) : memref<4x64xf16>
  %B = memref.memory_space_cast %dview : memref<4x64xf16> to memref<4x64xf16, "L1">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  // expected-error@+1 {{core-to-core multicast is not supported yet}}
  ktdf.data_transfer from %B[3, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "L1">, memref<1x64xf16, "L1">
  return
}

// -----

#set0 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 - 2 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// A distributed per-core source that no two tiles share forms no group, so it
// is not an error: it is left alone.

func.func @remote_l1_unique() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %tid = ktdp.get_compute_tile_id : index
  %v0 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set0, memory_space = #ktdp.memory_space<ct_local>} : memref<2x64xf16>
  %v1 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<ct_local>} : memref<2x64xf16>
  %dview = ktdp.construct_distributed_memory_view(%v0, %v1 : memref<2x64xf16>, memref<2x64xf16>) : memref<4x64xf16>
  %B = memref.memory_space_cast %dview : memref<4x64xf16> to memref<4x64xf16, "L1">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %B[%tid, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "L1">, memref<1x64xf16, "L1">
  return
}
