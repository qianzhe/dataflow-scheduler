// RUN: dataflow-scheduler-opt -multicast-creation %s | FileCheck %s

// @grid_3d_batched and @grid_3d_coarse (grid [2, 4, 4]) after path expansion.
// The two adds of each kernel are chained through memory (a + b is stored to a
// per-tile TMP row and loaded back before + c), so each kernel is two
// schedules. Batched reads rows b*4 + m (P: 8 groups of 4) and b*4 + n (Q: 8
// groups of 4) in @local_schedule_0, then n (W: 4 groups of 8) in
// @local_schedule_1. Coarse reads rows b (V: 2 groups of 16) and m (K: 4 groups
// of 8) in @local_schedule_2, then n/2 (H, through divui: 2 groups of 16) in
// @local_schedule_3. The TMP loads (one row per tile) are not multicast.
// CHECK-LABEL: func.func @local_schedule_0()
// CHECK:       %[[CT1:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]]>
// CHECK-NEXT:  %[[MC2:.*]] = ktdf.construct_multicast_group<consumers = %[[CT1]]> : !ktdf.multicast_group
// CHECK:       %[[CT3:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 1, 3]]>
// CHECK-NEXT:  %[[MC4:.*]] = ktdf.construct_multicast_group<consumers = %[[CT3]]> : !ktdf.multicast_group
// CHECK:       %[[CT5:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 2, 0], [0, 2, 1], [0, 2, 2], [0, 2, 3]]>
// CHECK-NEXT:  %[[MC6:.*]] = ktdf.construct_multicast_group<consumers = %[[CT5]]> : !ktdf.multicast_group
// CHECK:       %[[CT7:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 3, 0], [0, 3, 1], [0, 3, 2], [0, 3, 3]]>
// CHECK-NEXT:  %[[MC8:.*]] = ktdf.construct_multicast_group<consumers = %[[CT7]]> : !ktdf.multicast_group
// CHECK:       %[[CT9:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 0, 3]]>
// CHECK-NEXT:  %[[MC10:.*]] = ktdf.construct_multicast_group<consumers = %[[CT9]]> : !ktdf.multicast_group
// CHECK:       %[[CT11:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 1, 0], [1, 1, 1], [1, 1, 2], [1, 1, 3]]>
// CHECK-NEXT:  %[[MC12:.*]] = ktdf.construct_multicast_group<consumers = %[[CT11]]> : !ktdf.multicast_group
// CHECK:       %[[CT13:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 2, 0], [1, 2, 1], [1, 2, 2], [1, 2, 3]]>
// CHECK-NEXT:  %[[MC14:.*]] = ktdf.construct_multicast_group<consumers = %[[CT13]]> : !ktdf.multicast_group
// CHECK:       %[[CT15:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 3, 0], [1, 3, 1], [1, 3, 2], [1, 3, 3]]>
// CHECK-NEXT:  %[[MC16:.*]] = ktdf.construct_multicast_group<consumers = %[[CT15]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC2]], %[[MC4]], %[[MC6]], %[[MC8]], %[[MC10]], %[[MC12]], %[[MC14]], %[[MC16]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       %[[CT17:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]]>
// CHECK-NEXT:  %[[MC18:.*]] = ktdf.construct_multicast_group<consumers = %[[CT17]]> : !ktdf.multicast_group
// CHECK:       %[[CT19:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 1], [0, 1, 1], [0, 2, 1], [0, 3, 1]]>
// CHECK-NEXT:  %[[MC20:.*]] = ktdf.construct_multicast_group<consumers = %[[CT19]]> : !ktdf.multicast_group
// CHECK:       %[[CT21:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 2], [0, 1, 2], [0, 2, 2], [0, 3, 2]]>
// CHECK-NEXT:  %[[MC22:.*]] = ktdf.construct_multicast_group<consumers = %[[CT21]]> : !ktdf.multicast_group
// CHECK:       %[[CT23:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 3], [0, 1, 3], [0, 2, 3], [0, 3, 3]]>
// CHECK-NEXT:  %[[MC24:.*]] = ktdf.construct_multicast_group<consumers = %[[CT23]]> : !ktdf.multicast_group
// CHECK:       %[[CT25:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 0, 0], [1, 1, 0], [1, 2, 0], [1, 3, 0]]>
// CHECK-NEXT:  %[[MC26:.*]] = ktdf.construct_multicast_group<consumers = %[[CT25]]> : !ktdf.multicast_group
// CHECK:       %[[CT27:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 0, 1], [1, 1, 1], [1, 2, 1], [1, 3, 1]]>
// CHECK-NEXT:  %[[MC28:.*]] = ktdf.construct_multicast_group<consumers = %[[CT27]]> : !ktdf.multicast_group
// CHECK:       %[[CT29:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 0, 2], [1, 1, 2], [1, 2, 2], [1, 3, 2]]>
// CHECK-NEXT:  %[[MC30:.*]] = ktdf.construct_multicast_group<consumers = %[[CT29]]> : !ktdf.multicast_group
// CHECK:       %[[CT31:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 0, 3], [1, 1, 3], [1, 2, 3], [1, 3, 3]]>
// CHECK-NEXT:  %[[MC32:.*]] = ktdf.construct_multicast_group<consumers = %[[CT31]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC18]], %[[MC20]], %[[MC22]], %[[MC24]], %[[MC26]], %[[MC28]], %[[MC30]], %[[MC32]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}} size {{\[}}64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
// CHECK-LABEL: func.func @local_schedule_1()
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       %[[CT33:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0], [1, 3, 0]]>
// CHECK-NEXT:  %[[MC34:.*]] = ktdf.construct_multicast_group<consumers = %[[CT33]]> : !ktdf.multicast_group
// CHECK:       %[[CT35:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 1], [0, 1, 1], [0, 2, 1], [0, 3, 1], [1, 0, 1], [1, 1, 1], [1, 2, 1], [1, 3, 1]]>
// CHECK-NEXT:  %[[MC36:.*]] = ktdf.construct_multicast_group<consumers = %[[CT35]]> : !ktdf.multicast_group
// CHECK:       %[[CT37:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 2], [0, 1, 2], [0, 2, 2], [0, 3, 2], [1, 0, 2], [1, 1, 2], [1, 2, 2], [1, 3, 2]]>
// CHECK-NEXT:  %[[MC38:.*]] = ktdf.construct_multicast_group<consumers = %[[CT37]]> : !ktdf.multicast_group
// CHECK:       %[[CT39:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 3], [0, 1, 3], [0, 2, 3], [0, 3, 3], [1, 0, 3], [1, 1, 3], [1, 2, 3], [1, 3, 3]]>
// CHECK-NEXT:  %[[MC40:.*]] = ktdf.construct_multicast_group<consumers = %[[CT39]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC34]], %[[MC36]], %[[MC38]], %[[MC40]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}} size {{\[}}64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
// CHECK-LABEL: func.func @local_schedule_2()
// CHECK:       %[[CT41:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 1, 3], [0, 2, 0], [0, 2, 1], [0, 2, 2], [0, 2, 3], [0, 3, 0], [0, 3, 1], [0, 3, 2], [0, 3, 3]]>
// CHECK-NEXT:  %[[MC42:.*]] = ktdf.construct_multicast_group<consumers = %[[CT41]]> : !ktdf.multicast_group
// CHECK:       %[[CT43:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 0, 3], [1, 1, 0], [1, 1, 1], [1, 1, 2], [1, 1, 3], [1, 2, 0], [1, 2, 1], [1, 2, 2], [1, 2, 3], [1, 3, 0], [1, 3, 1], [1, 3, 2], [1, 3, 3]]>
// CHECK-NEXT:  %[[MC44:.*]] = ktdf.construct_multicast_group<consumers = %[[CT43]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC42]], %[[MC44]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       %[[CT45:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3], [1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 0, 3]]>
// CHECK-NEXT:  %[[MC46:.*]] = ktdf.construct_multicast_group<consumers = %[[CT45]]> : !ktdf.multicast_group
// CHECK:       %[[CT47:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 1, 3], [1, 1, 0], [1, 1, 1], [1, 1, 2], [1, 1, 3]]>
// CHECK-NEXT:  %[[MC48:.*]] = ktdf.construct_multicast_group<consumers = %[[CT47]]> : !ktdf.multicast_group
// CHECK:       %[[CT49:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 2, 0], [0, 2, 1], [0, 2, 2], [0, 2, 3], [1, 2, 0], [1, 2, 1], [1, 2, 2], [1, 2, 3]]>
// CHECK-NEXT:  %[[MC50:.*]] = ktdf.construct_multicast_group<consumers = %[[CT49]]> : !ktdf.multicast_group
// CHECK:       %[[CT51:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 3, 0], [0, 3, 1], [0, 3, 2], [0, 3, 3], [1, 3, 0], [1, 3, 1], [1, 3, 2], [1, 3, 3]]>
// CHECK-NEXT:  %[[MC52:.*]] = ktdf.construct_multicast_group<consumers = %[[CT51]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC46]], %[[MC48]], %[[MC50]], %[[MC52]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}} size {{\[}}64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
// CHECK-LABEL: func.func @local_schedule_3()
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       %[[CT53:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 2, 0], [0, 2, 1], [0, 3, 0], [0, 3, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1], [1, 2, 0], [1, 2, 1], [1, 3, 0], [1, 3, 1]]>
// CHECK-NEXT:  %[[MC54:.*]] = ktdf.construct_multicast_group<consumers = %[[CT53]]> : !ktdf.multicast_group
// CHECK:       %[[CT55:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0, 2], [0, 0, 3], [0, 1, 2], [0, 1, 3], [0, 2, 2], [0, 2, 3], [0, 3, 2], [0, 3, 3], [1, 0, 2], [1, 0, 3], [1, 1, 2], [1, 1, 3], [1, 2, 2], [1, 2, 3], [1, 3, 2], [1, 3, 3]]>
// CHECK-NEXT:  %[[MC56:.*]] = ktdf.construct_multicast_group<consumers = %[[CT55]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC54]], %[[MC56]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}} size {{\[}}64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">

#map = affine_map<(d0) -> (d0)>
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 7 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set3 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  module {
    func.func @grid_3d_batched() attributes {grid = [2, 4, 4]} {
      call @local_schedule_0() : () -> ()
      call @local_schedule_1() : () -> ()
      return
    }
    func.func @grid_3d_coarse() attributes {grid = [2, 4, 4]} {
      call @local_schedule_2() : () -> ()
      call @local_schedule_3() : () -> ()
      return
    }
    func.func private @local_schedule_0()
    func.func private @local_schedule_1()
    func.func private @local_schedule_2()
    func.func private @local_schedule_3()
  }
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func @local_schedule_0() attributes {grid = [2, 4, 4]} {
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %c0_1 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c16 = arith.constant 16 : index
      %c6656 = arith.constant 6656 : index
      %c1024 = arith.constant 1024 : index
      %c4 = arith.constant 4 : index
      %c0_2 = arith.constant 0 : index
      %0 = ktdp.construct_memory_view %c0_2, sizes: [8, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<8x64xf16>
      %1:3 = ktdp.get_compute_tile_id : index, index, index
      %2 = arith.muli %1#0, %c4 : index
      %3 = arith.addi %2, %1#1 : index
      %4 = ktdp.construct_memory_view %c1024, sizes: [8, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<8x64xf16>
      %5 = arith.addi %2, %1#2 : index
      %6 = ktdp.construct_memory_view %c6656, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %7 = arith.muli %1#0, %c16 : index
      %8 = arith.muli %1#1, %c4 : index
      %9 = arith.addi %7, %8 : index
      %10 = arith.addi %9, %1#2 : index
      %11 = arith.muli %3, %c64 : index
      %memspacecast = memref.memory_space_cast %0 : memref<8x64xf16> to memref<8x64xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%11], sizes: [1, 64], strides: [64, 1] : memref<8x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %12 = arith.muli %5, %c64 : index
      %memspacecast_3 = memref.memory_space_cast %4 : memref<8x64xf16> to memref<8x64xf16, "DDR">
      %reinterpret_cast_4 = memref.reinterpret_cast %memspacecast_3 to offset: [%12], sizes: [1, 64], strides: [64, 1] : memref<8x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %13 = tensor.empty() : tensor<64xf16>
      %14 = arith.muli %10, %c64 : index
      %memspacecast_5 = memref.memory_space_cast %6 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast_6 = memref.reinterpret_cast %memspacecast_5 to offset: [%14], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      scf.for %arg0 = %c0_2 to %c64 step %c64 {
        ktdf.pipeline {
          %15:10 = ktdf.private -> (memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token) {
            %alloc = memref.alloc() : memref<1x64xf16, "L1">
            %alloc_7 = memref.alloc() : memref<1x64xf16, "L1">
            %16:2 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            %17 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
            %alloc_8 = memref.alloc() : memref<1x64xf16, "L1">
            %18 = ktdf.create_token : !ktdf.token
            %19 = ktdf.create_token : !ktdf.token
            %20 = ktdf.create_token : !ktdf.token
            %21 = ktdf.create_token : !ktdf.token
            ktdf.private_yield %alloc, %alloc_7, %16#0, %16#1, %17, %alloc_8, %18, %19, %20, %21 : memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%15#6) {
            ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %15#0[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %15#1[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
          } {applicable_units = ["MNILU"]}
          ktdf.stage depends_in(%15#6) depends_out(%15#7) {
            ktdf.data_transfer from %15#0[0, 0] size [1, 64] to %15#2 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            ktdf.data_transfer from %15#1[0, 0] size [1, 64] to %15#3 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          } {applicable_units = ["L1LU"]}
          ktdf.stage depends_in(%15#7) depends_out(%15#8) {
            %16 = ktdf.read_from_fifo %15#2 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %17 = ktdf.read_from_fifo %15#3 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%16, %17 : tensor<64xf16>, tensor<64xf16>) outs(%13 : tensor<64xf16>) attrs =  {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
            ^bb0(%in: f16, %in_7: f16, %out: f16):
              %19 = arith.addf %in, %in_7 : f16
              linalg.yield %19 : f16
            } -> tensor<64xf16>
            ktdf.write_to_fifo %18, %15#4 : tensor<64xf16>, <"SFU" -> "L1SU", 64xf16>
          } {applicable_units = ["SFU"]}
          ktdf.stage depends_in(%15#8) depends_out(%15#9) {
            ktdf.data_transfer from %15#4 size [64] to %15#5[0, 0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
          } {applicable_units = ["L1SU"]}
          ktdf.stage depends_in(%15#9) depends_out(none) {
            ktdf.data_transfer from %15#5[0, 0] size [1, 64] to %reinterpret_cast_6[0, %arg0] size [1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
          } {applicable_units = ["MNISU"]}
        }
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      return
    }
  }
  module @local_schedule_1 {
    func.func @local_schedule_1() attributes {grid = [2, 4, 4]} {
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %c0_1 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c2560 = arith.constant 2560 : index
      %c2048 = arith.constant 2048 : index
      %c0_2 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %c6656 = arith.constant 6656 : index
      %0 = ktdp.construct_memory_view %c6656, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %1:3 = ktdp.get_compute_tile_id : index, index, index
      %2 = arith.muli %1#0, %c16 : index
      %3 = arith.muli %1#1, %c4 : index
      %4 = arith.addi %2, %3 : index
      %5 = arith.addi %4, %1#2 : index
      %6 = ktdp.construct_memory_view %c2048, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
      %7 = ktdp.construct_memory_view %c2560, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %8 = arith.muli %5, %c64 : index
      %memspacecast = memref.memory_space_cast %0 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%8], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %9 = arith.muli %1#2, %c64 : index
      %memspacecast_3 = memref.memory_space_cast %6 : memref<4x64xf16> to memref<4x64xf16, "DDR">
      %reinterpret_cast_4 = memref.reinterpret_cast %memspacecast_3 to offset: [%9], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %10 = tensor.empty() : tensor<64xf16>
      %11 = arith.muli %5, %c64 : index
      %memspacecast_5 = memref.memory_space_cast %7 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast_6 = memref.reinterpret_cast %memspacecast_5 to offset: [%11], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      scf.for %arg0 = %c0_2 to %c64 step %c64 {
        ktdf.pipeline {
          %12:10 = ktdf.private -> (memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token) {
            %alloc = memref.alloc() : memref<1x64xf16, "L1">
            %alloc_7 = memref.alloc() : memref<1x64xf16, "L1">
            %13:2 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            %14 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
            %alloc_8 = memref.alloc() : memref<1x64xf16, "L1">
            %15 = ktdf.create_token : !ktdf.token
            %16 = ktdf.create_token : !ktdf.token
            %17 = ktdf.create_token : !ktdf.token
            %18 = ktdf.create_token : !ktdf.token
            ktdf.private_yield %alloc, %alloc_7, %13#0, %13#1, %14, %alloc_8, %15, %16, %17, %18 : memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%12#6) {
            ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %12#0[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %12#1[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
          } {applicable_units = ["MNILU"]}
          ktdf.stage depends_in(%12#6) depends_out(%12#7) {
            ktdf.data_transfer from %12#0[0, 0] size [1, 64] to %12#2 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            ktdf.data_transfer from %12#1[0, 0] size [1, 64] to %12#3 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          } {applicable_units = ["L1LU"]}
          ktdf.stage depends_in(%12#7) depends_out(%12#8) {
            %13 = ktdf.read_from_fifo %12#2 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %14 = ktdf.read_from_fifo %12#3 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%13, %14 : tensor<64xf16>, tensor<64xf16>) outs(%10 : tensor<64xf16>) attrs =  {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
            ^bb0(%in: f16, %in_7: f16, %out: f16):
              %16 = arith.addf %in, %in_7 : f16
              linalg.yield %16 : f16
            } -> tensor<64xf16>
            ktdf.write_to_fifo %15, %12#4 : tensor<64xf16>, <"SFU" -> "L1SU", 64xf16>
          } {applicable_units = ["SFU"]}
          ktdf.stage depends_in(%12#8) depends_out(%12#9) {
            ktdf.data_transfer from %12#4 size [64] to %12#5[0, 0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
          } {applicable_units = ["L1SU"]}
          ktdf.stage depends_in(%12#9) depends_out(none) {
            ktdf.data_transfer from %12#5[0, 0] size [1, 64] to %reinterpret_cast_6[0, %arg0] size [1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
          } {applicable_units = ["MNISU"]}
        }
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      return
    }
  }
  module @local_schedule_2 {
    func.func @local_schedule_2() attributes {grid = [2, 4, 4]} {
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %c0_1 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %c5120 = arith.constant 5120 : index
      %c256 = arith.constant 256 : index
      %c0_2 = arith.constant 0 : index
      %0 = ktdp.construct_memory_view %c0_2, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set3, memory_space = #ktdp.memory_space<global>} : memref<2x64xf16>
      %1:3 = ktdp.get_compute_tile_id : index, index, index
      %2 = ktdp.construct_memory_view %c256, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
      %3 = ktdp.construct_memory_view %c5120, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %4 = arith.muli %1#0, %c16 : index
      %5 = arith.muli %1#1, %c4 : index
      %6 = arith.addi %4, %5 : index
      %7 = arith.addi %6, %1#2 : index
      %8 = arith.muli %1#0, %c64 : index
      %memspacecast = memref.memory_space_cast %0 : memref<2x64xf16> to memref<2x64xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%8], sizes: [1, 64], strides: [64, 1] : memref<2x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %9 = arith.muli %1#1, %c64 : index
      %memspacecast_3 = memref.memory_space_cast %2 : memref<4x64xf16> to memref<4x64xf16, "DDR">
      %reinterpret_cast_4 = memref.reinterpret_cast %memspacecast_3 to offset: [%9], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %10 = tensor.empty() : tensor<64xf16>
      %11 = arith.muli %7, %c64 : index
      %memspacecast_5 = memref.memory_space_cast %3 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast_6 = memref.reinterpret_cast %memspacecast_5 to offset: [%11], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      scf.for %arg0 = %c0_2 to %c64 step %c64 {
        ktdf.pipeline {
          %12:10 = ktdf.private -> (memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token) {
            %alloc = memref.alloc() : memref<1x64xf16, "L1">
            %alloc_7 = memref.alloc() : memref<1x64xf16, "L1">
            %13:2 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            %14 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
            %alloc_8 = memref.alloc() : memref<1x64xf16, "L1">
            %15 = ktdf.create_token : !ktdf.token
            %16 = ktdf.create_token : !ktdf.token
            %17 = ktdf.create_token : !ktdf.token
            %18 = ktdf.create_token : !ktdf.token
            ktdf.private_yield %alloc, %alloc_7, %13#0, %13#1, %14, %alloc_8, %15, %16, %17, %18 : memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%12#6) {
            ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %12#0[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %12#1[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
          } {applicable_units = ["MNILU"]}
          ktdf.stage depends_in(%12#6) depends_out(%12#7) {
            ktdf.data_transfer from %12#0[0, 0] size [1, 64] to %12#2 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            ktdf.data_transfer from %12#1[0, 0] size [1, 64] to %12#3 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          } {applicable_units = ["L1LU"]}
          ktdf.stage depends_in(%12#7) depends_out(%12#8) {
            %13 = ktdf.read_from_fifo %12#2 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %14 = ktdf.read_from_fifo %12#3 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%13, %14 : tensor<64xf16>, tensor<64xf16>) outs(%10 : tensor<64xf16>) attrs =  {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
            ^bb0(%in: f16, %in_7: f16, %out: f16):
              %16 = arith.addf %in, %in_7 : f16
              linalg.yield %16 : f16
            } -> tensor<64xf16>
            ktdf.write_to_fifo %15, %12#4 : tensor<64xf16>, <"SFU" -> "L1SU", 64xf16>
          } {applicable_units = ["SFU"]}
          ktdf.stage depends_in(%12#8) depends_out(%12#9) {
            ktdf.data_transfer from %12#4 size [64] to %12#5[0, 0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
          } {applicable_units = ["L1SU"]}
          ktdf.stage depends_in(%12#9) depends_out(none) {
            ktdf.data_transfer from %12#5[0, 0] size [1, 64] to %reinterpret_cast_6[0, %arg0] size [1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
          } {applicable_units = ["MNISU"]}
        }
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      return
    }
  }
  module @local_schedule_3 {
    func.func @local_schedule_3() attributes {grid = [2, 4, 4]} {
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %c0_1 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c1024 = arith.constant 1024 : index
      %c2 = arith.constant 2 : index
      %c768 = arith.constant 768 : index
      %c0_2 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %c5120 = arith.constant 5120 : index
      %0 = ktdp.construct_memory_view %c5120, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %1:3 = ktdp.get_compute_tile_id : index, index, index
      %2 = arith.muli %1#0, %c16 : index
      %3 = arith.muli %1#1, %c4 : index
      %4 = arith.addi %2, %3 : index
      %5 = arith.addi %4, %1#2 : index
      %6 = ktdp.construct_memory_view %c768, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set3, memory_space = #ktdp.memory_space<global>} : memref<2x64xf16>
      %7 = arith.divui %1#2, %c2 : index
      %8 = ktdp.construct_memory_view %c1024, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %9 = arith.muli %5, %c64 : index
      %memspacecast = memref.memory_space_cast %0 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%9], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %10 = arith.muli %7, %c64 : index
      %memspacecast_3 = memref.memory_space_cast %6 : memref<2x64xf16> to memref<2x64xf16, "DDR">
      %reinterpret_cast_4 = memref.reinterpret_cast %memspacecast_3 to offset: [%10], sizes: [1, 64], strides: [64, 1] : memref<2x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %11 = tensor.empty() : tensor<64xf16>
      %12 = arith.muli %5, %c64 : index
      %memspacecast_5 = memref.memory_space_cast %8 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast_6 = memref.reinterpret_cast %memspacecast_5 to offset: [%12], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      scf.for %arg0 = %c0_2 to %c64 step %c64 {
        ktdf.pipeline {
          %13:10 = ktdf.private -> (memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token) {
            %alloc = memref.alloc() : memref<1x64xf16, "L1">
            %alloc_7 = memref.alloc() : memref<1x64xf16, "L1">
            %14:2 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            %15 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
            %alloc_8 = memref.alloc() : memref<1x64xf16, "L1">
            %16 = ktdf.create_token : !ktdf.token
            %17 = ktdf.create_token : !ktdf.token
            %18 = ktdf.create_token : !ktdf.token
            %19 = ktdf.create_token : !ktdf.token
            ktdf.private_yield %alloc, %alloc_7, %14#0, %14#1, %15, %alloc_8, %16, %17, %18, %19 : memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%13#6) {
            ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %13#0[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %13#1[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
          } {applicable_units = ["MNILU"]}
          ktdf.stage depends_in(%13#6) depends_out(%13#7) {
            ktdf.data_transfer from %13#0[0, 0] size [1, 64] to %13#2 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            ktdf.data_transfer from %13#1[0, 0] size [1, 64] to %13#3 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          } {applicable_units = ["L1LU"]}
          ktdf.stage depends_in(%13#7) depends_out(%13#8) {
            %14 = ktdf.read_from_fifo %13#2 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %15 = ktdf.read_from_fifo %13#3 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %16 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%14, %15 : tensor<64xf16>, tensor<64xf16>) outs(%11 : tensor<64xf16>) attrs =  {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
            ^bb0(%in: f16, %in_7: f16, %out: f16):
              %17 = arith.addf %in, %in_7 : f16
              linalg.yield %17 : f16
            } -> tensor<64xf16>
            ktdf.write_to_fifo %16, %13#4 : tensor<64xf16>, <"SFU" -> "L1SU", 64xf16>
          } {applicable_units = ["SFU"]}
          ktdf.stage depends_in(%13#8) depends_out(%13#9) {
            ktdf.data_transfer from %13#4 size [64] to %13#5[0, 0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
          } {applicable_units = ["L1SU"]}
          ktdf.stage depends_in(%13#9) depends_out(none) {
            ktdf.data_transfer from %13#5[0, 0] size [1, 64] to %reinterpret_cast_6[0, %arg0] size [1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
          } {applicable_units = ["MNISU"]}
        }
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      return
    }
  }
}



