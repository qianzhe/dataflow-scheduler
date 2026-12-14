// RUN: dataflow-scheduler-opt -multicast-creation %s | FileCheck %s

// @grid_2d_groups (grid [4, 8]) after path expansion. The two adds are chained
// through memory (s0 = X + Y is stored to a per-tile TMP row and loaded back
// before + T), so the kernel is two schedules. @local_schedule_0 reads rows m
// (X) and n (Y), @local_schedule_1 reads TMP (row = flat tile id) and
// (m/2)*2 + n/4 (T, through divui), each with one DDR -> L1 transfer. Each
// shared-row transfer gets one memory-to-core group per set of tiles that read
// the same row: X 4 groups of 8 tiles, Y 8 groups of 4, T 4 blocks of 2x4. The
// TMP load (one row per tile), the L1 -> FIFO, FIFO -> L1 and L1 -> DDR
// transfers are not multicast.
// CHECK-LABEL: func.func @local_schedule_0()
// CHECK:       %[[CT1:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7]]>
// CHECK-NEXT:  %[[MC2:.*]] = ktdf.construct_multicast_group<consumers = %[[CT1]]> : !ktdf.multicast_group
// CHECK:       %[[CT3:.*]] = ktdf.construct_compute_tile_group<{{\[}}[1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6], [1, 7]]>
// CHECK-NEXT:  %[[MC4:.*]] = ktdf.construct_multicast_group<consumers = %[[CT3]]> : !ktdf.multicast_group
// CHECK:       %[[CT5:.*]] = ktdf.construct_compute_tile_group<{{\[}}[2, 0], [2, 1], [2, 2], [2, 3], [2, 4], [2, 5], [2, 6], [2, 7]]>
// CHECK-NEXT:  %[[MC6:.*]] = ktdf.construct_multicast_group<consumers = %[[CT5]]> : !ktdf.multicast_group
// CHECK:       %[[CT7:.*]] = ktdf.construct_compute_tile_group<{{\[}}[3, 0], [3, 1], [3, 2], [3, 3], [3, 4], [3, 5], [3, 6], [3, 7]]>
// CHECK-NEXT:  %[[MC8:.*]] = ktdf.construct_multicast_group<consumers = %[[CT7]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC2]], %[[MC4]], %[[MC6]], %[[MC8]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       %[[CT9:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0], [1, 0], [2, 0], [3, 0]]>
// CHECK-NEXT:  %[[MC10:.*]] = ktdf.construct_multicast_group<consumers = %[[CT9]]> : !ktdf.multicast_group
// CHECK:       %[[CT11:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 1], [1, 1], [2, 1], [3, 1]]>
// CHECK-NEXT:  %[[MC12:.*]] = ktdf.construct_multicast_group<consumers = %[[CT11]]> : !ktdf.multicast_group
// CHECK:       %[[CT13:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 2], [1, 2], [2, 2], [3, 2]]>
// CHECK-NEXT:  %[[MC14:.*]] = ktdf.construct_multicast_group<consumers = %[[CT13]]> : !ktdf.multicast_group
// CHECK:       %[[CT15:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 3], [1, 3], [2, 3], [3, 3]]>
// CHECK-NEXT:  %[[MC16:.*]] = ktdf.construct_multicast_group<consumers = %[[CT15]]> : !ktdf.multicast_group
// CHECK:       %[[CT17:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 4], [1, 4], [2, 4], [3, 4]]>
// CHECK-NEXT:  %[[MC18:.*]] = ktdf.construct_multicast_group<consumers = %[[CT17]]> : !ktdf.multicast_group
// CHECK:       %[[CT19:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 5], [1, 5], [2, 5], [3, 5]]>
// CHECK-NEXT:  %[[MC20:.*]] = ktdf.construct_multicast_group<consumers = %[[CT19]]> : !ktdf.multicast_group
// CHECK:       %[[CT21:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 6], [1, 6], [2, 6], [3, 6]]>
// CHECK-NEXT:  %[[MC22:.*]] = ktdf.construct_multicast_group<consumers = %[[CT21]]> : !ktdf.multicast_group
// CHECK:       %[[CT23:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 7], [1, 7], [2, 7], [3, 7]]>
// CHECK-NEXT:  %[[MC24:.*]] = ktdf.construct_multicast_group<consumers = %[[CT23]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC10]], %[[MC12]], %[[MC14]], %[[MC16]], %[[MC18]], %[[MC20]], %[[MC22]], %[[MC24]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}} size {{\[}}64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
// CHECK-LABEL: func.func @local_schedule_1()
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       %[[CT25:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]]>
// CHECK-NEXT:  %[[MC26:.*]] = ktdf.construct_multicast_group<consumers = %[[CT25]]> : !ktdf.multicast_group
// CHECK:       %[[CT27:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 4], [0, 5], [0, 6], [0, 7], [1, 4], [1, 5], [1, 6], [1, 7]]>
// CHECK-NEXT:  %[[MC28:.*]] = ktdf.construct_multicast_group<consumers = %[[CT27]]> : !ktdf.multicast_group
// CHECK:       %[[CT29:.*]] = ktdf.construct_compute_tile_group<{{\[}}[2, 0], [2, 1], [2, 2], [2, 3], [3, 0], [3, 1], [3, 2], [3, 3]]>
// CHECK-NEXT:  %[[MC30:.*]] = ktdf.construct_multicast_group<consumers = %[[CT29]]> : !ktdf.multicast_group
// CHECK:       %[[CT31:.*]] = ktdf.construct_compute_tile_group<{{\[}}[2, 4], [2, 5], [2, 6], [2, 7], [3, 4], [3, 5], [3, 6], [3, 7]]>
// CHECK-NEXT:  %[[MC32:.*]] = ktdf.construct_multicast_group<consumers = %[[CT31]]> : !ktdf.multicast_group
// CHECK-NEXT:  ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %{{.*}} size [1, 64] multicast_info = [%[[MC26]], %[[MC28]], %[[MC30]], %[[MC32]]] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}} size {{\[}}64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
// CHECK:       ktdf.data_transfer from %{{.*}} size {{\[}}64] to %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
// CHECK:       ktdf.data_transfer from %{{.*}}{{\[}}0, 0] size {{\[}}1, 64] to %{{.*}}{{\[}}0, %{{.*}}] size {{\[}}1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">

#map = affine_map<(d0) -> (d0)>
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 7 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  module {
    func.func @grid_2d_groups() attributes {grid = [4, 8]} {
      call @local_schedule_0() : () -> ()
      call @local_schedule_1() : () -> ()
      return
    }
    func.func private @local_schedule_0()
    func.func private @local_schedule_1()
  }
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func @local_schedule_0() attributes {grid = [4, 8]} {
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %c0_1 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c8 = arith.constant 8 : index
      %c6144 = arith.constant 6144 : index
      %c512 = arith.constant 512 : index
      %c0_2 = arith.constant 0 : index
      %0 = ktdp.construct_memory_view %c0_2, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
      %1:2 = ktdp.get_compute_tile_id : index, index
      %2 = ktdp.construct_memory_view %c512, sizes: [8, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<8x64xf16>
      %3 = ktdp.construct_memory_view %c6144, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %4 = arith.muli %1#0, %c8 : index
      %5 = arith.addi %4, %1#1 : index
      %6 = arith.muli %1#0, %c64 : index
      %memspacecast = memref.memory_space_cast %0 : memref<4x64xf16> to memref<4x64xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%6], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %7 = arith.muli %1#1, %c64 : index
      %memspacecast_3 = memref.memory_space_cast %2 : memref<8x64xf16> to memref<8x64xf16, "DDR">
      %reinterpret_cast_4 = memref.reinterpret_cast %memspacecast_3 to offset: [%7], sizes: [1, 64], strides: [64, 1] : memref<8x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %8 = tensor.empty() : tensor<64xf16>
      %9 = arith.muli %5, %c64 : index
      %memspacecast_5 = memref.memory_space_cast %3 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast_6 = memref.reinterpret_cast %memspacecast_5 to offset: [%9], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      scf.for %arg0 = %c0_2 to %c64 step %c64 {
        ktdf.pipeline {
          %10:10 = ktdf.private -> (memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token) {
            %alloc = memref.alloc() : memref<1x64xf16, "L1">
            %alloc_7 = memref.alloc() : memref<1x64xf16, "L1">
            %11:2 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            %12 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
            %alloc_8 = memref.alloc() : memref<1x64xf16, "L1">
            %13 = ktdf.create_token : !ktdf.token
            %14 = ktdf.create_token : !ktdf.token
            %15 = ktdf.create_token : !ktdf.token
            %16 = ktdf.create_token : !ktdf.token
            ktdf.private_yield %alloc, %alloc_7, %11#0, %11#1, %12, %alloc_8, %13, %14, %15, %16 : memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%10#6) {
            ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %10#0[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %10#1[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
          } {applicable_units = ["MNILU"]}
          ktdf.stage depends_in(%10#6) depends_out(%10#7) {
            ktdf.data_transfer from %10#0[0, 0] size [1, 64] to %10#2 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            ktdf.data_transfer from %10#1[0, 0] size [1, 64] to %10#3 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          } {applicable_units = ["L1LU"]}
          ktdf.stage depends_in(%10#7) depends_out(%10#8) {
            %11 = ktdf.read_from_fifo %10#2 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %12 = ktdf.read_from_fifo %10#3 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%11, %12 : tensor<64xf16>, tensor<64xf16>) outs(%8 : tensor<64xf16>) attrs =  {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
            ^bb0(%in: f16, %in_7: f16, %out: f16):
              %14 = arith.addf %in, %in_7 : f16
              linalg.yield %14 : f16
            } -> tensor<64xf16>
            ktdf.write_to_fifo %13, %10#4 : tensor<64xf16>, <"SFU" -> "L1SU", 64xf16>
          } {applicable_units = ["SFU"]}
          ktdf.stage depends_in(%10#8) depends_out(%10#9) {
            ktdf.data_transfer from %10#4 size [64] to %10#5[0, 0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
          } {applicable_units = ["L1SU"]}
          ktdf.stage depends_in(%10#9) depends_out(none) {
            ktdf.data_transfer from %10#5[0, 0] size [1, 64] to %reinterpret_cast_6[0, %arg0] size [1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
          } {applicable_units = ["MNISU"]}
        }
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      return
    }
  }
  module @local_schedule_1 {
    func.func @local_schedule_1() attributes {grid = [4, 8]} {
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %c0_1 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c2048 = arith.constant 2048 : index
      %c4 = arith.constant 4 : index
      %c2 = arith.constant 2 : index
      %c1536 = arith.constant 1536 : index
      %c0_2 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c6144 = arith.constant 6144 : index
      %0 = ktdp.construct_memory_view %c6144, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %1:2 = ktdp.get_compute_tile_id : index, index
      %2 = arith.muli %1#0, %c8 : index
      %3 = arith.addi %2, %1#1 : index
      %4 = ktdp.construct_memory_view %c1536, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
      %5 = arith.divui %1#0, %c2 : index
      %6 = arith.muli %5, %c2 : index
      %7 = arith.divui %1#1, %c4 : index
      %8 = arith.addi %6, %7 : index
      %9 = ktdp.construct_memory_view %c2048, sizes: [32, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<32x64xf16>
      %10 = arith.muli %3, %c64 : index
      %memspacecast = memref.memory_space_cast %0 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%10], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %11 = arith.muli %8, %c64 : index
      %memspacecast_3 = memref.memory_space_cast %4 : memref<4x64xf16> to memref<4x64xf16, "DDR">
      %reinterpret_cast_4 = memref.reinterpret_cast %memspacecast_3 to offset: [%11], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      %12 = tensor.empty() : tensor<64xf16>
      %13 = arith.muli %3, %c64 : index
      %memspacecast_5 = memref.memory_space_cast %9 : memref<32x64xf16> to memref<32x64xf16, "DDR">
      %reinterpret_cast_6 = memref.reinterpret_cast %memspacecast_5 to offset: [%13], sizes: [1, 64], strides: [64, 1] : memref<32x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      scf.for %arg0 = %c0_2 to %c64 step %c64 {
        ktdf.pipeline {
          %14:10 = ktdf.private -> (memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token) {
            %alloc = memref.alloc() : memref<1x64xf16, "L1">
            %alloc_7 = memref.alloc() : memref<1x64xf16, "L1">
            %15:2 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            %16 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
            %alloc_8 = memref.alloc() : memref<1x64xf16, "L1">
            %17 = ktdf.create_token : !ktdf.token
            %18 = ktdf.create_token : !ktdf.token
            %19 = ktdf.create_token : !ktdf.token
            %20 = ktdf.create_token : !ktdf.token
            ktdf.private_yield %alloc, %alloc_7, %15#0, %15#1, %16, %alloc_8, %17, %18, %19, %20 : memref<1x64xf16, "L1">, memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">, !ktdf.token, !ktdf.token, !ktdf.token, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%14#6) {
            ktdf.data_transfer from %reinterpret_cast[0, %arg0] size [1, 64] to %14#0[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
            ktdf.data_transfer from %reinterpret_cast_4[0, %arg0] size [1, 64] to %14#1[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
          } {applicable_units = ["MNILU"]}
          ktdf.stage depends_in(%14#6) depends_out(%14#7) {
            ktdf.data_transfer from %14#0[0, 0] size [1, 64] to %14#2 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
            ktdf.data_transfer from %14#1[0, 0] size [1, 64] to %14#3 size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
          } {applicable_units = ["L1LU"]}
          ktdf.stage depends_in(%14#7) depends_out(%14#8) {
            %15 = ktdf.read_from_fifo %14#2 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %16 = ktdf.read_from_fifo %14#3 : <"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
            %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%15, %16 : tensor<64xf16>, tensor<64xf16>) outs(%12 : tensor<64xf16>) attrs =  {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
            ^bb0(%in: f16, %in_7: f16, %out: f16):
              %18 = arith.addf %in, %in_7 : f16
              linalg.yield %18 : f16
            } -> tensor<64xf16>
            ktdf.write_to_fifo %17, %14#4 : tensor<64xf16>, <"SFU" -> "L1SU", 64xf16>
          } {applicable_units = ["SFU"]}
          ktdf.stage depends_in(%14#8) depends_out(%14#9) {
            ktdf.data_transfer from %14#4 size [64] to %14#5[0, 0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
          } {applicable_units = ["L1SU"]}
          ktdf.stage depends_in(%14#9) depends_out(none) {
            ktdf.data_transfer from %14#5[0, 0] size [1, 64] to %reinterpret_cast_6[0, %arg0] size [1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
          } {applicable_units = ["MNISU"]}
        }
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      return
    }
  }
}



