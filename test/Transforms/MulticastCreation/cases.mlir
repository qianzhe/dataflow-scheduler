// RUN: dataflow-scheduler-opt -multicast-creation --split-input-file %s | FileCheck %s
// RUN: dataflow-scheduler-opt -multicast-creation="min-group-size=3" --split-input-file %s | FileCheck %s --check-prefix=MIN3

// Small DDR -> L1 transfers in a grid of 4 tiles, each reading a row of
// @A, a 4x64 view in global memory. The row index decides the groups.

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Row tid / 2: two groups of two tiles. With min-group-size=3, no multicast.

// CHECK-LABEL: func.func @pairs()
// CHECK:         %[[CT0:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0], [1]]>
// CHECK-NEXT:    %[[MC0:.*]] = ktdf.construct_multicast_group<consumers = %[[CT0]]>
// CHECK-NEXT:    %[[CT1:.*]] = ktdf.construct_compute_tile_group<{{\[}}[2], [3]]>
// CHECK-NEXT:    %[[MC1:.*]] = ktdf.construct_multicast_group<consumers = %[[CT1]]>
// CHECK-NEXT:    ktdf.data_transfer {{.*}} multicast_info = [%[[MC0]], %[[MC1]]]
// MIN3-LABEL:  func.func @pairs()
// MIN3-NOT:      multicast
// MIN3:          return
func.func @pairs() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %tid = ktdp.get_compute_tile_id : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %row = arith.divui %tid, %c2 : index
  %off = arith.muli %row, %c64 : index
  %src = memref.reinterpret_cast %A to offset: [%off], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %src[0, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// The same row on every tile, inside a loop whose IV is a subscript: one group
// of all tiles. The loop runs the same iterations on every tile.

// CHECK-LABEL: func.func @all_tiles_in_loop()
// CHECK:         scf.for
// CHECK:           %[[CT:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0], [1], [2], [3]]>
// CHECK-NEXT:      %[[MC:.*]] = ktdf.construct_multicast_group<consumers = %[[CT]]>
// CHECK-NEXT:      ktdf.data_transfer {{.*}} multicast_info = [%[[MC]]]
func.func @all_tiles_in_loop() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %l1 = memref.alloc() : memref<1x32xf16, "L1">
  scf.for %i = %c0 to %c64 step %c32 {
    ktdf.data_transfer from %A[1, %i] size [1, 32] to %l1[0, 0] size [1, 32] : memref<4x64xf16, "DDR">, memref<1x32xf16, "L1">
  }
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// The tile id in a subscript rather than in the view's offset: row tid / 2
// through affine.apply.

// CHECK-LABEL: func.func @subscript_affine_apply()
// CHECK:         ktdf.construct_compute_tile_group<{{\[}}[0], [1]]>
// CHECK:         ktdf.construct_compute_tile_group<{{\[}}[2], [3]]>
// CHECK:         ktdf.data_transfer {{.*}} multicast_info = [%{{.*}}, %{{.*}}]
func.func @subscript_affine_apply() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %tid = ktdp.get_compute_tile_id : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %row = affine.apply affine_map<(d0) -> (d0 floordiv 2)>(%tid)
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %A[%row, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: a row of its own per tile.

// CHECK-LABEL: func.func @per_tile_unique()
// CHECK-NOT:     multicast
// CHECK:         return
func.func @per_tile_unique() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %tid = ktdp.get_compute_tile_id : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %A[%tid, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: tiles 0 and 1 share row 0, tile 2 reads row 1 alone. The transfer
// would need a singleton group, so none is created.

// CHECK-LABEL: func.func @mixed_singleton()
// CHECK-NOT:     multicast
// CHECK:         return
func.func @mixed_singleton() attributes {grid = [3]} {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %tid = ktdp.get_compute_tile_id : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %row = arith.divui %tid, %c2 : index
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %A[%row, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: the row is chosen with arith.select on the tile id, which the
// analysis does not model.

// CHECK-LABEL: func.func @non_affine_tid()
// CHECK-NOT:     multicast
// CHECK:         return
func.func @non_affine_tid() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %tid = ktdp.get_compute_tile_id : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %low = arith.cmpi ult, %tid, %c2 : index
  %row = arith.select %low, %c0, %c1 : index
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %A[%row, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: the row is read from memory. It has no tile id in it, but memory
// may differ per tile.

// CHECK-LABEL: func.func @index_from_memory(
// CHECK-NOT:     multicast
// CHECK:         return
func.func @index_from_memory(%rows: memref<4xindex, "L1">) attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %row = memref.load %rows[%c0] : memref<4xindex, "L1">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %A[%row, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: the transfer only runs on some tiles (a condition on the tile id).

// CHECK-LABEL: func.func @not_uniform()
// CHECK-NOT:     multicast
// CHECK:         return
func.func @not_uniform() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %tid = ktdp.get_compute_tile_id : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  %low = arith.cmpi ult, %tid, %c2 : index
  scf.if %low {
    ktdf.data_transfer from %A[0, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  }
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: transfers that do not go from global into per-core memory. The same
// L1 address on every tile is different data on every tile.

// CHECK-LABEL: func.func @not_global_to_per_core()
// CHECK-NOT:     multicast
// CHECK:         return
func.func @not_global_to_per_core() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  %l1_b = memref.alloc() : memref<1x64xf16, "L1">
  %fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
  // L1 -> L1, L1 -> FIFO, L1 -> DDR (a store), DDR -> DDR.
  ktdf.data_transfer from %l1[0, 0] size [1, 64] to %l1_b[0, 0] size [1, 64] : memref<1x64xf16, "L1">, memref<1x64xf16, "L1">
  ktdf.data_transfer from %l1[0, 0] size [1, 64] to %fifo size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
  ktdf.data_transfer from %l1[0, 0] size [1, 64] to %A[0, 0] size [1, 64] : memref<1x64xf16, "L1">, memref<4x64xf16, "DDR">
  ktdf.data_transfer from %A[0, 0] size [1, 64] to %A[1, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<4x64xf16, "DDR">
  return
}

// -----

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: already multicast. The existing group is kept and none is added.

// CHECK-LABEL: func.func @already_multicast()
// CHECK-COUNT-1: ktdf.construct_multicast_group
// CHECK-NOT:     ktdf.construct_multicast_group
// CHECK:         ktdf.data_transfer {{.*}} multicast_info = [%{{[^,]*}}] :
func.func @already_multicast() attributes {grid = [4]} {
  %c0 = arith.constant 0 : index
  %view = ktdp.construct_memory_view %c0, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
  %A = memref.memory_space_cast %view : memref<4x64xf16> to memref<4x64xf16, "DDR">
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  %ct = ktdf.construct_compute_tile_group<[[0], [1], [2], [3]]> : !ktdf.compute_tile_group
  %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
  ktdf.data_transfer from %A[0, 0] size [1, 64] to %l1[0, 0] size [1, 64] multicast_info = [%mc] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  return
}

// -----

ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// Negative: no grid, so there are no tiles to group.

// CHECK-LABEL: func.func @no_grid(
// CHECK-NOT:     multicast
// CHECK:         return
func.func @no_grid(%A: memref<4x64xf16, "DDR">) {
  %l1 = memref.alloc() : memref<1x64xf16, "L1">
  ktdf.data_transfer from %A[0, 0] size [1, 64] to %l1[0, 0] size [1, 64] : memref<4x64xf16, "DDR">, memref<1x64xf16, "L1">
  return
}
