// RUN: dataflow-scheduler-opt -verify-multicast-preserved -ktir-to-dfir -enable-multicast-creation %s | FileCheck %s

// The "on" counterpart of multicast-disabled.mlir (same kernel): with
// -enable-multicast-creation the full pipeline turns the X, Y and T loads into
// DFIR multicast loads, and -verify-multicast-preserved finds no pass that
// drops one (wrap-program-dfir moves each body to @<name>_body).
//
// Groups per load (ids restart in each program):
//   local_schedule_0: X 4 x 8 (ids 0..3), Y 8 x 4 (ids 4..11);
//   local_schedule_1: T 4 x 8 (ids 0..3).

// CHECK-LABEL: func.func @local_schedule_0_body
// CHECK-COUNT-4: dataflow.create_multicast_group({{.*}}) {count = 0 : i32, group_id = {{[0-3]}} : i32, num_consumers = 8 : i32}
// CHECK:         %[[X:.*]] = uniform.query_map
// CHECK-NEXT:    agen.composite_load_and_store
// CHECK-NEXT:      time_symbols(), load_iv({{.*}}), multicast_info = %[[X]]{{$}}
// CHECK-COUNT-8: dataflow.create_multicast_group({{.*}}) {count = 0 : i32, group_id = {{[4-9]|1[01]}} : i32, num_consumers = 4 : i32}
// CHECK:         %[[Y:.*]] = uniform.query_map
// CHECK-NEXT:    agen.composite_load_and_store
// CHECK-NEXT:      time_symbols(), load_iv({{.*}}), multicast_info = %[[Y]]{{$}}
// CHECK-NOT:     multicast
// CHECK-LABEL: func.func @local_schedule_1_body
// CHECK-COUNT-4: dataflow.create_multicast_group({{.*}}) {count = 0 : i32, group_id = {{[0-3]}} : i32, num_consumers = 8 : i32}
// CHECK:         %[[T:.*]] = uniform.query_map
// CHECK-NEXT:    agen.composite_load_and_store
// CHECK-NEXT:      time_symbols(), load_iv({{.*}}), multicast_info = %[[T]]{{$}}
// CHECK-NOT:     multicast
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")

  func.func @grid_2d_groups() attributes {grid = [4, 8]} {
    %c0 = arith.constant 0 : index
    %tid:2 = ktdp.get_compute_tile_id : index, index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    // flat = m * 8 + n
    %m8 = arith.muli %tid#0, %c8 : index
    %flat = arith.addi %m8, %tid#1 : index
    // blk = (m / 2) * 2 + n / 4  (2x4 blocks of tiles)
    %mh = arith.divui %tid#0, %c2 : index
    %mh2 = arith.muli %mh, %c2 : index
    %nq = arith.divui %tid#1, %c4 : index
    %blk = arith.addi %mh2, %nq : index
    // X[4x64]: row = m -> 4 groups of 8 tiles
    %X_addr = arith.constant 0 : index
    %X_view = ktdp.construct_memory_view %X_addr, sizes: [4, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<4x64xf16>
    // Y[8x64]: row = n -> 8 groups of 4 tiles
    %Y_addr = arith.constant 512 : index
    %Y_view = ktdp.construct_memory_view %Y_addr, sizes: [8, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 7 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<8x64xf16>
    // T[4x64]: row = (m / 2) * 2 + n / 4 -> 4 groups of 8 tiles
    %T_addr = arith.constant 1536 : index
    %T_view = ktdp.construct_memory_view %T_addr, sizes: [4, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<4x64xf16>
    // OUT[32x64]: row = flat core id (one row per tile)
    %OUT_addr = arith.constant 2048 : index
    %OUT_view = ktdp.construct_memory_view %OUT_addr, sizes: [32, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<32x64xf16>
    // TMP[32x64]: row = flat core id; s0 goes through memory before the
    // second add
    %TMP_addr = arith.constant 6144 : index
    %TMP_view = ktdp.construct_memory_view %TMP_addr, sizes: [32, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<32x64xf16>
    %X_t = ktdp.construct_access_tile %X_view[%tid#0, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<4x64xf16> -> !ktdp.access_tile<1x64xindex>
    %X = ktdp.load %X_t : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %Y_t = ktdp.construct_access_tile %Y_view[%tid#1, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<8x64xf16> -> !ktdp.access_tile<1x64xindex>
    %Y = ktdp.load %Y_t : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %s0_e = tensor.empty() : tensor<1x64xf16>
    %s0 = linalg.add ins(%X, %Y : tensor<1x64xf16>, tensor<1x64xf16>) outs(%s0_e : tensor<1x64xf16>) -> tensor<1x64xf16>
    %TMP_wt = ktdp.construct_access_tile %TMP_view[%flat, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<32x64xf16> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %s0, %TMP_wt : tensor<1x64xf16>, !ktdp.access_tile<1x64xindex>
    %TMP_rt = ktdp.construct_access_tile %TMP_view[%flat, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<32x64xf16> -> !ktdp.access_tile<1x64xindex>
    %s0_in = ktdp.load %TMP_rt : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %T_t = ktdp.construct_access_tile %T_view[%blk, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<4x64xf16> -> !ktdp.access_tile<1x64xindex>
    %T = ktdp.load %T_t : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %s1_e = tensor.empty() : tensor<1x64xf16>
    %s1 = linalg.add ins(%s0_in, %T : tensor<1x64xf16>, tensor<1x64xf16>) outs(%s1_e : tensor<1x64xf16>) -> tensor<1x64xf16>
    %OUT_t = ktdp.construct_access_tile %OUT_view[%flat, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<32x64xf16> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %s1, %OUT_t : tensor<1x64xf16>, !ktdp.access_tile<1x64xindex>
    return
  }

}
