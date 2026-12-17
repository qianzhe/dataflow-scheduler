// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" -verify-diagnostics -split-input-file %s

// Multicast transfers that ktdflowering-to-dfir must reject. Each case
// is the input of multicast-mem2core.mlir with only X, changed as described.
// The transfer is then left in place and the pass fails at the first op it
// could not lower.

// The groups pair the cores by column ({0, 2}, {1, 3}), but X is read by
// row (tile / 2): cores 0 and 2 read different rows.
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  // expected-error @below {{failed to run operation lowerings for source_mismatch}}
  func.func @source_mismatch() attributes {grid = [4 : index]} {
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %c64 = arith.constant 64 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
    %1 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
    %2 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnilu", type = "mnilu"} : index
    %3 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnilu", type = "mnilu"} : index
    %16 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnisu", type = "mnisu"} : index
    %17 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnisu", type = "mnisu"} : index
    %18 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnisu", type = "mnisu"} : index
    %19 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnisu", type = "mnisu"} : index
    %20 = ktdp.get_compute_tile_id : index
    %21 = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1], [%c2 -> %2], [%c3 -> %3]):index
    %22 = uniform.query_map(map:%21, key:%20) : index
    %29 = uniform.def_immutable_mapping([%c0 -> %16], [%c1 -> %17], [%c2 -> %18], [%c3 -> %19]):index
    %30 = uniform.query_map(map:%29, key:%20) : index
    %31 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<2x64xf16>
    %32 = ktdp.get_compute_tile_id : index
    // X row: m = tile / 2; OUT row: tile.
    %33 = arith.divui %32, %c2 : index
    %35 = ktdp.construct_memory_view %c256, sizes: [1, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x64xf16>
    %36 = ktdp.construct_memory_view %c512, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
    %39 = arith.muli %33, %c64 : index
    %memspacecast = memref.memory_space_cast %31 : memref<2x64xf16> to memref<2x64xf16, "DDR">
    %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%39], sizes: [1, 64], strides: [64, 1] : memref<2x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    %memspacecast_0 = memref.memory_space_cast %35 : memref<1x64xf16> to memref<1x64xf16, "DDR">
    %41 = arith.muli %32, %c64 : index
    %memspacecast_1 = memref.memory_space_cast %36 : memref<4x64xf16> to memref<4x64xf16, "DDR">
    %reinterpret_cast_2 = memref.reinterpret_cast %memspacecast_1 to offset: [%41], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    ktdf_lowering.execute_on %22, %30 {
      %42 = builtin.unrealized_conversion_cast %c0 : index to memref<1x64xf16, "L1">
      %43 = builtin.unrealized_conversion_cast %c64 : index to memref<1x64xf16, "L1">
      ktdf_lowering.execute_on %22 {
        // The first op left over; the pass stops there.
        // expected-error @below {{failed to legalize operation 'ktdf_lowering.construct_multicast_group' that was explicitly marked illegal}}
        %47 = ktdf_lowering.construct_multicast_group<consumers = [[0], [2]]> {group_id = 0 : i32} : !ktdf.multicast_group
        %48 = ktdf_lowering.construct_multicast_group<consumers = [[1], [3]]> {group_id = 1 : i32} : !ktdf.multicast_group
        // expected-error @below {{multicast group 0: cores 0 and 2 read different sources}}
        ktdf.data_transfer from %reinterpret_cast[0, %c0 * 64] size [1, 64] to %42[0, 0] size [1, 64] multicast_info = [%47, %48] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
      }
      ktdf_lowering.signal %22, %30
      ktdf_lowering.execute_on %30 {
        ktdf.data_transfer from %42[0, 0] size [1, 64] to %reinterpret_cast_2[0, %c0 * 64] size [1, 64] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      }
    }
    return
  }
}

// -----

// A group with a producer tile is core-to-core multicast.
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  // expected-error @below {{failed to run operation lowerings for compute_tile_producer}}
  func.func @compute_tile_producer() attributes {grid = [4 : index]} {
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %c64 = arith.constant 64 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
    %1 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
    %2 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnilu", type = "mnilu"} : index
    %3 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnilu", type = "mnilu"} : index
    %16 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnisu", type = "mnisu"} : index
    %17 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnisu", type = "mnisu"} : index
    %18 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnisu", type = "mnisu"} : index
    %19 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnisu", type = "mnisu"} : index
    %20 = ktdp.get_compute_tile_id : index
    %21 = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1], [%c2 -> %2], [%c3 -> %3]):index
    %22 = uniform.query_map(map:%21, key:%20) : index
    %29 = uniform.def_immutable_mapping([%c0 -> %16], [%c1 -> %17], [%c2 -> %18], [%c3 -> %19]):index
    %30 = uniform.query_map(map:%29, key:%20) : index
    %31 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<2x64xf16>
    %32 = ktdp.get_compute_tile_id : index
    // X row: m = tile / 2; OUT row: tile.
    %33 = arith.divui %32, %c2 : index
    %35 = ktdp.construct_memory_view %c256, sizes: [1, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x64xf16>
    %36 = ktdp.construct_memory_view %c512, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
    %39 = arith.muli %33, %c64 : index
    %memspacecast = memref.memory_space_cast %31 : memref<2x64xf16> to memref<2x64xf16, "DDR">
    %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%39], sizes: [1, 64], strides: [64, 1] : memref<2x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    %memspacecast_0 = memref.memory_space_cast %35 : memref<1x64xf16> to memref<1x64xf16, "DDR">
    %41 = arith.muli %32, %c64 : index
    %memspacecast_1 = memref.memory_space_cast %36 : memref<4x64xf16> to memref<4x64xf16, "DDR">
    %reinterpret_cast_2 = memref.reinterpret_cast %memspacecast_1 to offset: [%41], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    ktdf_lowering.execute_on %22, %30 {
      %42 = builtin.unrealized_conversion_cast %c0 : index to memref<1x64xf16, "L1">
      %43 = builtin.unrealized_conversion_cast %c64 : index to memref<1x64xf16, "L1">
      ktdf_lowering.execute_on %22 {
        // The first op left over; the pass stops there.
        // expected-error @below {{failed to legalize operation 'ktdf_lowering.construct_multicast_group' that was explicitly marked illegal}}
        %47 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
        // expected-error @below {{'ktdf_lowering.construct_multicast_group' op core-to-core multicast is not supported yet}}
        %48 = ktdf_lowering.construct_multicast_group<producer = [0], consumers = [[2], [3]]> {group_id = 1 : i32} : !ktdf.multicast_group
        ktdf.data_transfer from %reinterpret_cast[0, %c0 * 64] size [1, 64] to %42[0, 0] size [1, 64] multicast_info = [%47, %48] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
      }
      ktdf_lowering.signal %22, %30
      ktdf_lowering.execute_on %30 {
        ktdf.data_transfer from %42[0, 0] size [1, 64] to %reinterpret_cast_2[0, %c0 * 64] size [1, 64] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      }
    }
    return
  }
}

// -----

// Cores 2 and 3 are in no group of X.
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  // expected-error @below {{failed to run operation lowerings for core_in_no_group}}
  func.func @core_in_no_group() attributes {grid = [4 : index]} {
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %c64 = arith.constant 64 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
    %1 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
    %2 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnilu", type = "mnilu"} : index
    %3 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnilu", type = "mnilu"} : index
    %16 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnisu", type = "mnisu"} : index
    %17 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnisu", type = "mnisu"} : index
    %18 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnisu", type = "mnisu"} : index
    %19 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnisu", type = "mnisu"} : index
    %20 = ktdp.get_compute_tile_id : index
    %21 = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1], [%c2 -> %2], [%c3 -> %3]):index
    %22 = uniform.query_map(map:%21, key:%20) : index
    %29 = uniform.def_immutable_mapping([%c0 -> %16], [%c1 -> %17], [%c2 -> %18], [%c3 -> %19]):index
    %30 = uniform.query_map(map:%29, key:%20) : index
    %31 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<2x64xf16>
    %32 = ktdp.get_compute_tile_id : index
    // X row: m = tile / 2; OUT row: tile.
    %33 = arith.divui %32, %c2 : index
    %35 = ktdp.construct_memory_view %c256, sizes: [1, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x64xf16>
    %36 = ktdp.construct_memory_view %c512, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
    %39 = arith.muli %33, %c64 : index
    %memspacecast = memref.memory_space_cast %31 : memref<2x64xf16> to memref<2x64xf16, "DDR">
    %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%39], sizes: [1, 64], strides: [64, 1] : memref<2x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    %memspacecast_0 = memref.memory_space_cast %35 : memref<1x64xf16> to memref<1x64xf16, "DDR">
    %41 = arith.muli %32, %c64 : index
    %memspacecast_1 = memref.memory_space_cast %36 : memref<4x64xf16> to memref<4x64xf16, "DDR">
    %reinterpret_cast_2 = memref.reinterpret_cast %memspacecast_1 to offset: [%41], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    ktdf_lowering.execute_on %22, %30 {
      %42 = builtin.unrealized_conversion_cast %c0 : index to memref<1x64xf16, "L1">
      %43 = builtin.unrealized_conversion_cast %c64 : index to memref<1x64xf16, "L1">
      ktdf_lowering.execute_on %22 {
        // The first op left over; the pass stops there.
        // expected-error @below {{failed to legalize operation 'ktdf_lowering.construct_multicast_group' that was explicitly marked illegal}}
        %47 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
        // expected-error @below {{multicast transfer: core 2 is in no group}}
        ktdf.data_transfer from %reinterpret_cast[0, %c0 * 64] size [1, 64] to %42[0, 0] size [1, 64] multicast_info = [%47] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
      }
      ktdf_lowering.signal %22, %30
      ktdf_lowering.execute_on %30 {
        ktdf.data_transfer from %42[0, 0] size [1, 64] to %reinterpret_cast_2[0, %c0 * 64] size [1, 64] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      }
    }
    return
  }
}

// -----

// Core 1 is in both groups of X.
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  // expected-error @below {{failed to run operation lowerings for core_in_two_groups}}
  func.func @core_in_two_groups() attributes {grid = [4 : index]} {
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %c64 = arith.constant 64 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
    %1 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
    %2 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnilu", type = "mnilu"} : index
    %3 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnilu", type = "mnilu"} : index
    %16 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnisu", type = "mnisu"} : index
    %17 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnisu", type = "mnisu"} : index
    %18 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnisu", type = "mnisu"} : index
    %19 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnisu", type = "mnisu"} : index
    %20 = ktdp.get_compute_tile_id : index
    %21 = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1], [%c2 -> %2], [%c3 -> %3]):index
    %22 = uniform.query_map(map:%21, key:%20) : index
    %29 = uniform.def_immutable_mapping([%c0 -> %16], [%c1 -> %17], [%c2 -> %18], [%c3 -> %19]):index
    %30 = uniform.query_map(map:%29, key:%20) : index
    %31 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<2x64xf16>
    %32 = ktdp.get_compute_tile_id : index
    // X row: m = tile / 2; OUT row: tile.
    %33 = arith.divui %32, %c2 : index
    %35 = ktdp.construct_memory_view %c256, sizes: [1, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x64xf16>
    %36 = ktdp.construct_memory_view %c512, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
    %39 = arith.muli %33, %c64 : index
    %memspacecast = memref.memory_space_cast %31 : memref<2x64xf16> to memref<2x64xf16, "DDR">
    %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%39], sizes: [1, 64], strides: [64, 1] : memref<2x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    %memspacecast_0 = memref.memory_space_cast %35 : memref<1x64xf16> to memref<1x64xf16, "DDR">
    %41 = arith.muli %32, %c64 : index
    %memspacecast_1 = memref.memory_space_cast %36 : memref<4x64xf16> to memref<4x64xf16, "DDR">
    %reinterpret_cast_2 = memref.reinterpret_cast %memspacecast_1 to offset: [%41], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    ktdf_lowering.execute_on %22, %30 {
      %42 = builtin.unrealized_conversion_cast %c0 : index to memref<1x64xf16, "L1">
      %43 = builtin.unrealized_conversion_cast %c64 : index to memref<1x64xf16, "L1">
      ktdf_lowering.execute_on %22 {
        // The first op left over; the pass stops there.
        // expected-error @below {{failed to legalize operation 'ktdf_lowering.construct_multicast_group' that was explicitly marked illegal}}
        %47 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
        %48 = ktdf_lowering.construct_multicast_group<consumers = [[1], [2], [3]]> {group_id = 1 : i32} : !ktdf.multicast_group
        // expected-error @below {{multicast transfer: core 1 is in more than one group (0 and 1)}}
        ktdf.data_transfer from %reinterpret_cast[0, %c0 * 64] size [1, 64] to %42[0, 0] size [1, 64] multicast_info = [%47, %48] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
      }
      ktdf_lowering.signal %22, %30
      ktdf_lowering.execute_on %30 {
        ktdf.data_transfer from %42[0, 0] size [1, 64] to %reinterpret_cast_2[0, %c0 * 64] size [1, 64] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      }
    }
    return
  }
}

// -----

// A ktdf group was not lowered by multicast-group-assignment.
#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  // expected-error @below {{failed to run operation lowerings for missing_group_id}}
  func.func @missing_group_id() attributes {grid = [4 : index]} {
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %c64 = arith.constant 64 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnilu", type = "mnilu"} : index
    %1 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnilu", type = "mnilu"} : index
    %2 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnilu", type = "mnilu"} : index
    %3 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnilu", type = "mnilu"} : index
    %16 = dataflow.get_unit {core = 0 : i32, corelet = 0 : i32, name = "C0-mnisu", type = "mnisu"} : index
    %17 = dataflow.get_unit {core = 1 : i32, corelet = 0 : i32, name = "C1-mnisu", type = "mnisu"} : index
    %18 = dataflow.get_unit {core = 2 : i32, corelet = 0 : i32, name = "C2-mnisu", type = "mnisu"} : index
    %19 = dataflow.get_unit {core = 3 : i32, corelet = 0 : i32, name = "C3-mnisu", type = "mnisu"} : index
    %20 = ktdp.get_compute_tile_id : index
    %21 = uniform.def_immutable_mapping([%c0 -> %0], [%c1 -> %1], [%c2 -> %2], [%c3 -> %3]):index
    %22 = uniform.query_map(map:%21, key:%20) : index
    %29 = uniform.def_immutable_mapping([%c0 -> %16], [%c1 -> %17], [%c2 -> %18], [%c3 -> %19]):index
    %30 = uniform.query_map(map:%29, key:%20) : index
    %31 = ktdp.construct_memory_view %c0, sizes: [2, 64], strides: [64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<2x64xf16>
    %32 = ktdp.get_compute_tile_id : index
    // X row: m = tile / 2; OUT row: tile.
    %33 = arith.divui %32, %c2 : index
    %35 = ktdp.construct_memory_view %c256, sizes: [1, 64], strides: [64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x64xf16>
    %36 = ktdp.construct_memory_view %c512, sizes: [4, 64], strides: [64, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<4x64xf16>
    %39 = arith.muli %33, %c64 : index
    %memspacecast = memref.memory_space_cast %31 : memref<2x64xf16> to memref<2x64xf16, "DDR">
    %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%39], sizes: [1, 64], strides: [64, 1] : memref<2x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    %memspacecast_0 = memref.memory_space_cast %35 : memref<1x64xf16> to memref<1x64xf16, "DDR">
    %41 = arith.muli %32, %c64 : index
    %memspacecast_1 = memref.memory_space_cast %36 : memref<4x64xf16> to memref<4x64xf16, "DDR">
    %reinterpret_cast_2 = memref.reinterpret_cast %memspacecast_1 to offset: [%41], sizes: [1, 64], strides: [64, 1] : memref<4x64xf16, "DDR"> to memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
    ktdf_lowering.execute_on %22, %30 {
      %42 = builtin.unrealized_conversion_cast %c0 : index to memref<1x64xf16, "L1">
      %43 = builtin.unrealized_conversion_cast %c64 : index to memref<1x64xf16, "L1">
      ktdf_lowering.execute_on %22 {
        // The first op left over; the pass stops there.
        // expected-error @below {{failed to legalize operation 'ktdf.construct_compute_tile_group' that was explicitly marked illegal}}
        %ct = ktdf.construct_compute_tile_group<[[0], [1], [2], [3]]> : !ktdf.compute_tile_group
        %47 = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
        // expected-error @below {{multicast_info must be a ktdf_lowering.construct_multicast_group (run multicast-group-assignment before ktdf-to-ktdflowering)}}
        ktdf.data_transfer from %reinterpret_cast[0, %c0 * 64] size [1, 64] to %42[0, 0] size [1, 64] multicast_info = [%47] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
      }
      ktdf_lowering.signal %22, %30
      ktdf_lowering.execute_on %30 {
        ktdf.data_transfer from %42[0, 0] size [1, 64] to %reinterpret_cast_2[0, %c0 * 64] size [1, 64] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      }
    }
    return
  }
}

