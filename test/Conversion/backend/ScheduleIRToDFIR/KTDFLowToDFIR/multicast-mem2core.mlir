// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s | FileCheck %s

// Memory-to-core multicast: OUT[tile] = X[tile / 2] + W[0] on 4 cores,
// as multicast-group-assignment leaves it (the IR before ktdflowering-to-dfir
// of a 2x2 kernel run with -enable-multicast-creation, cut down to the MNILU
// loads and the MNISU store).
//
// In the MNILU program unit each group becomes, right before its transfer, a
// dataflow.create_multicast_group whose producer is the MNISU of the same core
// (the store unit the device pairs with MNILU), selected per core by a
// query_map. X has two groups (cores {0, 1} and {2, 3}), so a second map picks
// each core's group; W has one group of all four cores and uses it directly.

// CHECK-LABEL: func.func @mem2core
// CHECK-DAG:     %[[LU0:.*]] = dataflow.get_unit {core = 0 : i32, {{.*}}type = "mnilu"}
// CHECK-DAG:     %[[LU1:.*]] = dataflow.get_unit {core = 1 : i32, {{.*}}type = "mnilu"}
// CHECK-DAG:     %[[LU2:.*]] = dataflow.get_unit {core = 2 : i32, {{.*}}type = "mnilu"}
// CHECK-DAG:     %[[LU3:.*]] = dataflow.get_unit {core = 3 : i32, {{.*}}type = "mnilu"}
// CHECK-DAG:     %[[SU0:.*]] = dataflow.get_unit {core = 0 : i32, {{.*}}type = "mnisu"}
// CHECK-DAG:     %[[SU1:.*]] = dataflow.get_unit {core = 1 : i32, {{.*}}type = "mnisu"}
// CHECK-DAG:     %[[SU2:.*]] = dataflow.get_unit {core = 2 : i32, {{.*}}type = "mnisu"}
// CHECK-DAG:     %[[SU3:.*]] = dataflow.get_unit {core = 3 : i32, {{.*}}type = "mnisu"}
// CHECK:         dataflow.program_unit iter_arg : %[[ARG:.*]] -> (%[[LU0]], %[[LU1]], %[[LU2]], %[[LU3]])

// X: two groups of two cores; the source row is the same within a group.
// CHECK:           uniform.def_immutable_mapping([%[[LU0]] -> %[[R0:.*]]], [%[[LU1]] -> %[[R0]]], [%[[LU2]] -> %[[R1:.*]]], [%[[LU3]] -> %[[R1]]])
// CHECK:           %[[PMAP:.*]] = uniform.def_immutable_mapping([%[[LU0]] -> %[[SU0]]], [%[[LU1]] -> %[[SU1]]], [%[[LU2]] -> %[[SU2]]], [%[[LU3]] -> %[[SU3]]])
// CHECK-NEXT:      %[[P:.*]] = uniform.query_map(map:%[[PMAP]], key:%[[ARG]])
// CHECK-NEXT:      %[[G0:.*]] = dataflow.create_multicast_group(%[[P]] -> ()) {count = 0 : i32, group_id = 0 : i32, num_consumers = 2 : i32} : index
// CHECK-NEXT:      %[[G1:.*]] = dataflow.create_multicast_group(%[[P]] -> ()) {count = 0 : i32, group_id = 1 : i32, num_consumers = 2 : i32} : index
// CHECK-NEXT:      %[[GMAP:.*]] = uniform.def_immutable_mapping([%[[LU0]] -> %[[G0]]], [%[[LU1]] -> %[[G0]]], [%[[LU2]] -> %[[G1]]], [%[[LU3]] -> %[[G1]]])
// CHECK-NEXT:      %[[GX:.*]] = uniform.query_map(map:%[[GMAP]], key:%[[ARG]])
// CHECK-NEXT:      agen.composite_load_and_store
// CHECK-NEXT:        time_symbols(), load_iv({{.*}}), multicast_info = %[[GX]]{{$}}
// CHECK:             : memref<2x64xf16>, memref<1x64xf16>

// W: one group of all cores, no selection map.
// CHECK:           %[[P2:.*]] = uniform.query_map
// CHECK-NEXT:      %[[GW:.*]] = dataflow.create_multicast_group(%[[P2]] -> ()) {count = 0 : i32, group_id = 2 : i32, num_consumers = 4 : i32} : index
// CHECK-NEXT:      agen.composite_load_and_store
// CHECK-NEXT:        time_symbols(), load_iv({{.*}}), multicast_info = %[[GW]]{{$}}
// CHECK:             : memref<1x64xf16>, memref<1x64xf16>
// CHECK:         }

// The MNISU program unit stores OUT without multicast and has no group.
// CHECK:         dataflow.program_unit iter_arg : %{{.*}} -> (%[[SU0]], %[[SU1]], %[[SU2]], %[[SU3]])
// CHECK-NOT:       multicast
// CHECK:         return

#set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set1 = affine_set<(d0, d1) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 63 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 63 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @mem2core() attributes {grid = [4 : index]} {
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
        %47 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
        %48 = ktdf_lowering.construct_multicast_group<consumers = [[2], [3]]> {group_id = 1 : i32} : !ktdf.multicast_group
        ktdf.data_transfer from %reinterpret_cast[0, %c0 * 64] size [1, 64] to %42[0, 0] size [1, 64] multicast_info = [%47, %48] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">, memref<1x64xf16, "L1">
        %49 = ktdf_lowering.construct_multicast_group<consumers = [[0], [1], [2], [3]]> {group_id = 2 : i32} : !ktdf.multicast_group
        ktdf.data_transfer from %memspacecast_0[0, %c0 * 64] size [1, 64] to %43[0, 0] size [1, 64] multicast_info = [%49] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, "DDR">, memref<1x64xf16, "L1">
      }
      ktdf_lowering.signal %22, %30
      ktdf_lowering.execute_on %30 {
        ktdf.data_transfer from %42[0, 0] size [1, 64] to %reinterpret_cast_2[0, %c0 * 64] size [1, 64] {dataflow_scheduler.access_granularity = 32 : i64} : memref<1x64xf16, "L1">, memref<1x64xf16, strided<[64, 1], offset: ?>, "DDR">
      }
    }
    return
  }
}
