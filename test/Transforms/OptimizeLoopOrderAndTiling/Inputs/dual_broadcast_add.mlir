// The input to -optimize-loop-order-and-tiling for a dual-broadcast add,
// Z[b, i, j] = X[b, i, j] + W[i, j] + V[b, j] with X, Z: 32x256x4096xf16 on 4 cores.
// Captured with -mlir-print-ir-before=optimize-loop-order-and-tiling from the
// -ktir-to-dfir pipeline. It has three tile sizes and three sets of loop positions.

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (0, d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d0, 0, d2)>
#set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>
#set1 = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>
#set2 = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 4095 >= 0)>
module {
  module {
    func.func @dual_broadcast_add() attributes {grid = [4]} {
      call @local_schedule_0() : () -> ()
      return
    }
    func.func private @local_schedule_0()
  }
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func @local_schedule_0() attributes {grid = [4]} {
      %c32768 = arith.constant 32768 : index
      %c8388608 = arith.constant 8388608 : index
      %c0 = arith.constant 0 : index
      %c256 = arith.constant 256 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c69468160 = arith.constant 69468160 : index
      %c69206016 = arith.constant 69206016 : index
      %c67108864 = arith.constant 67108864 : index
      %c8 = arith.constant 8 : index
      %0 = ktdp.construct_memory_view %c0, sizes: [32, 256, 4096], strides: [1048576, 4096, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<32x256x4096xf16>
      %1 = ktdp.get_compute_tile_id : index
      %2 = ktdp.construct_memory_view %c67108864, sizes: [1, 256, 4096], strides: [1048576, 4096, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x256x4096xf16>
      %3 = ktdp.construct_memory_view %c69206016, sizes: [32, 1, 4096], strides: [4096, 4096, 1] {coordinate_set = #set2, memory_space = #ktdp.memory_space<global>} : memref<32x1x4096xf16>
      %4 = ktdp.construct_memory_view %c69468160, sizes: [32, 256, 4096], strides: [1048576, 4096, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<32x256x4096xf16>
      %5 = arith.muli %1, %c8388608 : index
      %memspacecast = memref.memory_space_cast %0 : memref<32x256x4096xf16> to memref<32x256x4096xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%5], sizes: [8, 256, 4096], strides: [1048576, 4096, 1] : memref<32x256x4096xf16, "DDR"> to memref<8x256x4096xf16, strided<[1048576, 4096, 1], offset: ?>, "DDR">
      %memspacecast_0 = memref.memory_space_cast %2 : memref<1x256x4096xf16> to memref<1x256x4096xf16, "DDR">
      %6 = arith.muli %1, %c32768 : index
      %memspacecast_1 = memref.memory_space_cast %3 : memref<32x1x4096xf16> to memref<32x1x4096xf16, "DDR">
      %reinterpret_cast_2 = memref.reinterpret_cast %memspacecast_1 to offset: [%6], sizes: [8, 1, 4096], strides: [4096, 4096, 1] : memref<32x1x4096xf16, "DDR"> to memref<8x1x4096xf16, strided<[4096, 4096, 1], offset: ?>, "DDR">
      %7 = tensor.empty() : tensor<1x1x64xf16>
      %8 = arith.muli %1, %c8388608 : index
      %memspacecast_3 = memref.memory_space_cast %4 : memref<32x256x4096xf16> to memref<32x256x4096xf16, "DDR">
      %reinterpret_cast_4 = memref.reinterpret_cast %memspacecast_3 to offset: [%8], sizes: [8, 256, 4096], strides: [1048576, 4096, 1] : memref<32x256x4096xf16, "DDR"> to memref<8x256x4096xf16, strided<[1048576, 4096, 1], offset: ?>, "DDR">
      %9 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %10 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %11 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %12 = arith.ceildivui %c8, %9 : index
      %alloc = memref.alloc(%10, %11) : memref<?x?x1x1x64xf16, "L1">
      %alloc_5 = memref.alloc(%10, %11) : memref<?x?x1x1x64xf16, "L1">
      %alloc_6 = memref.alloc(%10, %11) : memref<?x?x1x1x64xf16, "L1">
      %alloc_7 = memref.alloc(%10, %11) : memref<?x?x1x1x64xf16, "L1">
      %alloc_8 = memref.alloc(%11) : memref<?x1x1x64xf16, "L1">
      %alloc_9 = memref.alloc(%11) : memref<?x1x1x64xf16, "L1">
      %alloc_10 = memref.alloc(%10, %11) : memref<?x?x1x1x64xf16, "L1">
      %alloc_11 = memref.alloc(%10, %11) : memref<?x?x1x1x64xf16, "L1">
      %13 = arith.ceildivui %c256, %10 : index
      %14 = arith.ceildivui %c64, %11 : index
      %15 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
      %16 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
      %17 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 2 : index} : index
      %c1_12 = arith.constant 1 : index
      %18 = arith.cmpi eq, %15, %c1_12 : index
      %19 = arith.select %18, %13, %14 : index
      %c0_13 = arith.constant 0 : index
      %20 = arith.cmpi eq, %15, %c0_13 : index
      %21 = arith.select %20, %12, %19 : index
      %c1_14 = arith.constant 1 : index
      %22 = arith.cmpi eq, %16, %c1_14 : index
      %23 = arith.select %22, %13, %14 : index
      %c0_15 = arith.constant 0 : index
      %24 = arith.cmpi eq, %16, %c0_15 : index
      %25 = arith.select %24, %12, %23 : index
      %c1_16 = arith.constant 1 : index
      %26 = arith.cmpi eq, %17, %c1_16 : index
      %27 = arith.select %26, %13, %14 : index
      %c0_17 = arith.constant 0 : index
      %28 = arith.cmpi eq, %17, %c0_17 : index
      %29 = arith.select %28, %12, %27 : index
      scf.for %arg0 = %c0 to %21 step %c1 {
        scf.for %arg1 = %c0 to %25 step %c1 {
          scf.for %arg2 = %c0 to %29 step %c1 {
            %c0_18 = arith.constant 0 : index
            %30 = arith.cmpi eq, %16, %c0_18 : index
            %31 = arith.select %30, %arg1, %arg2 : index
            %32 = arith.cmpi eq, %15, %c0_18 : index
            %33 = arith.select %32, %arg0, %31 : index
            %c1_19 = arith.constant 1 : index
            %34 = arith.cmpi eq, %16, %c1_19 : index
            %35 = arith.select %34, %arg1, %arg2 : index
            %36 = arith.cmpi eq, %15, %c1_19 : index
            %37 = arith.select %36, %arg0, %35 : index
            %c2 = arith.constant 2 : index
            %38 = arith.cmpi eq, %16, %c2 : index
            %39 = arith.select %38, %arg1, %arg2 : index
            %40 = arith.cmpi eq, %15, %c2 : index
            %41 = arith.select %40, %arg0, %39 : index
            %42 = ktdf.tiling.derive_size [%33 : %9], total_size = %c8 : index
            %43 = ktdf.tiling.derive_size [%37 : %10], total_size = %c256 : index
            %44 = ktdf.tiling.derive_size [%41 : %11], total_size = %c64 : index
            scf.for %arg3 = %c0 to %42 step %c1 {
              %45 = ktdf.tiling.linearize_index [%33 : %9], [%arg3 : %c1] : index
              %46 = ktdf.buffer_phase(%arg0, %arg1, %arg2, %arg3) {num_phases = 2 : i64} : index
              %47 = ktdf.select_memref %46[%alloc, %alloc_5] : memref<?x?x1x1x64xf16, "L1">
              %48 = ktdf.select_memref %46[%alloc_6, %alloc_7] : memref<?x?x1x1x64xf16, "L1">
              %49 = ktdf.select_memref %46[%alloc_8, %alloc_9] : memref<?x1x1x64xf16, "L1">
              %50 = ktdf.select_memref %46[%alloc_10, %alloc_11] : memref<?x?x1x1x64xf16, "L1">
              ktdf.pipeline modulo(size : 2) {
                %51:2 = ktdf.private -> (!ktdf.token, !ktdf.token) {
                  %52 = ktdf.create_token : !ktdf.token
                  %53 = ktdf.create_token : !ktdf.token
                  ktdf.private_yield %52, %53 : !ktdf.token, !ktdf.token
                }
                ktdf.stage depends_in(none) depends_out(%51#0) {
                  %52 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
                  %53 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
                  %c0_20 = arith.constant 0 : index
                  %54 = arith.cmpi eq, %52, %c0_20 : index
                  %55 = arith.select %54, %43, %44 : index
                  %c0_21 = arith.constant 0 : index
                  %56 = arith.cmpi eq, %53, %c0_21 : index
                  %57 = arith.select %56, %43, %44 : index
                  scf.for %arg4 = %c0 to %55 step %c1 {
                    scf.for %arg5 = %c0 to %57 step %c1 {
                      %c0_22 = arith.constant 0 : index
                      %58 = arith.cmpi eq, %52, %c0_22 : index
                      %59 = arith.select %58, %arg4, %arg5 : index
                      %c1_23 = arith.constant 1 : index
                      %60 = arith.cmpi eq, %52, %c1_23 : index
                      %61 = arith.select %60, %arg4, %arg5 : index
                      %62 = ktdf.tiling.linearize_index [%37 : %10], [%59 : %c1] : index
                      %63 = arith.subi %59, %c0 : index
                      %64 = arith.divsi %63, %c1 : index
                      %65 = arith.subi %59, %c0 : index
                      %66 = arith.divsi %65, %c1 : index
                      %67 = ktdf.tiling.linearize_index [%41 : %11], [%61 : %c1] : index
                      %68 = arith.subi %61, %c0 : index
                      %69 = arith.divsi %68, %c1 : index
                      ktdf.data_transfer from %reinterpret_cast[%45, %62, %67 * 64] size [1, 1, 64] to %47[%64, %69, 0, 0, 0] size [1, 1, 1, 1, 64] {dataflow_scheduler.throttle = 64 : i64} : memref<8x256x4096xf16, strided<[1048576, 4096, 1], offset: ?>, "DDR">, memref<?x?x1x1x64xf16, "L1">
                      %70 = arith.subi %61, %c0 : index
                      %71 = arith.divsi %70, %c1 : index
                      %true = arith.constant true
                      %false = arith.constant false
                      %c1_24 = arith.constant 1 : index
                      %72 = arith.cmpi eq, %15, %c1_24 : index
                      %c2_25 = arith.constant 2 : index
                      %73 = arith.cmpi eq, %15, %c2_25 : index
                      %74 = arith.ori %72, %73 : i1
                      %c1_26 = arith.constant 1 : index
                      %75 = arith.cmpi eq, %16, %c1_26 : index
                      %c2_27 = arith.constant 2 : index
                      %76 = arith.cmpi eq, %16, %c2_27 : index
                      %77 = arith.ori %75, %76 : i1
                      %c1_28 = arith.constant 1 : index
                      %78 = arith.cmpi eq, %17, %c1_28 : index
                      %c2_29 = arith.constant 2 : index
                      %79 = arith.cmpi eq, %17, %c2_29 : index
                      %80 = arith.ori %78, %79 : i1
                      %c0_30 = arith.constant 0 : index
                      %81 = arith.cmpi eq, %52, %c0_30 : index
                      %c1_31 = arith.constant 1 : index
                      %82 = arith.cmpi eq, %52, %c1_31 : index
                      %83 = arith.ori %81, %82 : i1
                      %c0_32 = arith.constant 0 : index
                      %84 = arith.cmpi eq, %53, %c0_32 : index
                      %c1_33 = arith.constant 1 : index
                      %85 = arith.cmpi eq, %53, %c1_33 : index
                      %86 = arith.ori %84, %85 : i1
                      %87 = arith.ori %80, %77 : i1
                      %88 = arith.ori %87, %74 : i1
                      %c0_34 = arith.constant 0 : index
                      %c1_35 = arith.constant 1 : index
                      %89 = arith.cmpi eq, %arg5, %c0_34 : index
                      %90 = arith.ori %86, %89 : i1
                      %91 = arith.cmpi eq, %arg4, %c0_34 : index
                      %92 = arith.ori %83, %91 : i1
                      %93 = arith.andi %90, %92 : i1
                      %true_36 = arith.constant true
                      %94 = arith.xori %80, %true : i1
                      %95 = arith.muli %arg2, %42 : index
                      %96 = arith.addi %arg3, %95 : index
                      %97 = arith.muli %42, %29 : index
                      %98 = arith.select %94, %96, %arg3 : index
                      %99 = arith.select %94, %97, %42 : index
                      %100 = arith.xori %87, %true : i1
                      %101 = arith.muli %arg1, %99 : index
                      %102 = arith.addi %98, %101 : index
                      %103 = arith.muli %99, %25 : index
                      %104 = arith.select %100, %102, %98 : index
                      %105 = arith.select %100, %103, %99 : index
                      %106 = arith.xori %88, %true : i1
                      %107 = arith.muli %arg0, %105 : index
                      %108 = arith.addi %104, %107 : index
                      %109 = arith.muli %105, %21 : index
                      %110 = arith.select %106, %108, %104 : index
                      %111 = arith.select %106, %109, %105 : index
                      %c2_37 = arith.constant 2 : index
                      %112 = arith.cmpi ult, %110, %c2_37 : index
                      %113 = arith.andi %93, %112 : i1
                      scf.if %113 {
                        ktdf.data_transfer from %memspacecast_0[0, %62, %67 * 64] size [1, 1, 64] to %48[%66, %71, 0, 0, 0] size [1, 1, 1, 1, 64] {dataflow_scheduler.throttle = 64 : i64} : memref<1x256x4096xf16, "DDR">, memref<?x?x1x1x64xf16, "L1">
                      }
                      %114 = arith.subi %61, %c0 : index
                      %115 = arith.divsi %114, %c1 : index
                      %true_38 = arith.constant true
                      %false_39 = arith.constant false
                      %c2_40 = arith.constant 2 : index
                      %116 = arith.cmpi eq, %15, %c2_40 : index
                      %c0_41 = arith.constant 0 : index
                      %117 = arith.cmpi eq, %15, %c0_41 : index
                      %118 = arith.ori %116, %117 : i1
                      %c2_42 = arith.constant 2 : index
                      %119 = arith.cmpi eq, %16, %c2_42 : index
                      %c0_43 = arith.constant 0 : index
                      %120 = arith.cmpi eq, %16, %c0_43 : index
                      %121 = arith.ori %119, %120 : i1
                      %c2_44 = arith.constant 2 : index
                      %122 = arith.cmpi eq, %17, %c2_44 : index
                      %c0_45 = arith.constant 0 : index
                      %123 = arith.cmpi eq, %17, %c0_45 : index
                      %124 = arith.ori %122, %123 : i1
                      %c1_46 = arith.constant 1 : index
                      %125 = arith.cmpi eq, %52, %c1_46 : index
                      %c1_47 = arith.constant 1 : index
                      %126 = arith.cmpi eq, %53, %c1_47 : index
                      %true_48 = arith.constant true
                      %true_49 = arith.constant true
                      %true_50 = arith.constant true
                      %true_51 = arith.constant true
                      %c0_52 = arith.constant 0 : index
                      %c1_53 = arith.constant 1 : index
                      %127 = arith.cmpi eq, %arg5, %c0_52 : index
                      %128 = arith.ori %126, %127 : i1
                      %129 = arith.cmpi eq, %arg4, %c0_52 : index
                      %130 = arith.ori %125, %129 : i1
                      %131 = arith.andi %128, %130 : i1
                      %false_54 = arith.constant false
                      %false_55 = arith.constant false
                      %false_56 = arith.constant false
                      %false_57 = arith.constant false
                      %c2_58 = arith.constant 2 : index
                      %true_59 = arith.constant true
                      scf.if %131 {
                        ktdf.data_transfer from %reinterpret_cast_2[%45, 0, %67 * 64] size [1, 1, 64] to %49[%115, 0, 0, 0] size [1, 1, 1, 64] {dataflow_scheduler.throttle = 64 : i64} : memref<8x1x4096xf16, strided<[4096, 4096, 1], offset: ?>, "DDR">, memref<?x1x1x64xf16, "L1">
                      }
                    } {loop_type = #ktdf.loop_type<parallel_loop>}
                  } {loop_type = #ktdf.loop_type<parallel_loop>}
                } {applicable_units = ["MNILU"]}
                ktdf.stage depends_in(%51#0) depends_out(%51#1) {
                  ktdf.parallel (%arg4, %arg5) = (%c0) to (%43) step (%c1) distribute(num_instances = 2) {
                    %52 = ktdf.tiling.linearize_index [%37 : %10], [%arg4 : %c1] : index
                    %53 = arith.subi %arg4, %c0 : index
                    %54 = arith.divsi %53, %c1 : index
                    %55 = arith.subi %arg4, %c0 : index
                    %56 = arith.divsi %55, %c1 : index
                    %57 = arith.subi %arg4, %c0 : index
                    %58 = arith.divsi %57, %c1 : index
                    scf.for %arg6 = %c0 to %44 step %c1 {
                      %59 = ktdf.tiling.linearize_index [%41 : %11], [%arg6 : %c1] : index
                      %60 = arith.subi %arg6, %c0 : index
                      %61 = arith.divsi %60, %c1 : index
                      %62 = arith.subi %arg6, %c0 : index
                      %63 = arith.divsi %62, %c1 : index
                      %64 = arith.subi %arg6, %c0 : index
                      %65 = arith.divsi %64, %c1 : index
                      %66 = arith.subi %arg6, %c0 : index
                      %67 = arith.divsi %66, %c1 : index
                      ktdf.pipeline {
                        %68:6 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, !ktdf.token, !ktdf.token) {
                          %69:3 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
                          %70 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
                          %71 = ktdf.create_token : !ktdf.token
                          %72 = ktdf.create_token : !ktdf.token
                          ktdf.private_yield %69#0, %69#1, %69#2, %70, %71, %72 : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, !ktdf.token, !ktdf.token
                        }
                        ktdf.stage depends_in(none) depends_out(%68#4) {
                          ktdf.data_transfer from %47[%54, %61, 0, 0, 0] size [1, 1, 1, 1, 64] to %68#0 size [64] : memref<?x?x1x1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
                          ktdf.data_transfer from %48[%56, %63, 0, 0, 0] size [1, 1, 1, 1, 64] to %68#1 size [64] : memref<?x?x1x1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
                          ktdf.data_transfer from %49[%65, 0, 0, 0] size [1, 1, 1, 64] to %68#2 size [64] : memref<?x1x1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
                        } {applicable_units = ["L1LU"]}
                        ktdf.stage depends_in(%68#4) depends_out(%68#5) {
                          %69 = ktdf.read_from_fifo %68#0 : <"L1LU" -> "SFU", 64xf16> -> tensor<1x1x64xf16>
                          %70 = ktdf.read_from_fifo %68#1 : <"L1LU" -> "SFU", 64xf16> -> tensor<1x1x64xf16>
                          %71 = ktdf.read_from_fifo %68#2 : <"L1LU" -> "SFU", 64xf16> -> tensor<1x1x64xf16>
                          %72 = linalg.generic {indexing_maps = [#map, #map1, #map2, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%69, %70, %71 : tensor<1x1x64xf16>, tensor<1x1x64xf16>, tensor<1x1x64xf16>) outs(%7 : tensor<1x1x64xf16>) attrs =  {dataflow_scheduler.throttle = 64 : i64, ktdf_arch.maps_to = "SFU"} {
                          ^bb0(%in: f16, %in_20: f16, %in_21: f16, %out: f16):
                            %73 = arith.addf %in, %in_20 : f16
                            %74 = arith.addf %73, %in_21 : f16
                            linalg.yield %74 : f16
                          } -> tensor<1x1x64xf16>
                          ktdf.write_to_fifo %72, %68#3 : tensor<1x1x64xf16>, <"SFU" -> "L1SU", 64xf16>
                        } {applicable_units = ["SFU"]}
                        ktdf.stage depends_in(%68#5) depends_out(none) {
                          ktdf.data_transfer from %68#3 size [64] to %50[%58, %67, 0, 0, 0] size [1, 1, 1, 1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<?x?x1x1x64xf16, "L1">
                        } {applicable_units = ["L1SU"]}
                      }
                    } {loop_type = #ktdf.loop_type<parallel_loop>}
                    ktdf.parallel_yield
                  }
                } {applicable_units = ["L1LU", "SFU", "L1SU"]}
                ktdf.stage depends_in(%51#1) depends_out(none) {
                  %52 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
                  %53 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
                  %c0_20 = arith.constant 0 : index
                  %54 = arith.cmpi eq, %52, %c0_20 : index
                  %55 = arith.select %54, %43, %44 : index
                  %c0_21 = arith.constant 0 : index
                  %56 = arith.cmpi eq, %53, %c0_21 : index
                  %57 = arith.select %56, %43, %44 : index
                  scf.for %arg4 = %c0 to %55 step %c1 {
                    scf.for %arg5 = %c0 to %57 step %c1 {
                      %c0_22 = arith.constant 0 : index
                      %58 = arith.cmpi eq, %52, %c0_22 : index
                      %59 = arith.select %58, %arg4, %arg5 : index
                      %c1_23 = arith.constant 1 : index
                      %60 = arith.cmpi eq, %52, %c1_23 : index
                      %61 = arith.select %60, %arg4, %arg5 : index
                      %62 = ktdf.tiling.linearize_index [%37 : %10], [%59 : %c1] : index
                      %63 = arith.subi %59, %c0 : index
                      %64 = arith.divsi %63, %c1 : index
                      %65 = ktdf.tiling.linearize_index [%41 : %11], [%61 : %c1] : index
                      %66 = arith.subi %61, %c0 : index
                      %67 = arith.divsi %66, %c1 : index
                      ktdf.data_transfer from %50[%64, %67, 0, 0, 0] size [1, 1, 1, 1, 64] to %reinterpret_cast_4[%45, %62, %65 * 64] size [1, 1, 64] {dataflow_scheduler.throttle = 64 : i64} : memref<?x?x1x1x64xf16, "L1">, memref<8x256x4096xf16, strided<[1048576, 4096, 1], offset: ?>, "DDR">
                    } {loop_type = #ktdf.loop_type<parallel_loop>}
                  } {loop_type = #ktdf.loop_type<parallel_loop>}
                } {applicable_units = ["MNISU"]}
              }
            } {loop_type = #ktdf.loop_type<parallel_loop>}
          } {loop_type = #ktdf.loop_type<parallel_loop>}
        } {loop_type = #ktdf.loop_type<parallel_loop>}
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      memref.dealloc %alloc_10 : memref<?x?x1x1x64xf16, "L1">
      memref.dealloc %alloc_11 : memref<?x?x1x1x64xf16, "L1">
      memref.dealloc %alloc_8 : memref<?x1x1x64xf16, "L1">
      memref.dealloc %alloc_9 : memref<?x1x1x64xf16, "L1">
      memref.dealloc %alloc_6 : memref<?x?x1x1x64xf16, "L1">
      memref.dealloc %alloc_7 : memref<?x?x1x1x64xf16, "L1">
      memref.dealloc %alloc : memref<?x?x1x1x64xf16, "L1">
      memref.dealloc %alloc_5 : memref<?x?x1x1x64xf16, "L1">
      return
    }
  }
}


