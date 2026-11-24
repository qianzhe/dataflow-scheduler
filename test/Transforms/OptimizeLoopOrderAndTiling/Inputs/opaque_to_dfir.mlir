// The input to -optimize-loop-order-and-tiling for
// test/dataflow-scheduler-opt/opaque-to-dfir.mlir, captured with
// -mlir-print-ir-before=optimize-loop-order-and-tiling from the -ktir-to-dfir
// pipeline. One of its tile sizes tiles a loop of 6 iterations.

#map = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 11 >= 0, d1 >= 0, -d1 + 63 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set1 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 11 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
module {
  module {
    func.func @Exp_1(%arg0: index, %arg1: index) attributes {grid = [2]} {
      call @local_schedule_0(%arg0, %arg1) : (index, index) -> ()
      return
    }
    func.func private @local_schedule_0(index, index)
  }
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../Dialect/KTDFArch/sample_device.mlir")
  module @local_schedule_0 {
    func.func @local_schedule_0(%arg0: index, %arg1: index) attributes {grid = [2]} {
      %c24576 = arith.constant 24576 : index
      %c0 = arith.constant 0 : index
      %cst = arith.constant {ktdf_arch.maps_to = "SFU_REG"} 1.000000e+00 : f16
      %c6 = arith.constant 6 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %0 = ktdp.construct_memory_view %arg0, sizes: [12, 64, 64], strides: [4096, 64, 1] {coordinate_set = #set, memory_space = #ktdp.memory_space<global>} : memref<12x64x64xf16>
      %1 = ktdp.get_compute_tile_id : index
      %2 = ktdp.construct_memory_view %arg1, sizes: [1, 12, 64, 64], strides: [49152, 4096, 64, 1] {coordinate_set = #set1, memory_space = #ktdp.memory_space<global>} : memref<1x12x64x64xf16>
      %3 = arith.muli %1, %c24576 : index
      %memspacecast = memref.memory_space_cast %0 : memref<12x64x64xf16> to memref<12x64x64xf16, "DDR">
      %reinterpret_cast = memref.reinterpret_cast %memspacecast to offset: [%3], sizes: [6, 64, 64], strides: [4096, 64, 1] : memref<12x64x64xf16, "DDR"> to memref<6x64x64xf16, strided<[4096, 64, 1], offset: ?>, "DDR">
      %4 = tensor.empty() : tensor<1x1x1x64xf16>
      %5 = arith.muli %1, %c24576 : index
      %memspacecast_0 = memref.memory_space_cast %2 : memref<1x12x64x64xf16> to memref<1x12x64x64xf16, "DDR">
      %reinterpret_cast_1 = memref.reinterpret_cast %memspacecast_0 to offset: [%5], sizes: [1, 6, 64, 64], strides: [49152, 4096, 64, 1] : memref<1x12x64x64xf16, "DDR"> to memref<1x6x64x64xf16, strided<[49152, 4096, 64, 1], offset: ?>, "DDR">
      %alloc = memref.alloc() : memref<64xf16, "SFU_REG">
      ktdf.pipeline {
        ktdf.private {
        }
        ktdf.stage depends_in(none) depends_out(none) {
          linalg.fill ins(%cst : f16) outs(%alloc : memref<64xf16, "SFU_REG">)
        } {applicable_units = ["SFU"]}
      }
      %6 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %7 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %8 = arith.ceildivui %c6, %6 : index
      %alloc_2 = memref.alloc(%6, %7) : memref<?x?x1x1x64xf16, "L1">
      %alloc_3 = memref.alloc(%6, %7) : memref<?x?x1x1x64xf16, "L1">
      %alloc_4 = memref.alloc(%6, %7) : memref<?x?x1x1x1x64xf16, "L1">
      %alloc_5 = memref.alloc(%6, %7) : memref<?x?x1x1x1x64xf16, "L1">
      %9 = arith.ceildivui %c64, %7 : index
      %10 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
      %11 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
      %c0_6 = arith.constant 0 : index
      %12 = arith.cmpi eq, %10, %c0_6 : index
      %13 = arith.select %12, %8, %9 : index
      %c0_7 = arith.constant 0 : index
      %14 = arith.cmpi eq, %11, %c0_7 : index
      %15 = arith.select %14, %8, %9 : index
      scf.for %arg2 = %c0 to %13 step %c1 {
        scf.for %arg3 = %c0 to %15 step %c1 {
          %c0_8 = arith.constant 0 : index
          %16 = arith.cmpi eq, %10, %c0_8 : index
          %17 = arith.select %16, %arg2, %arg3 : index
          %c1_9 = arith.constant 1 : index
          %18 = arith.cmpi eq, %10, %c1_9 : index
          %19 = arith.select %18, %arg2, %arg3 : index
          %20 = ktdf.tiling.derive_size [%17 : %6], total_size = %c6 : index
          %21 = ktdf.tiling.derive_size [%19 : %7], total_size = %c64 : index
          %22 = ktdf.buffer_phase(%arg2, %arg3) {num_phases = 2 : i64} : index
          %23 = ktdf.select_memref %22[%alloc_2, %alloc_3] : memref<?x?x1x1x64xf16, "L1">
          %24 = ktdf.select_memref %22[%alloc_4, %alloc_5] : memref<?x?x1x1x1x64xf16, "L1">
          ktdf.pipeline modulo(size : 2) {
            %25:2 = ktdf.private -> (!ktdf.token, !ktdf.token) {
              %26 = ktdf.create_token : !ktdf.token
              %27 = ktdf.create_token : !ktdf.token
              ktdf.private_yield %26, %27 : !ktdf.token, !ktdf.token
            }
            ktdf.stage depends_in(none) depends_out(%25#0) {
              %26 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
              %27 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
              %c0_10 = arith.constant 0 : index
              %28 = arith.cmpi eq, %26, %c0_10 : index
              %29 = arith.select %28, %20, %21 : index
              %c0_11 = arith.constant 0 : index
              %30 = arith.cmpi eq, %27, %c0_11 : index
              %31 = arith.select %30, %20, %21 : index
              scf.for %arg4 = %c0 to %29 step %c1 {
                scf.for %arg5 = %c0 to %31 step %c1 {
                  %c0_12 = arith.constant 0 : index
                  %32 = arith.cmpi eq, %26, %c0_12 : index
                  %33 = arith.select %32, %arg4, %arg5 : index
                  %c1_13 = arith.constant 1 : index
                  %34 = arith.cmpi eq, %26, %c1_13 : index
                  %35 = arith.select %34, %arg4, %arg5 : index
                  %36 = ktdf.tiling.linearize_index [%17 : %6], [%33 : %c1] : index
                  %37 = arith.subi %33, %c0 : index
                  %38 = arith.divsi %37, %c1 : index
                  %39 = ktdf.tiling.linearize_index [%19 : %7], [%35 : %c1] : index
                  %40 = arith.subi %35, %c0 : index
                  %41 = arith.divsi %40, %c1 : index
                  ktdf.data_transfer from %reinterpret_cast[%36, %39, %c0 * 64] size [1, 1, 64] to %23[%38, %41, 0, 0, 0] size [1, 1, 1, 1, 64] {dataflow_scheduler.throttle = 64 : i64} : memref<6x64x64xf16, strided<[4096, 64, 1], offset: ?>, "DDR">, memref<?x?x1x1x64xf16, "L1">
                } {loop_type = #ktdf.loop_type<parallel_loop>}
              } {loop_type = #ktdf.loop_type<parallel_loop>}
            } {applicable_units = ["MNILU"]}
            ktdf.stage depends_in(%25#0) depends_out(%25#1) {
              ktdf.parallel (%arg4, %arg5) = (%c0) to (%20) step (%c1) distribute(num_instances = 2) {
                %26 = ktdf.tiling.linearize_index [%17 : %6], [%arg4 : %c1] : index
                %27 = arith.subi %arg4, %c0 : index
                %28 = arith.divsi %27, %c1 : index
                %29 = arith.subi %arg4, %c0 : index
                %30 = arith.divsi %29, %c1 : index
                scf.for %arg6 = %c0 to %21 step %c1 {
                  %31 = ktdf.tiling.linearize_index [%19 : %7], [%arg6 : %c1] : index
                  %32 = arith.subi %arg6, %c0 : index
                  %33 = arith.divsi %32, %c1 : index
                  %34 = arith.subi %arg6, %c0 : index
                  %35 = arith.divsi %34, %c1 : index
                  ktdf.pipeline {
                    %36:4 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, !ktdf.token, !ktdf.token) {
                      %37 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
                      %38 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>
                      %39 = ktdf.create_token : !ktdf.token
                      %40 = ktdf.create_token : !ktdf.token
                      ktdf.private_yield %37, %38, %39, %40 : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, !ktdf.token, !ktdf.token
                    }
                    ktdf.stage depends_in(none) depends_out(%36#2) {
                      ktdf.data_transfer from %23[%28, %33, 0, 0, 0] size [1, 1, 1, 1, 64] to %36#0 size [64] : memref<?x?x1x1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
                    } {applicable_units = ["L1LU"]}
                    ktdf.stage depends_in(%36#2) depends_out(%36#3) {
                      %37 = ktdf.read_from_fifo %36#0 : <"L1LU" -> "SFU", 64xf16> -> tensor<1x1x64xf16>
                      %alloca = memref.alloca() : memref<64xf16, "SFU_REG">
                      %alloca_10 = memref.alloca() : memref<64xf16, "SFU_REG">
                      %alloca_11 = memref.alloca() : memref<64xf16, "SFU_REG">
                      %38 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%37 : tensor<1x1x64xf16>) outs(%4 : tensor<1x1x1x64xf16>) attrs =  {dataflow_scheduler.throttle = 64 : i64, ktdf_arch.maps_to = "SFU"} {
                      ^bb0(%in: f16, %out: f16):
                        memref.store %in, %alloca[%c0] : memref<64xf16, "SFU_REG">
                        ktdf.opaque "fake_exp" {dataflow_scheduler.register_names = ["c0", "in0", "out0", "t0_0"], func_name = "fake_exp"}
                          ins(%alloc, %alloca: memref<64xf16, "SFU_REG">, memref<64xf16, "SFU_REG">)
                          outs(%alloca_10, %alloca_11: memref<64xf16, "SFU_REG">, memref<64xf16, "SFU_REG">)
                        %39 = memref.load %alloca_10[%c0] : memref<64xf16, "SFU_REG">
                        linalg.yield %39 : f16
                      } -> tensor<1x1x1x64xf16>
                      ktdf.write_to_fifo %38, %36#1 : tensor<1x1x1x64xf16>, <"SFU" -> "L1SU", 64xf16>
                    } {applicable_units = ["SFU"]}
                    ktdf.stage depends_in(%36#3) depends_out(none) {
                      ktdf.data_transfer from %36#1 size [64] to %24[%30, %35, 0, 0, 0, 0] size [1, 1, 1, 1, 1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<?x?x1x1x1x64xf16, "L1">
                    } {applicable_units = ["L1SU"]}
                  }
                } {loop_type = #ktdf.loop_type<parallel_loop>}
                ktdf.parallel_yield
              }
            } {applicable_units = ["L1LU", "SFU", "L1SU"]}
            ktdf.stage depends_in(%25#1) depends_out(none) {
              %26 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
              %27 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
              %c0_10 = arith.constant 0 : index
              %28 = arith.cmpi eq, %26, %c0_10 : index
              %29 = arith.select %28, %20, %21 : index
              %c0_11 = arith.constant 0 : index
              %30 = arith.cmpi eq, %27, %c0_11 : index
              %31 = arith.select %30, %20, %21 : index
              scf.for %arg4 = %c0 to %29 step %c1 {
                scf.for %arg5 = %c0 to %31 step %c1 {
                  %c0_12 = arith.constant 0 : index
                  %32 = arith.cmpi eq, %26, %c0_12 : index
                  %33 = arith.select %32, %arg4, %arg5 : index
                  %c1_13 = arith.constant 1 : index
                  %34 = arith.cmpi eq, %26, %c1_13 : index
                  %35 = arith.select %34, %arg4, %arg5 : index
                  %36 = ktdf.tiling.linearize_index [%17 : %6], [%33 : %c1] : index
                  %37 = arith.subi %33, %c0 : index
                  %38 = arith.divsi %37, %c1 : index
                  %39 = ktdf.tiling.linearize_index [%19 : %7], [%35 : %c1] : index
                  %40 = arith.subi %35, %c0 : index
                  %41 = arith.divsi %40, %c1 : index
                  ktdf.data_transfer from %24[%38, %41, 0, 0, 0, 0] size [1, 1, 1, 1, 1, 64] to %reinterpret_cast_1[%c0, %36, %39, %c0 * 64] size [1, 1, 1, 64] {dataflow_scheduler.throttle = 64 : i64} : memref<?x?x1x1x1x64xf16, "L1">, memref<1x6x64x64xf16, strided<[49152, 4096, 64, 1], offset: ?>, "DDR">
                } {loop_type = #ktdf.loop_type<parallel_loop>}
              } {loop_type = #ktdf.loop_type<parallel_loop>}
            } {applicable_units = ["MNISU"]}
          }
        } {loop_type = #ktdf.loop_type<parallel_loop>}
      } {loop_type = #ktdf.loop_type<parallel_loop>}
      memref.dealloc %alloc_4 : memref<?x?x1x1x1x64xf16, "L1">
      memref.dealloc %alloc_5 : memref<?x?x1x1x1x64xf16, "L1">
      memref.dealloc %alloc_2 : memref<?x?x1x1x64xf16, "L1">
      memref.dealloc %alloc_3 : memref<?x?x1x1x64xf16, "L1">
      return
    }
  }
}


