// RUN: dataflow-scheduler-opt %s -symbolize-loop-order-and-data-transfer -o %t > /dev/null
// RUN: FileCheck %s --input-file=%t
// The pass prints debug output to stdout, so the IR is checked from the -o file.

ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../Dialect/KTDFArch/sample_device.mlir")

// The load of %b depends only on %j, so it is redundant across %i and is put
// under a guard built from the loop-position symbols. The load of %a and the
// store of %z depend on both loops and stay unguarded. The L1 buffers come from
// ktdf.private, and the memory spaces are the device's memory kinds.
// CHECK-LABEL: func.func @reuse_across_i(
// CHECK-SAME:      %[[A:[a-zA-Z0-9_]+]]: memref<8x4x64xf16, "DDR">, %[[B:[a-zA-Z0-9_]+]]: memref<4x64xf16, "DDR">, %[[Z:[a-zA-Z0-9_]+]]: memref<8x4x64xf16, "DDR">
// CHECK:         %[[BUFS:.+]]:3 = ktdf.private
// CHECK:         ktdf.stage
// CHECK:           %[[P0:.+]] = ktdf.tiling.reserve_size {{.*}}scheduler.loop_order_depth = 0
// CHECK:           %[[P1:.+]] = ktdf.tiling.reserve_size {{.*}}scheduler.loop_order_depth = 1
// CHECK:           scf.for %[[IV0:.+]] = {{.*}} {
// CHECK-NEXT:        scf.for %[[IV1:.+]] = {{.*}} {
// CHECK-NOT:           scf.if
// CHECK:               ktdf.data_transfer from %[[A]]{{.*}} to %[[BUFS]]#0
// CHECK-DAG:           %[[J_AT_0:.+]] = arith.cmpi eq, %[[P0]], %c1
// CHECK-DAG:           %[[J_AT_1:.+]] = arith.cmpi eq, %[[P1]], %c1
// CHECK-DAG:           %[[FIRST1:.+]] = arith.cmpi eq, %[[IV1]], %c0
// CHECK-DAG:           %[[FIRST0:.+]] = arith.cmpi eq, %[[IV0]], %c0
// CHECK-DAG:           %[[OK1:.+]] = arith.ori %[[J_AT_1]], %[[FIRST1]]
// CHECK-DAG:           %[[OK0:.+]] = arith.ori %[[J_AT_0]], %[[FIRST0]]
// CHECK:               %[[COND:.+]] = arith.andi %[[OK1]], %[[OK0]]
// CHECK-NEXT:          scf.if %[[COND]] {
// CHECK-NEXT:            ktdf.data_transfer from %[[B]]{{.*}} to %[[BUFS]]#1
// CHECK-NEXT:          }
// CHECK:         ktdf.stage
// CHECK-NOT:       scf.if
// CHECK:           ktdf.data_transfer from %[[BUFS]]#0{{.*}} to %[[Z]]
// CHECK:         return
func.func @reuse_across_i(%a: memref<8x4x64xf16, "DDR">, %b: memref<4x64xf16, "DDR">,
                          %z: memref<8x4x64xf16, "DDR">) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  ktdf.pipeline {
    %bufA, %bufB, %t0 = ktdf.private -> (memref<8x4x64xf16, "L1">, memref<4x64xf16, "L1">, !ktdf.token) {
      %0 = memref.alloc() : memref<8x4x64xf16, "L1">
      %1 = memref.alloc() : memref<4x64xf16, "L1">
      %2 = ktdf.create_token : !ktdf.token
      ktdf.private_yield %0, %1, %2 : memref<8x4x64xf16, "L1">, memref<4x64xf16, "L1">, !ktdf.token
    }
    ktdf.stage depends_in(none) depends_out(%t0) {
      scf.for %i = %c0 to %c8 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          ktdf.data_transfer from %a[%i, %j, %c0] size [1, 1, 64] to %bufA[%i, %j, %c0] size [1, 1, 64] : memref<8x4x64xf16, "DDR">, memref<8x4x64xf16, "L1">
          ktdf.data_transfer from %b[%j, %c0] size [1, 64] to %bufB[%j, %c0] size [1, 64] : memref<4x64xf16, "DDR">, memref<4x64xf16, "L1">
        }
      }
    }
    ktdf.stage depends_in(%t0) depends_out(none) {
      scf.for %i = %c0 to %c8 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          ktdf.data_transfer from %bufA[%i, %j, %c0] size [1, 1, 64] to %z[%i, %j, %c0] size [1, 1, 64] : memref<8x4x64xf16, "L1">, memref<8x4x64xf16, "DDR">
        }
      }
    }
  }
  return
}

// Same, with frontend memory spaces, which the device maps to its memory kinds.
// CHECK-LABEL: func.func @frontend_memory_spaces(
// CHECK:         ktdf.data_transfer from %arg0
// CHECK:         scf.if
// CHECK-NEXT:      ktdf.data_transfer from %arg1
// CHECK-NOT:     scf.if
// CHECK:         return
func.func @frontend_memory_spaces(%a: memref<8x4x64xf16, #ktdp.memory_space<global>>, %b: memref<4x64xf16, #ktdp.memory_space<global>>,
                          %z: memref<8x4x64xf16, #ktdp.memory_space<global>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  ktdf.pipeline {
    %bufA, %bufB, %t0 = ktdf.private -> (memref<8x4x64xf16, #ktdp.memory_space<ct_local>>, memref<4x64xf16, #ktdp.memory_space<ct_local>>, !ktdf.token) {
      %0 = memref.alloc() : memref<8x4x64xf16, #ktdp.memory_space<ct_local>>
      %1 = memref.alloc() : memref<4x64xf16, #ktdp.memory_space<ct_local>>
      %2 = ktdf.create_token : !ktdf.token
      ktdf.private_yield %0, %1, %2 : memref<8x4x64xf16, #ktdp.memory_space<ct_local>>, memref<4x64xf16, #ktdp.memory_space<ct_local>>, !ktdf.token
    }
    ktdf.stage depends_in(none) depends_out(%t0) {
      scf.for %i = %c0 to %c8 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          ktdf.data_transfer from %a[%i, %j, %c0] size [1, 1, 64] to %bufA[%i, %j, %c0] size [1, 1, 64] : memref<8x4x64xf16, #ktdp.memory_space<global>>, memref<8x4x64xf16, #ktdp.memory_space<ct_local>>
          ktdf.data_transfer from %b[%j, %c0] size [1, 64] to %bufB[%j, %c0] size [1, 64] : memref<4x64xf16, #ktdp.memory_space<global>>, memref<4x64xf16, #ktdp.memory_space<ct_local>>
        }
      }
    }
    ktdf.stage depends_in(%t0) depends_out(none) {
      scf.for %i = %c0 to %c8 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          ktdf.data_transfer from %bufA[%i, %j, %c0] size [1, 1, 64] to %z[%i, %j, %c0] size [1, 1, 64] : memref<8x4x64xf16, #ktdp.memory_space<ct_local>>, memref<8x4x64xf16, #ktdp.memory_space<global>>
        }
      }
    }
  }
  return
}
