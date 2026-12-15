// RUN: dataflow-scheduler-opt -multicast-creation %s | FileCheck %s

// A fill of an indirect address buffer is not multicast, even when every tile
// reads the same global data: the buffer belongs to the unit that fills it,
// and indirect-addr-buf-fill-legalization reroutes the fill through staging
// stages of its own. The same data loaded into L1 is multicast.
// (Input: IndirectAddrBufFillLegalization/synthesize_staging_stage.mlir, on a
// grid of two tiles, plus the L1 load.)

// CHECK-LABEL: func.func @iab_fill
// CHECK:         ktdf.data_transfer from %{{.*}} to %{{.*}} size [32] :
// CHECK-SAME:      "IAB">
// CHECK:         %[[CT:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0], [1]]>
// CHECK:         %[[MC:.*]] = ktdf.construct_multicast_group<consumers = %[[CT]]>
// CHECK:         ktdf.data_transfer from %{{.*}} to %{{.*}} size [32] multicast_info = [%[[MC]]] :
// CHECK-SAME:      "L1">

#set = affine_set<(d0) : (d0 >= 0, -d0 + 31 >= 0)>
module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @iab_fill() attributes {grid = [2 : index]} {
    %c0 = arith.constant 0 : index
    %c999 = arith.constant 999 : index
    %addr_buf_mv = ktdp.construct_memory_view %c999, sizes: [32], strides: [1]
        {coordinate_set = #set, memory_space = #ktdp.memory_space<global>}
        : memref<32xindex, #ktdp.memory_space<global>>
    %addr_buf_msc = memref.memory_space_cast %addr_buf_mv
        : memref<32xindex, #ktdp.memory_space<global>> to memref<32xindex, "DDR">
    %addr_buf_rc = memref.reinterpret_cast %addr_buf_msc
        to offset: [0], sizes: [32], strides: [1]
        : memref<32xindex, "DDR">
          to memref<32xindex, strided<[1], offset: ?>, "DDR">
    %iab = memref.alloc() : memref<32xindex, "IAB">
    %iab_rc = memref.reinterpret_cast %iab
        to offset: [0], sizes: [32], strides: [1]
        : memref<32xindex, "IAB">
          to memref<32xindex, strided<[1], offset: ?>, "IAB">
    %l1 = memref.alloc() : memref<32xindex, "L1">
    ktdf.pipeline {
      %prv:2 = ktdf.private -> (!ktdf.token, !ktdf.token) {
        %tok0 = ktdf.create_token : !ktdf.token
        %tok1 = ktdf.create_token : !ktdf.token
        ktdf.private_yield %tok0, %tok1 : !ktdf.token, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%prv#0) {
        ktdf.data_transfer
            from %addr_buf_rc[%c0] size [32]
            to   %iab_rc[%c0]      size [32]
            : memref<32xindex, strided<[1], offset: ?>, "DDR">,
              memref<32xindex, strided<[1], offset: ?>, "IAB">
      } {applicable_units = ["MNISU"]}
      ktdf.stage depends_in(%prv#0) depends_out(%prv#1) {
        ktdf.data_transfer
            from %addr_buf_rc[%c0] size [32]
            to   %l1[%c0]          size [32]
            : memref<32xindex, strided<[1], offset: ?>, "DDR">,
              memref<32xindex, "L1">
      } {applicable_units = ["MNILU"]}
    }
    return
  }
}
