// RUN: dataflow-scheduler-opt -verify-multicast-preserved -canonicalize %s | FileCheck %s --check-prefix=KEPT
// RUN: not dataflow-scheduler-opt -verify-multicast-preserved -symbol-dce %s 2>&1 | FileCheck %s --check-prefix=DROPPED

// -verify-multicast-preserved fails when a pass leaves a function with fewer
// multicast-carrying transfers than it found, or removes such a function.

// KEPT: func.func private @unused
// KEPT:   ktdf.data_transfer {{.*}} multicast_info = [%{{.*}}]

// DROPPED: error: pass 'symbol-dce' dropped multicast_info: function @unused (removed by the pass) had 1 multicast transfer(s) before it and 0 after it
// DROPPED: LLVM ERROR: -verify-multicast-preserved failed

module {
  func.func private @unused(%src: memref<64xf16, "DDR">, %dst: memref<64xf16, "L1">) {
    %ct = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
    %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
    ktdf.data_transfer from %src[0] size [64] to %dst[0] size [64] multicast_info = [%mc] : memref<64xf16, "DDR">, memref<64xf16, "L1">
    return
  }
}
