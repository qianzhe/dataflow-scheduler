// RUN: dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling -verify-diagnostics -o /dev/null
// RUN: not dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="cost-model=other" -o /dev/null 2>&1 | FileCheck %s --check-prefix=MODEL
// RUN: not dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=4,4" -o /dev/null 2>&1 | FileCheck %s --check-prefix=TARGET

// MODEL: error: auto-tuner: unknown cost-model 'other', expected 'dummy' or 'synthetic'
// TARGET: error: auto-tuner: the synthetic-target has 2 values, but the tuned programs have 1 symbols

// Every legal value of T is checked (the start point and the scan), and none
// fits in L1: the buffer needs T x 2 MiB of the 1 MiB. Memory is checked per
// candidate, not pruned, so this is found by the search. The start point,
// T = 1, is reported.
module {
  // expected-note @-1 {{in program <root>}}
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @no_legal_candidate() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
    %n = arith.ceildivui %c8, %t : index
    // expected-error @+1 {{auto-tuner: no legal candidate found; the start point does not satisfy the restriction 'buffers fit in memory': the buffers in "L1" need 2097152 bytes, but only 1048576 of its 1048576 bytes are free on entry to the program; this buffer is the first that does not fit}}
    %buffer = memref.alloc(%t) : memref<?x524288xf32, "L1">
    scf.for %i = %c0 to %n step %c1 {
      %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
    }
    return
  }
}
