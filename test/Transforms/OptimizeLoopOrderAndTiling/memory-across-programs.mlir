// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling="assignment=4,4" -verify-diagnostics -o /dev/null

// R6 checks a program against the memory left free on entry to it, as
// AddressAssignment will allocate it. The programs run in order. Nothing is
// kept in L1 from one program to the next, so each program has all of L1.
// Global memory (DDR, 1 GiB) is how programs hand on their results, so what
// earlier programs allocated there is still live.

module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")

  // Tuned: with T = 4, 1 MiB of L1 and 768 MiB of DDR.
  module @first {
    func.func @first() {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %n = arith.ceildivui %c8, %t : index
      %l1 = memref.alloc(%t) : memref<?x65536xf32, "L1">
      %ddr = memref.alloc(%t) : memref<?x50331648xf32, "DDR">
      scf.for %i = %c0 to %n step %c1 {
        %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
      }
      return
    }
  }

  // Not tuned (it has no symbols): 128 MiB more of DDR.
  module @untuned {
    func.func @untuned() {
      %ddr = memref.alloc() : memref<33554432xf32, "DDR">
      return
    }
  }

  // Tuned: with T = 4, 1 MiB of L1, which fits because L1 starts over, and
  // 512 MiB of DDR, which does not, because only 128 MiB are left.
  module @last {
    // expected-note @-1 {{in program @last}}
    func.func @last() {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %n = arith.ceildivui %c8, %t : index
      %l1 = memref.alloc(%t) : memref<?x65536xf32, "L1">
      // expected-error @+1 {{auto-tuner: the assignment does not satisfy the restriction 'buffers fit in memory': the buffers in "DDR" need 536870912 bytes, but only 134217728 of its 1073741824 bytes are free on entry to the program; this buffer is the first that does not fit}}
      %ddr = memref.alloc(%t) : memref<?x33554432xf32, "DDR">
      scf.for %i = %c0 to %n step %c1 {
        %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
      }
      return
    }
  }
}
