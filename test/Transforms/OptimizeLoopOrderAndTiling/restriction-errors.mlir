// RUN: dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="assignment=4 max-trip-count=100" -verify-diagnostics -o /dev/null

// Assignments that do not satisfy a restriction, and values a restriction
// needs that the auto-tuner cannot evaluate. Each case has one tile size, which
// is given the value 4, and loops may run at most 100 iterations.

// The tile loop runs 1024 / 4 = 256 iterations. The loop over one tile runs 4.
// The trip count depends on the tile size alone, so 4 is pruned, and the error
// says why. (A trip count that needs other symbols too is checked per
// candidate: see assignment.mlir.)
module {
  module @trip_count {
    func.func @trip_count() {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      // expected-error @+1 {{auto-tuner: the assignment gives the tile size 4, which the restriction 'loop trip count' rules out: a loop would run 256 iterations, more than the limit of 100}}
      %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %n = arith.ceildivui %c1024, %t : index
      scf.for %i = %c0 to %n step %c1 {
        %s = ktdf.tiling.derive_size [%i : %t], total_size = %c1024 : index
        scf.for %j = %c0 to %s step %c1 {
        }
      }
      return
    }
  }
}

// -----

// Two buffers of 4 x 65536 x 4 bytes = 1 MiB each, in an L1 of 1 MiB: the
// second does not fit.
module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  module @memory {
    // expected-note @-1 {{in program @memory}}
    func.func @memory() {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %n = arith.ceildivui %c8, %t : index
      %a = memref.alloc(%t) : memref<?x65536xf32, "L1">
      // expected-error @+1 {{auto-tuner: the assignment does not satisfy the restriction 'buffers fit in memory': the buffers in "L1" need 2097152 bytes, but only 1048576 of its 1048576 bytes are free on entry to the program; this buffer is the first that does not fit}}
      %b = memref.alloc(%t) : memref<?x65536xf32, "L1">
      scf.for %i = %c0 to %n step %c1 {
        %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
      }
      return
    }
  }
}

// -----

// A loop bound built from an op the evaluator does not support.
func.func @unsupported_bound() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  %n = arith.ceildivui %c8, %t : index
  // expected-note @+1 {{the unsupported op}}
  %m = arith.maxui %n, %c1 : index
  // expected-error @+1 {{auto-tuner: cannot evaluate the trip count of the loop: 'arith.maxui' is not supported}}
  scf.for %i = %c0 to %m step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
  }
  return
}

// -----

// A loop bound that depends on an induction variable other than through
// ktdf.tiling.derive_size.
func.func @bound_depends_on_iv() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  %n = arith.ceildivui %c8, %t : index
  // expected-note @+1 {{the block argument}}
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
    %b = arith.addi %i, %t : index
    // expected-error @+1 {{auto-tuner: cannot evaluate the trip count of the loop: it depends on a block argument}}
    scf.for %j = %c0 to %b step %c1 {
    }
  }
  return
}

// -----

// A buffer size built from an op the evaluator does not support.
module {
  ktdf_arch.device @sample_device attributes {} import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @unsupported_size() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c8 = arith.constant 8 : index
    %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
    %n = arith.ceildivui %c8, %t : index
    // expected-note @+1 {{the unsupported op}}
    %size = arith.remui %t, %c3 : index
    // expected-error @+1 {{auto-tuner: cannot evaluate the size of the buffer: 'arith.remui' is not supported}}
    %a = memref.alloc(%size) : memref<?xf32, "L1">
    scf.for %i = %c0 to %n step %c1 {
      %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
    }
    return
  }
}
