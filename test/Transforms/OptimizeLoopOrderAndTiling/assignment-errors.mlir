// RUN: dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="assignment=4,1,1" -verify-diagnostics -o /dev/null

// Assignments that do not fit the search space. Each case is given the values
// 4, 1 and 1.

// The values of a set's loop positions have to be a permutation.
func.func @not_a_permutation() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  %n = arith.ceildivui %c8, %t : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
  }
  // expected-error @+1 {{auto-tuner: the assignment gives the loop positions of this set the values [1, 1], which are not a permutation of 0..1}}
  %p0 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
  %p1 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
  return
}

// -----

// A tile size has to divide the extent, so 4 is not legal for 6 iterations.
func.func @tile_not_in_domain() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  // expected-error @+1 {{auto-tuner: the assignment gives the tile size 4, which is not one of its legal values [1, 2, 3, 6]}}
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  %n = arith.ceildivui %c6, %t : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c6 : index
  }
  %p0 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
  %p1 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
  return
}

// -----

// One value per symbol. The symbols of a program the auto-tuner skips, here
// one tiled by the fallback tiling, are not counted.
// expected-error @+1 {{auto-tuner: the assignment has 3 values, but the tuned programs have 1 symbols}}
module {
  func.func @too_many_values() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
    %n = arith.ceildivui %c8, %t : index
    scf.for %i = %c0 to %n step %c1 {
      %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
    }
    return
  }
  module @fallback {
    func.func @fallback() {
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %u = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      scf.for %i = %c0 to %c8 step %t {
      }
      return
    }
  }
}
