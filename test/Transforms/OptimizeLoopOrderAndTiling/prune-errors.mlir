// RUN: dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="max-trip-count=2" -verify-diagnostics -o /dev/null

// Tile sizes whose values the restrictions all rule out. The error says how
// many each restriction ruled out, in the order the restrictions are asked.
// Loops may run at most 2 iterations.

// From 3 to 8, the multiples of 3 are 3 and 6, and neither divides 8.
func.func @none_divides() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  // expected-error @+1 {{auto-tuner: no tile size of the 8 iterations of the loop satisfies the restrictions: 'equal tile sizes' rules out 2 values}}
  %t = ktdf.tiling.reserve_size {divisibility = 3 : index, min_value = 3 : index} : index
  %n = arith.ceildivui %c8, %t : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
  }
  return
}

// -----

// Of the divisors 1, 2, 4 and 8 of 8, none gives at most 2 iterations both to
// the loop over the tiles (8 / T) and to the loop over one tile (T).
func.func @trip_count() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  // expected-error @+1 {{auto-tuner: no tile size of the 8 iterations of the loop satisfies the restrictions: 'equal tile sizes' rules out 4 values; 'loop trip count' rules out 4 values}}
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  %n = arith.ceildivui %c8, %t : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
    scf.for %j = %c0 to %s step %c1 {
    }
  }
  return
}
