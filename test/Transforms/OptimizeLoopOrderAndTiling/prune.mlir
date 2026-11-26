// Pruning removes from a tile size's values those a restriction rules out on
// its own, before the search. Two programs, traced in the debug log:
//
// - @gap tiles 12 iterations, and splits each tile across 3 instances in a
//   parallel loop, so the tile size has to be a multiple of 3 (R7). Of the
//   divisors 1, 2, 3, 4, 6 and 12 of 12, pruning keeps 3, 6 and 12.
// - @intra tiles 16 iterations. With a limit of 4 iterations per loop (R5),
//   the loop over the tiles (16 / T) and the loop over one tile (T) both
//   depend on the tile size alone, so only T = 4 is left.

// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPACE
// SPACE:      search space of program @gap:
// SPACE-NEXT:   tile 0: extent 12, min_value 1, divisibility 1, values [3, 6, 12]; pruned by 'equal tile sizes': [5, 7, 8, 9, 10, 11]; pruned by 'parallel loop divides evenly': [1, 2, 4]
// SPACE:      search space of program @intra:
// SPACE-NEXT:   tile 0: extent 16, min_value 1, divisibility 1, values [1, 2, 4, 8, 16]; pruned by 'equal tile sizes': [3, 5, 6, 7, 9, 10, 11, 12, ... 11 values]

// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling="max-trip-count=4" -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=LIMIT
// LIMIT:      search space of program @gap:
// LIMIT-NEXT:   tile 0: extent 12, min_value 1, divisibility 1, values [3, 6, 12]; pruned by 'equal tile sizes': [5, 7, 8, 9, 10, 11]; pruned by 'loop trip count': [1, 2]; pruned by 'parallel loop divides evenly': [4]
// LIMIT:      search space of program @intra:
// LIMIT-NEXT:   tile 0: extent 16, min_value 1, divisibility 1, values [4]; pruned by 'equal tile sizes': [3, 5, 6, 7, 9, 10, 11, 12, ... 11 values]; pruned by 'loop trip count': [1, 2, 8, 16]

// The descent in @gap steps from 3 over the pruned 4 to 6, and on to the
// target 12. Were 4 left in the domain and only checked, the step from 3 to 4
// would be illegal and the descent would stop at 3.
// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=12,1" -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=GAP
// GAP:      search of program @gap:
// GAP-NEXT:   start: tiles [3] orders [], cost 2
// GAP-NEXT:   move: tiles [6] orders [], cost 1
// GAP-NEXT:   move: tiles [12] orders [], cost 0
// GAP-NEXT:   stop: no better neighbor

// The values applied are those found.
// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=12,1" | FileCheck %s --check-prefix=APPLIED
// APPLIED-LABEL: func.func @gap
// APPLIED-NOT:     ktdf.tiling.reserve_size
// APPLIED:         %[[N:.+]] = arith.constant 12 : index
// APPLIED-NEXT:    %[[T:.+]] = arith.constant 12 : index
// APPLIED-NEXT:    arith.ceildivui %[[N]], %[[T]] : index
// APPLIED:         ktdf.tiling.derive_size [%{{.+}} : %[[T]]]

module {
  module @gap {
    func.func @gap() {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c12 = arith.constant 12 : index
      %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %n = arith.ceildivui %c12, %t : index
      scf.for %i = %c0 to %n step %c1 {
        %s = ktdf.tiling.derive_size [%i : %t], total_size = %c12 : index
        ktdf.parallel (%j, %instance) = (%c0) to (%s) step (%c1) distribute(num_instances = 3) {
          ktdf.parallel_yield
        }
      }
      return
    }
  }
  module @intra {
    func.func @intra() {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
      %n = arith.ceildivui %c16, %t : index
      scf.for %i = %c0 to %n step %c1 {
        %s = ktdf.tiling.derive_size [%i : %t], total_size = %c16 : index
        scf.for %j = %c0 to %s step %c1 {
        }
      }
      return
    }
  }
}
