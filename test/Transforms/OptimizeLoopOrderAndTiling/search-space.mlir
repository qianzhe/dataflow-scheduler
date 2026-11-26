// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=DBA
// RUN: dataflow-scheduler-opt %S/Inputs/opaque_to_dfir.mlir -optimize-loop-order-and-tiling -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPAQUE
// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=SMALL

// The search space of the input of the pass in the -ktir-to-dfir pipeline,
// after pruning. A tile size takes the values its reserve_size allows up to
// the extent; the restrictions then prune those that leave a partial last
// tile, and those that do not split the parallel loop over the rows of a tile
// evenly across its 2 instances. Long lists are elided. The loop positions are
// grouped into the sets they order: the outer tile loops, and the loops of the
// load and store stages.

// DBA:      search space of program @local_schedule_0:
// DBA-NEXT:   tile 0: extent 8, min_value 1, divisibility 1, values [1, 2, 4, 8]; pruned by 'equal tile sizes': [3, 5, 6, 7]
// DBA-NEXT:   tile 1: extent 256, min_value 1, divisibility 1, values [2, 4, 8, 16, 32, 64, 128, 256]; pruned by 'equal tile sizes': [3, 5, 6, 7, 9, 10, 11, 12, ... 247 values]; pruned by 'parallel loop divides evenly': [1]
// DBA-NEXT:   tile 2: extent 64, min_value 1, divisibility 1, values [1, 2, 4, 8, 16, 32, 64]; pruned by 'equal tile sizes': [3, 5, 6, 7, 9, 10, 11, 12, ... 57 values]
// DBA-NEXT:   order 0: 3 loops
// DBA-NEXT:   order 1: 2 loops
// DBA-NEXT:   order 2: 2 loops
// DBA-NEXT:   points: 224 tile sizes x 24 loop orders
// DBA-NOT:  search space of program

// OPAQUE:      search space of program @local_schedule_0:
// OPAQUE-NEXT:   tile 0: extent 6, min_value 1, divisibility 1, values [2, 6]; pruned by 'equal tile sizes': [4, 5]; pruned by 'parallel loop divides evenly': [1, 3]
// OPAQUE-NEXT:   tile 1: extent 64, min_value 1, divisibility 1, values [1, 2, 4, 8, 16, 32, 64]; pruned by 'equal tile sizes': [3, 5, 6, 7, 9, 10, 11, 12, ... 57 values]
// OPAQUE-NEXT:   order 0: 2 loops
// OPAQUE-NEXT:   order 1: 2 loops
// OPAQUE-NEXT:   order 2: 2 loops
// OPAQUE-NEXT:   points: 14 tile sizes x 8 loop orders
// OPAQUE-NOT:  search space of program

// A tile size takes the values from its min_value to 12 that are multiples of
// its divisibility, and of those, the divisors of 12. Two sets of loop positions in one block are
// told apart by depth 0 starting a set. The nested module is a program of its
// own, and a program without symbols is not printed.

// SMALL:      search space of program <root>:
// SMALL-NEXT:   tile 0: extent 12, min_value 2, divisibility 2, values [2, 4, 6, 12]; pruned by 'equal tile sizes': [8, 10]
// SMALL-NEXT:   order 0: 3 loops
// SMALL-NEXT:   order 1: 2 loops
// SMALL-NEXT:   points: 4 tile sizes x 12 loop orders
// SMALL:      search space of program @nested:
// SMALL-NEXT:   tile 0: extent 5, min_value 1, divisibility 1, values [1, 5]; pruned by 'equal tile sizes': [2, 3, 4]
// SMALL-NEXT:   points: 2 tile sizes x 1 loop orders
// SMALL-NOT:  search space of program

func.func @small() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c12 = arith.constant 12 : index
  %t = ktdf.tiling.reserve_size {divisibility = 2 : index, min_value = 2 : index} : index
  %n = arith.ceildivui %c12, %t : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c12 : index
  }
  %p0 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
  %p1 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
  %p2 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 2 : index} : index
  %q0 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
  %q1 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
  return
}

module @nested {
  func.func @tiled() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
    %n = arith.ceildivui %c5, %t : index
    scf.for %i = %c0 to %n step %c1 {
      %s = ktdf.tiling.derive_size [%i : %t], total_size = %c5 : index
    }
    return
  }
}

module @no_symbols {
}
