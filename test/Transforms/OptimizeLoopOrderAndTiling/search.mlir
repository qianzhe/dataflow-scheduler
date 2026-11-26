// The greedy descent, traced in the debug log.
//
// The test-only synthetic cost model makes the cost of a candidate its
// distance from synthetic-target, given like assignment: one domain step per
// tile size, and one swap of two loops per pair the orders put the other way
// round. Every move of the descent changes it by 1, so the descent reaches the
// target unless a restriction is in the way.

// On dual_broadcast_add (tiles Tb, Ti, Tj of 8, 256 and 64, then the loop
// positions), the start point Ti = 1 leaves the parallel loop over the rows of
// a tile, which is split across 2 instances, 1 row, so the scan moves on to
// Ti = 2. The dummy cost model keeps that start point: it evaluates the start
// and its 7 legal neighbors (Ti = 1 is not) and finds none better.
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=DUMMY
// DUMMY:      search of program @local_schedule_0:
// DUMMY-NEXT:   start (scanned): tiles [1, 2, 1] orders {{\[}}[0, 1, 2], [0, 1], [0, 1]], cost -
// DUMMY-NEXT:   stop: no better neighbor
// DUMMY-NEXT:   result: tiles [1, 2, 1] orders {{\[}}[0, 1, 2], [0, 1], [0, 1]] after 8 evaluations

// The applied values are those of the start point.
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling -canonicalize | FileCheck %s --check-prefix=APPLIED
// APPLIED-NOT: ktdf.tiling.reserve_size
// APPLIED:     memref.alloc() : memref<2x1x1x1x64xf16, "L1">
// APPLIED-NOT: ktdf.tiling.reserve_size

// The descent reaches a legal target, tile sizes first, then the orders.
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=4,16,8,2,0,1,1,0,0,1" -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=TARGET
// TARGET:      start (scanned): tiles [1, 2, 1] orders {{\[}}[0, 1, 2], [0, 1], [0, 1]], cost 11
// TARGET-NEXT: move: tiles [2, 2, 1] orders {{\[}}[0, 1, 2], [0, 1], [0, 1]], cost 10
// TARGET:      move: tiles [4, 16, 8] orders {{\[}}[0, 1, 2], [0, 1], [0, 1]], cost 3
// TARGET-NEXT: move: tiles [4, 16, 8] orders {{\[}}[0, 2, 1], [0, 1], [0, 1]], cost 2
// TARGET-NEXT: move: tiles [4, 16, 8] orders {{\[}}[2, 0, 1], [0, 1], [0, 1]], cost 1
// TARGET-NEXT: move: tiles [4, 16, 8] orders {{\[}}[2, 0, 1], [1, 0], [0, 1]], cost 0
// TARGET-NEXT: stop: no better neighbor
// TARGET-NEXT: result: tiles [4, 16, 8] orders {{\[}}[2, 0, 1], [1, 0], [0, 1]]

// A target whose buffers do not fit in L1: the double-buffered footprint is
// 256 B * Tj * (3 * Ti + 1). The descent takes Ti to 256 first, then Tj as far
// as 4, and stops there, because Tj = 8 would need 1.5 MiB.
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=1,256,64,0,1,2,0,1,0,1" -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=MEMORY
// MEMORY:      move: tiles [1, 256, 1]
// MEMORY:      move: tiles [1, 256, 4] orders {{\[}}[0, 1, 2], [0, 1], [0, 1]], cost 4
// MEMORY-NEXT: stop: no better neighbor

// With at most 255 iterations per loop as well, Ti stops at 128, which leaves
// room for Tj = 8.
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=1,256,64,0,1,2,0,1,0,1 max-trip-count=255" -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=TRIP
// TRIP:      move: tiles [1, 128, 8] orders {{\[}}[0, 1, 2], [0, 1], [0, 1]], cost 4
// TRIP-NEXT: stop: no better neighbor

// The scan for a legal start point counts against max-evaluations too: with 1,
// only the start point is checked.
// RUN: not dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="max-evaluations=1" -o /dev/null 2>&1 | FileCheck %s --check-prefix=SCAN
// SCAN: dual_broadcast_add.mlir:254:{{.*}}: error: auto-tuner: no legal candidate found; the start point does not satisfy the restriction 'parallel loop divides evenly': the upper bound 1 of this parallel loop is not a multiple of its 2 instances
// SCAN: note: in program @local_schedule_0

// Two tile sizes of 8 iterations each, both with the target 4, in this file.
// Moving either is as good, and the first in IR order is taken. Candidates
// seen before are not evaluated again: 1 + 2 + 2 + 2 + 2 + 3 evaluations.
// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=4,4" -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIES
// TIES:      start: tiles [1, 1] orders [], cost 4
// TIES-NEXT: move: tiles [2, 1] orders [], cost 3
// TIES-NEXT: move: tiles [4, 1] orders [], cost 2
// TIES-NEXT: move: tiles [4, 2] orders [], cost 1
// TIES-NEXT: move: tiles [4, 4] orders [], cost 0
// TIES-NEXT: stop: no better neighbor
// TIES-NEXT: result: tiles [4, 4] orders [] after 12 evaluations

// The budget: with 3 evaluations, the start point and the first two
// neighbors are evaluated; the search moves to the better of them, the first
// of two that are as good, and stops.
// RUN: dataflow-scheduler-opt %s -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=4,4 max-evaluations=3" -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET
// BUDGET:      start: tiles [1, 1] orders [], cost 4
// BUDGET-NEXT: move: tiles [2, 1] orders [], cost 3
// BUDGET-NEXT: stop: evaluation budget spent
// BUDGET-NEXT: result: tiles [2, 1] orders [] after 3 evaluations

func.func @two_tiles() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  %u = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  %n = arith.ceildivui %c8, %t : index
  %m = arith.ceildivui %c8, %u : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
    scf.for %j = %c0 to %m step %c1 {
      %r = ktdf.tiling.derive_size [%j : %u], total_size = %c8 : index
    }
  }
  return
}
