// The values given by the assignment option, on the input of the pass in the
// -ktir-to-dfir pipeline for dual_broadcast_add. Its symbols, in pre-order, are
// the tile sizes Tb, Ti and Tj of the extents 8, 256 and 64, the three
// positions of the outer loops, and the two positions of the load stage and of
// the store stage.

// A legal assignment is applied: Tb = 2, Ti = 4, Tj = 8, the outer loops in the
// order i, j, b (position d holds the original loop placed at depth d) and the
// load stage swapped.
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="assignment=2,4,8,1,2,0,1,0,0,1" -canonicalize | FileCheck %s --check-prefix=LEGAL
// LEGAL-LABEL: func.func @local_schedule_0
// LEGAL-NOT:     ktdf.tiling.reserve_size
// LEGAL-DAG:     %[[C4:.*]] = arith.constant 4 : index
// LEGAL-DAG:     %[[C8:.*]] = arith.constant 8 : index
// LEGAL-DAG:     %[[C64:.*]] = arith.constant 64 : index
// LEGAL-COUNT-4: memref.alloc() : memref<4x8x1x1x64xf16, "L1">
// LEGAL-COUNT-2: memref.alloc() : memref<8x1x1x64xf16, "L1">
// LEGAL-COUNT-2: memref.alloc() : memref<4x8x1x1x64xf16, "L1">
// The outer loops iterate over the tiles of i (256 / 4), then j (64 / 8), then
// b (8 / 2).
// LEGAL:         scf.for %{{.*}} = %{{.*}} to %[[C64]]
// LEGAL-NEXT:      scf.for %{{.*}} = %{{.*}} to %[[C8]]
// LEGAL-NEXT:        scf.for %{{.*}} = %{{.*}} to %[[C4]]
// LEGAL-NOT:     ktdf.tiling.reserve_size

// The double-buffered L1 footprint is 256 B * Tj * (3 * Ti + 1). With Tj = 64
// it fits up to Ti = 16 (802816 bytes of the 1 MiB) ...
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="assignment=1,16,64,0,1,2,0,1,0,1" -o /dev/null

// ... but not at Ti = 32.
// RUN: not dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="assignment=1,32,64,0,1,2,0,1,0,1" -o /dev/null 2>&1 | FileCheck %s --check-prefix=MEMORY
// MEMORY: dual_broadcast_add.mlir:57:{{.*}}: error: auto-tuner: the assignment does not satisfy the restriction 'buffers fit in memory': the buffers in "L1" need 1589248 bytes, but only 1048576 of its 1048576 bytes are free on entry to the program; this buffer is the first that does not fit
// MEMORY: note: in program @local_schedule_0

// With a limit of 255 iterations, Ti = 1 gives the i loop 256 tiles. Every
// restriction that is violated is reported: Ti = 1 also leaves the parallel
// loop over the rows of a tile, which is split across 2 instances, 1 row.
// RUN: not dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="assignment=1,1,1,0,1,2,0,1,0,1 max-trip-count=255" -o /dev/null 2>&1 | FileCheck %s --check-prefix=TRIP
// TRIP: dual_broadcast_add.mlir:85:{{.*}}: error: auto-tuner: the assignment does not satisfy the restriction 'loop trip count': this loop runs 256 iterations, more than the limit of 255
// TRIP: note: in program @local_schedule_0
// TRIP: dual_broadcast_add.mlir:254:{{.*}}: error: auto-tuner: the assignment does not satisfy the restriction 'parallel loop divides evenly': the upper bound 1 of this parallel loop is not a multiple of its 2 instances
// TRIP: note: in program @local_schedule_0

// Ti = 256 gives a tile of i 256 iterations, ...
// RUN: not dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="assignment=2,256,2,0,1,2,0,1,0,1 max-trip-count=255" -o /dev/null 2>&1 | FileCheck %s --check-prefix=TRIP-TILE
// TRIP-TILE: error: auto-tuner: the assignment does not satisfy the restriction 'loop trip count': this loop runs 256 iterations, more than the limit of 255

// ... which is legal without the limit.
// RUN: dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="assignment=2,256,2,0,1,2,0,1,0,1" -o /dev/null

// Without the limit, Ti = 1 still breaks only the parallel loop.
// RUN: not dataflow-scheduler-opt %S/Inputs/dual_broadcast_add.mlir -optimize-loop-order-and-tiling="assignment=1,1,1,0,1,2,0,1,0,1" -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARALLEL
// PARALLEL-NOT: 'loop trip count'
// PARALLEL: error: auto-tuner: the assignment does not satisfy the restriction 'parallel loop divides evenly'
// PARALLEL-NOT: 'loop trip count'
