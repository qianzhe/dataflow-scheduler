// RUN: dataflow-scheduler-opt %s -tile-scf-for-loops="fallback-scf-tiling=true" | dataflow-scheduler-opt -optimize-loop-order-and-tiling=dump-space -debug-only=optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=FALLBACK
// RUN: dataflow-scheduler-opt %s -tile-scf-for-loops | dataflow-scheduler-opt -tile-scf-for-loops | not dataflow-scheduler-opt -optimize-loop-order-and-tiling -o /dev/null 2>&1 | FileCheck %s --check-prefix=MULTI

// The tile sizes as -tile-scf-for-loops leaves them, other than with the
// custom tiling the auto-tuner supports.

// The fallback tiling steps the loop by the tile size and has no
// ktdf.tiling.derive_size. The program is left alone, which is not an error.
// FALLBACK: [optimize-loop-order-and-tiling {{.*}}] skipping program <root>: a tile size has no ktdf.tiling.derive_size, as with the fallback tiling
// FALLBACK: search space of program <root>: skipped: a tile size has no ktdf.tiling.derive_size

// Tiling twice tiles each tile again, with tile sizes whose values would have
// to divide those of the first ones.
// MULTI: error: auto-tuner: multi-level tiling is not supported: the tile size also tiles a tile
// MULTI: note: used here
// MULTI-NEXT: ktdf.tiling.derive_size [%{{.*}} : %{{.*}}], [%{{.*}} : %{{.*}}], total_size = %c24

func.func @nest(%m: memref<24x16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c24 = arith.constant 24 : index
  %c16 = arith.constant 16 : index
  scf.for %i = %c0 to %c24 step %c1 {
    scf.for %j = %c0 to %c16 step %c1 {
      %v = memref.load %m[%i, %j] : memref<24x16xf32>
      memref.store %v, %m[%i, %j] : memref<24x16xf32>
    } {loop_type = #ktdf.loop_type<parallel_loop>}
  } {loop_type = #ktdf.loop_type<parallel_loop>}
  return
}
