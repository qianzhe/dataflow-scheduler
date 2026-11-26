// RUN: dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling -verify-diagnostics -o /dev/null

// Symbols of forms the auto-tuner does not support.

// The two ops that carry the number of iterations a tile size tiles disagree.
func.func @different_extents() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c24 = arith.constant 24 : index
  // expected-error @+1 {{auto-tuner: the tile size is used for loops of different numbers of iterations}}
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  // expected-note @+1 {{one is here}}
  %n = arith.ceildivui %c24, %t : index
  scf.for %i = %c0 to %n step %c1 {
    // expected-note @+1 {{another is here}}
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c16 : index
  }
  return
}

// -----

// The number of iterations is only known at run time.
func.func @dynamic_extent(%extent: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+1 {{auto-tuner: the number of iterations the tile size tiles is not a constant}}
  %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
  // expected-note @+1 {{it is used here}}
  %n = arith.ceildivui %extent, %t : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %extent : index
  }
  return
}

// -----

// No value from 3 to 8 is a multiple of 9. (When some are, but none divides 8,
// the restrictions prune them all: see prune.mlir.)
func.func @no_tile_size() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  // expected-error @+1 {{auto-tuner: no tile size of the 8 iterations of the loop has min_value 3 and divisibility 9}}
  %t = ktdf.tiling.reserve_size {divisibility = 9 : index, min_value = 3 : index} : index
  %n = arith.ceildivui %c8, %t : index
  scf.for %i = %c0 to %n step %c1 {
    %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
  }
  return
}

// -----

// A set's positions start at depth 0.
func.func @position_without_depth_0() {
  // expected-error @+1 {{auto-tuner: the loop position for depth 1 does not directly follow the one for depth 0 of its set}}
  %p1 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
  return
}

// -----

// A set's positions are consecutive ops.
func.func @positions_apart() {
  %p0 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{auto-tuner: the loop position for depth 1 does not directly follow the one for depth 0 of its set}}
  %p1 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 1 : index} : index
  return
}

// -----

// A position that cannot be 0 rules out every order in which its loop is
// outermost.
func.func @position_excludes_depth() {
  %p0 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 0 : index, scheduler.loop_order_depth = 0 : index} : index
  // expected-error @+1 {{auto-tuner: a loop position must allow every depth of its set, but min_value or divisibility rules some out}}
  %p1 = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index, scheduler.loop_order_depth = 1 : index} : index
  return
}
