// RUN: dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="max-trip-count=2" -verify-diagnostics -o /dev/null
// RUN: not dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="cost-model=other" -o /dev/null 2>&1 | FileCheck %s --check-prefix=MODEL
// RUN: not dataflow-scheduler-opt %s -split-input-file -optimize-loop-order-and-tiling="cost-model=synthetic synthetic-target=4,4" -o /dev/null 2>&1 | FileCheck %s --check-prefix=TARGET

// MODEL: error: auto-tuner: unknown cost-model 'other', expected 'dummy' or 'synthetic'
// TARGET: error: auto-tuner: the synthetic-target has 2 values, but the tuned programs have 1 symbols

// No tile size of 8 iterations gives at most 2 iterations both to the loop
// over the tiles and to the loop over one tile. The start point, T = 1, is
// reported.
module {
  // expected-note @-1 {{in program <root>}}
  func.func @no_legal_candidate() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %t = ktdf.tiling.reserve_size {divisibility = 1 : index, min_value = 1 : index} : index
    %n = arith.ceildivui %c8, %t : index
    // expected-error @+1 {{auto-tuner: no legal candidate found; the start point does not satisfy the restriction 'loop trip count': this loop runs 8 iterations, more than the limit of 2}}
    scf.for %i = %c0 to %n step %c1 {
      %s = ktdf.tiling.derive_size [%i : %t], total_size = %c8 : index
      scf.for %j = %c0 to %s step %c1 {
      }
    }
    return
  }
}
