// RUN: dataflow-scheduler-opt -normalize-grid-to-1d -split-input-file %s | FileCheck %s

// 2-D grid [4, 6]: points are flattened row-major (flat = c0 * 6 + c1), in
// their original order, together with the grid and the tile id.
// CHECK-LABEL: func.func @group_2d
// CHECK-SAME:    attributes {grid = [24{{.*}}]}
// CHECK:         ktdp.get_compute_tile_id : index
// CHECK:         %[[CT:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0], [1], [5]]> : !ktdf.compute_tile_group
// CHECK:         ktdf.construct_multicast_group<consumers = %[[CT]]> : !ktdf.multicast_group
// CHECK:         ktdf.construct_compute_tile_group<{{\[}}[23], [6], [18]]> : !ktdf.compute_tile_group
func.func @group_2d() attributes {grid = [4 : index, 6 : index]} {
  %0:2 = ktdp.get_compute_tile_id : index, index
  %ct = ktdf.construct_compute_tile_group<[[0, 0], [0, 1], [0, 5]]> : !ktdf.compute_tile_group
  %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
  %col = ktdf.construct_compute_tile_group<[[3, 5], [1, 0], [3, 0]]> : !ktdf.compute_tile_group
  return
}

// -----

// 3-D grid [2, 3, 4]: flat = (c0 * 3 + c1) * 4 + c2. The group is nested in a
// region and is still rewritten.
// CHECK-LABEL: func.func @group_3d_nested
// CHECK-SAME:    attributes {grid = [24{{.*}}]}
// CHECK:         scf.for
// CHECK:           ktdf.construct_compute_tile_group<{{\[}}[0], [5], [12], [23]]> : !ktdf.compute_tile_group
func.func @group_3d_nested() attributes {grid = [2 : index, 3 : index, 4 : index]} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %i = %c0 to %c2 step %c1 {
    %ct = ktdf.construct_compute_tile_group<[[0, 0, 0], [0, 1, 1], [1, 0, 0], [1, 2, 3]]> : !ktdf.compute_tile_group
  }
  return
}

// -----

// 1-D grid: groups are left unchanged.
// CHECK-LABEL: func.func @group_1d
// CHECK-SAME:    attributes {grid = [8{{.*}}]}
// CHECK:         ktdf.construct_compute_tile_group<{{\[}}[7], [2]]> : !ktdf.compute_tile_group
func.func @group_1d() attributes {grid = [8 : index]} {
  %ct = ktdf.construct_compute_tile_group<[[7], [2]]> : !ktdf.compute_tile_group
  return
}
