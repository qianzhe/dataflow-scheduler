// RUN: dataflow-scheduler-opt --split-input-file --verify-diagnostics %s

func.func @missing_group_id() {
  // expected-error@+1 {{requires attribute 'group_id'}}
  %g = ktdf_lowering.construct_multicast_group<consumers = [[1], [2]]> : !ktdf.multicast_group
  return
}

// -----

func.func @negative_group_id() {
  // expected-error@+1 {{attribute 'group_id' failed to satisfy constraint: 32-bit signless integer attribute whose value is non-negative}}
  %g = ktdf_lowering.construct_multicast_group<consumers = [[1], [2]]> {group_id = -1 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @no_consumers() {
  // expected-error@+1 {{expects at least one consumer}}
  %g = ktdf_lowering.construct_multicast_group<consumers = []> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @rank_zero() {
  // expected-error@+1 {{expects compute-tile points of rank at least 1}}
  %g = ktdf_lowering.construct_multicast_group<consumers = [[]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @mixed_rank() {
  // expected-error@+1 {{expects all consumers to have rank 1; consumer #1 has rank 2}}
  %g = ktdf_lowering.construct_multicast_group<consumers = [[0], [1, 0]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @duplicate_consumer() {
  // expected-error@+1 {{has duplicate consumer #2}}
  %g = ktdf_lowering.construct_multicast_group<consumers = [[0], [1], [0]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @producer_rank_mismatch() {
  // expected-error@+1 {{expects the producer to have the consumers' rank (1); got 2}}
  %g = ktdf_lowering.construct_multicast_group<producer = [0, 0], consumers = [[1], [2]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @producer_in_consumers() {
  // expected-error@+1 {{expects the producer not to be one of the consumers}}
  %g = ktdf_lowering.construct_multicast_group<producer = [1], consumers = [[1], [2]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @consumer_out_of_grid() attributes {grid = [32 : index]} {
  // expected-error@+1 {{consumer #1 is outside the grid: coordinate 32 of dimension 0 is not in [0, 32)}}
  %g = ktdf_lowering.construct_multicast_group<consumers = [[0], [32]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @producer_out_of_grid() attributes {grid = [32 : index]} {
  // expected-error@+1 {{producer is outside the grid: coordinate -1 of dimension 0 is not in [0, 32)}}
  %g = ktdf_lowering.construct_multicast_group<producer = [-1], consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}

// -----

func.func @grid_rank_mismatch() attributes {grid = [4, 8]} {
  // expected-error@+1 {{consumer #0 has rank 1, but the grid has rank 2}}
  %g = ktdf_lowering.construct_multicast_group<consumers = [[0], [1]]> {group_id = 0 : i32} : !ktdf.multicast_group
  return
}
