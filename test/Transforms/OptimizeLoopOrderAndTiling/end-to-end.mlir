// The kernels of the study of the pass input go through the whole
// -ktir-to-dfir pipeline with the values the auto-tuner chooses. With the
// dummy cost model that is the start point: every loop in its original order,
// and every tile size at its smallest legal value. Symbolize prints debug
// dumps to stdout, hence the redirection.

// RUN: dataflow-scheduler-opt -ktir-to-dfir %S/Inputs/kernels/elementwise_add.mlir -o /dev/null > /dev/null
// RUN: dataflow-scheduler-opt -ktir-to-dfir %S/Inputs/kernels/bias_add.mlir -o /dev/null > /dev/null
// RUN: dataflow-scheduler-opt -ktir-to-dfir %S/Inputs/kernels/dual_broadcast_add.mlir -o /dev/null > /dev/null
