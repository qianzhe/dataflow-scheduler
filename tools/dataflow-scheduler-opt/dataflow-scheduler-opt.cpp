//===-- dataflow-scheduler-opt.cpp ------------------------------*- c++ -*-===//
//
// Part of the Dataflow Scheduler project.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// This file implements a canonical MLIR opt driver for testing purposes.
//
//===----------------------------------------------------------------------===//

#include <llvm/Support/CommandLine.h>
#include <llvm/Support/InitLLVM.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/ToolOutputFile.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/InitAllDialects.h>
#include <mlir/InitAllExtensions.h>
#include <mlir/InitAllPasses.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Pass/PassRegistry.h>
#include <mlir/Support/FileUtilities.h>
#include <mlir/Tools/mlir-opt/MlirOptMain.h>

#include "dataflow-scheduler/Conversion/backend/ScheduleIRToDFIR/Passes.h"
#include "dataflow-scheduler/Dialect/KTDFArch/KTDFArchDialect.h"
#include "dataflow-scheduler/Pipeline.h"
#include "dataflow-scheduler/RegisterEverything.h"
#include "dataflow-scheduler/Transforms/MulticastInvariant.h"
#include "dataflow-scheduler/Transforms/Passes.h"
#include "dataflow-scheduler/Utils/SchedulerExtContext.h"
#include "ktir/Dialect/SpyreOp/SpyreOpDialect.h"

using namespace mlir;

static llvm::cl::opt<bool> VerifyMulticastPreserved(
    "verify-multicast-preserved",
    llvm::cl::desc("Fail if a pass leaves a function with fewer "
                   "multicast-carrying transfers than it found (debugging)"),
    llvm::cl::init(false));

/// MlirOptMain, with the multicast check added to the pass manager it builds.
static auto mlirOptMainVerifyingMulticast(int argc, char** argv,
                                          llvm::StringRef input_filename,
                                          llvm::StringRef output_filename,
                                          DialectRegistry& registry)
    -> LogicalResult {
  llvm::InitLLVM init_llvm(argc, argv);
  MlirOptMainConfig config = MlirOptMainConfig::createFromCLOptions();
  // The setup callback of `config` adds the passes given on the command line.
  MlirOptMainConfig cl_config = config;
  config.setPassPipelineSetupFn([cl_config](PassManager& pm) {
    scheduler::addMulticastPreservedInstrumentation(pm);
    return cl_config.setupPassPipeline(pm);
  });

  std::string error_message;
  auto input = openInputFile(input_filename, &error_message);
  if (!input) {
    llvm::errs() << error_message << "\n";
    return failure();
  }
  auto output = openOutputFile(output_filename, &error_message);
  if (!output) {
    llvm::errs() << error_message << "\n";
    return failure();
  }
  if (failed(MlirOptMain(output->os(), std::move(input), registry, config))) {
    return failure();
  }
  output->keep();
  return success();
}

void registerPassPipelinesForScheduler() {
  static llvm::cl::opt<std::string> splitDFIROutputDir(
      "split-dfir-output-dir",
      llvm::cl::desc("Output directory for split DFIR files produced by "
                     "-kEmitDFIR (default: same directory as input file)"),
      llvm::cl::init(""));

  static llvm::cl::opt<std::string> schedulerDeviceFilename(
      "device", llvm::cl::desc("Device architecture filename"),
      llvm::cl::value_desc("filename"), llvm::cl::init(""));

  mlir::PassPipelineRegistration<>(
      "ktir-to-dfir", "Schedule and lower KTIR to DataflowIR",
      [&](mlir::OpPassManager& pm) {
        scheduler::buildKTDPToDFIRPipeline(
            pm, scheduler::SchedulerExtContext::dummyContext());
      });

  mlir::PassPipelineRegistration<>(
      "kEmitDFIR", "Emit DataflowIR", [&](mlir::OpPassManager& pm) {
        scheduler::EnsureDeviceDeclarationPassOptions options;
        options.deviceFileName = schedulerDeviceFilename.getValue();
        pm.addPass(scheduler::createEnsureDeviceDeclarationPass(options));

        scheduler::buildKTDPToDFIRPipeline(
            pm, scheduler::SchedulerExtContext::dummyContext());
        pm.addPass(scheduler::createSplitDFIROutputPass(splitDFIROutputDir));
      });
}

auto main(int argc, char** argv) -> int {
  registerAllPasses();
  scheduler::registerAllPasses();
  registerPassPipelinesForScheduler();

  DialectRegistry registry;
  registerAllDialects(registry);
  scheduler::registerDialects(registry);
  registerAllExtensions(registry);
  scheduler::registerExtensions(registry);
  // Device files can use spyreop attributes, such as
  // #spyreop.compare_predicate<...>.  A device is only read once a pass is
  // already running, and MLIR cannot load a new dialect at that point, so load
  // spyreop as soon as ktdf_arch is loaded, while the input is still parsed.
  registry.addExtension(
      +[](MLIRContext* context, ktdf_arch::KTDFArchDialect*) {
        context->getOrLoadDialect<spyreop::SpyreOpDialect>();
      });

  auto [input_filename, output_filename] = registerAndParseCLIOptions(
      argc, argv, "DataflowScheduler modular optimizer driver\n", registry);
  if (VerifyMulticastPreserved) {
    return asMainReturnCode(mlirOptMainVerifyingMulticast(
        argc, argv, input_filename, output_filename, registry));
  }
  return asMainReturnCode(
      MlirOptMain(argc, argv, input_filename, output_filename, registry));
}
