//===-- KTDFLoweringOps.cpp -------------------------------------*- c++ -*-===//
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
// This file implements the ktdf_lowering dialect operations.
//
//===----------------------------------------------------------------------===//

// clang-format off
#include "dataflow-scheduler/Dialect/KTDFLowering/KTDFLowering.h"
// clang-format on

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <mlir/IR/DialectImplementation.h>
#include <mlir/Interfaces/FunctionInterfaces.h>

using namespace mlir;
using namespace mlir::ktdf_lowering;

//===----------------------------------------------------------------------===//
// KTDFLoweringDialect
//===----------------------------------------------------------------------===//

void KTDFLoweringDialect::registerOps() {
  addOperations<
#define GET_OP_LIST
#include "dataflow-scheduler/Dialect/KTDFLowering/KTDFLowering.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Custom Directives
//===----------------------------------------------------------------------===//

namespace {

/// Parses one compute-tile point: `[0, 1]`.
auto parseTilePoint(OpAsmParser& parser, DenseI64ArrayAttr& point)
    -> ParseResult {
  SmallVector<int64_t> coords;
  if (parser.parseCommaSeparatedList(
          AsmParser::Delimiter::Square, [&]() -> ParseResult {
            return parser.parseInteger(coords.emplace_back());
          })) {
    return failure();
  }
  point = parser.getBuilder().getDenseI64ArrayAttr(coords);
  return success();
}

void printTilePoint(OpAsmPrinter& printer, DenseI64ArrayAttr point) {
  printer << "[";
  llvm::interleaveComma(point.asArrayRef(), printer);
  printer << "]";
}

/// Parses `(producer = [p...] ,)? consumers = [[c...], ...]`.
auto parseMulticastEndpoints(OpAsmParser& parser, DenseI64ArrayAttr& producer,
                             ArrayAttr& consumers) -> ParseResult {
  if (succeeded(parser.parseOptionalKeyword("producer"))) {
    if (parser.parseEqual() || parseTilePoint(parser, producer) ||
        parser.parseComma()) {
      return failure();
    }
  }

  SmallVector<Attribute> points;
  if (parser.parseKeyword("consumers") || parser.parseEqual() ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                     [&]() -> ParseResult {
                                       DenseI64ArrayAttr point;
                                       if (parseTilePoint(parser, point)) {
                                         return failure();
                                       }
                                       points.push_back(point);
                                       return success();
                                     })) {
    return failure();
  }
  consumers = parser.getBuilder().getArrayAttr(points);
  return success();
}

void printMulticastEndpoints(OpAsmPrinter& printer, Operation* /*op*/,
                             DenseI64ArrayAttr producer, ArrayAttr consumers) {
  if (producer) {
    printer << "producer = ";
    printTilePoint(printer, producer);
    printer << ", ";
  }
  printer << "consumers = [";
  llvm::interleaveComma(consumers, printer, [&](Attribute point) {
    printTilePoint(printer, cast<DenseI64ArrayAttr>(point));
  });
  printer << "]";
}

}  // namespace

//===----------------------------------------------------------------------===//
// Tablegen Definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "dataflow-scheduler/Dialect/KTDFLowering/KTDFLowering.cpp.inc"

//===----------------------------------------------------------------------===//
// Custom Assembly Format: ExecuteOnOp
//===----------------------------------------------------------------------===//

ParseResult ExecuteOnOp::parse(OpAsmParser& parser, OperationState& result) {
  // Parse operands: (unit operands)
  llvm::SmallVector<OpAsmParser::UnresolvedOperand, 8> operands;
  llvm::SmallVector<Type, 8> operand_types;

  // If there are operands, parse them
  if (parser.parseOperandList(operands) ||
      parser.resolveOperands(operands, parser.getBuilder().getIndexType(),
                             result.operands)) {
    return failure();
  }

  // Parse the body region
  Region* body_region = result.addRegion();
  if (parser.parseRegion(*body_region, {}, {})) {
    return failure();
  }

  // Parse attributes
  if (parser.parseOptionalAttrDict(result.attributes)) {
    return failure();
  }

  return success();
}

void ExecuteOnOp::print(OpAsmPrinter& printer) {
  // Print operands
  printer << " ";
  printer.printOperands(getUnits());

  // Print body region
  printer << " ";
  printer.printRegion(getBody());

  // Print attributes
  printer.printOptionalAttrDict((*this)->getAttrs());
}

//===----------------------------------------------------------------------===//
// Custom Assembly Format: SignalOp
//===----------------------------------------------------------------------===//

ParseResult SignalOp::parse(OpAsmParser& parser, OperationState& result) {
  // Parse operands: (unit operands)
  llvm::SmallVector<OpAsmParser::UnresolvedOperand, 8> operands;

  // Parse the operand list
  if (parser.parseOperandList(operands) ||
      parser.resolveOperands(operands, parser.getBuilder().getIndexType(),
                             result.operands)) {
    return failure();
  }

  // Parse attributes
  if (parser.parseOptionalAttrDict(result.attributes)) {
    return failure();
  }

  return success();
}

void SignalOp::print(OpAsmPrinter& printer) {
  // Print operands
  printer << " ";
  printer.printOperands(getUnits());

  // Print attributes
  printer.printOptionalAttrDict((*this)->getAttrs());
}

//===----------------------------------------------------------------------===//
// ConstructMulticastGroupOp
//===----------------------------------------------------------------------===//

void ConstructMulticastGroupOp::build(
    OpBuilder& builder, OperationState& state,
    ArrayRef<SmallVector<int64_t>> consumers, int32_t group_id,
    std::optional<ArrayRef<int64_t>> producer) {
  const auto points =
      llvm::map_to_vector(consumers, [&](ArrayRef<int64_t> point) -> Attribute {
        return builder.getDenseI64ArrayAttr(point);
      });
  build(
      builder, state, ktdf::MulticastGroupType::get(builder.getContext()),
      producer ? builder.getDenseI64ArrayAttr(*producer) : DenseI64ArrayAttr{},
      builder.getArrayAttr(points), builder.getI32IntegerAttr(group_id));
}

auto ConstructMulticastGroupOp::getConsumerPoints()
    -> SmallVector<SmallVector<int64_t>> {
  return llvm::map_to_vector(getConsumers(), [](Attribute point) {
    return llvm::to_vector(cast<DenseI64ArrayAttr>(point).asArrayRef());
  });
}

auto ConstructMulticastGroupOp::hasConsumer(ArrayRef<int64_t> point) -> bool {
  return llvm::any_of(getConsumers(), [&](Attribute consumer) {
    return cast<DenseI64ArrayAttr>(consumer).asArrayRef() == point;
  });
}

auto ConstructMulticastGroupOp::verify() -> LogicalResult {
  if (getConsumers().empty()) {
    return emitOpError("expects at least one consumer");
  }

  const auto rank = getConsumerPoint(0).size();
  if (rank == 0) {
    return emitOpError("expects compute-tile points of rank at least 1");
  }

  llvm::SmallDenseSet<ArrayRef<int64_t>> seen;
  for (auto [index, consumer] : llvm::enumerate(getConsumers())) {
    const auto point = cast<DenseI64ArrayAttr>(consumer).asArrayRef();
    if (point.size() != rank) {
      return emitOpError("expects all consumers to have rank ")
             << rank << "; consumer #" << index << " has rank " << point.size();
    }
    if (!seen.insert(point).second) {
      return emitOpError("has duplicate consumer #") << index;
    }
  }

  if (auto producer = getProducer()) {
    if (producer->size() != rank) {
      return emitOpError("expects the producer to have the consumers' rank (")
             << rank << "); got " << producer->size();
    }
    if (hasConsumer(*producer)) {
      return emitOpError("expects the producer not to be one of the consumers");
    }
  }

  // Every point must lie in the kernel's compute-tile grid, if the enclosing
  // function declares one.
  auto func = (*this)->getParentOfType<FunctionOpInterface>();
  auto grid_attr = func ? func->getAttrOfType<ArrayAttr>("grid") : ArrayAttr{};
  if (!grid_attr) {
    return success();
  }
  SmallVector<int64_t> grid;
  for (Attribute dim : grid_attr) {
    auto int_attr = dyn_cast<IntegerAttr>(dim);
    if (!int_attr) {
      return success();
    }
    grid.push_back(int_attr.getInt());
  }

  const auto verify_in_grid = [&](StringRef what,
                                  ArrayRef<int64_t> point) -> LogicalResult {
    if (point.size() != grid.size()) {
      return emitOpError() << what << " has rank " << point.size()
                           << ", but the grid has rank " << grid.size();
    }
    for (auto [dim, coord] : llvm::enumerate(point)) {
      if (coord < 0 || coord >= grid[dim]) {
        return emitOpError() << what << " is outside the grid: coordinate "
                             << coord << " of dimension " << dim
                             << " is not in [0, " << grid[dim] << ")";
      }
    }
    return success();
  };

  for (auto [index, consumer] : llvm::enumerate(getConsumers())) {
    if (failed(verify_in_grid(("consumer #" + Twine(index)).str(),
                              cast<DenseI64ArrayAttr>(consumer)))) {
      return failure();
    }
  }
  if (auto producer = getProducer();
      producer && failed(verify_in_grid("producer", *producer))) {
    return failure();
  }

  return success();
}
