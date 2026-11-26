#ifndef CORAL_RT_H
#define CORAL_RT_H
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "CoralRTDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "CoralRTTypes.h.inc"
#define GET_OP_CLASSES
#include "CoralRTOps.h.inc"
#endif
