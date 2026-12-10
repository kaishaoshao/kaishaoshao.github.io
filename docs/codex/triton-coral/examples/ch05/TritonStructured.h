#ifndef CORAL_TRITON_STRUCTURED_H
#define CORAL_TRITON_STRUCTURED_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "TritonStructuredDialect.h.inc"
#define GET_OP_CLASSES
#include "TritonStructuredOps.h.inc"

#endif // CORAL_TRITON_STRUCTURED_H
