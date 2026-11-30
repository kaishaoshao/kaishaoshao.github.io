#ifndef CORAL_DIALECT_H
#define CORAL_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// 引入 TableGen 生成的方言类与 Op 类声明。
#include "CoralDialect.h.inc"
#define GET_OP_CLASSES
#include "CoralOps.h.inc"

#endif // CORAL_DIALECT_H
