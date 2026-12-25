// ops.td —— L4.5：TableGen (ODS) 示例（注意使用半角美元符 $）
// 在安装有 mlir-tblgen 的环境下可运行：
//   mlir-tblgen -gen-op-decls ops.td -I <mlir-include-dir> -o Ops.h.inc
//   mlir-tblgen -gen-op-defs  ops.td -I <mlir-include-dir> -o Ops.cpp.inc

include "mlir/IR/OpBase.td"

def My_Dialect : Dialect {
  let name = "my";
  let cppNamespace = "::my";
}

class My_Op<string mnemonic, list<Trait> traits = []>
    : Op<My_Dialect, mnemonic, traits>;

def My_AddOp : My_Op<"add", []> {
  let summary = "add two integers";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
}

def My_ConstantOp : My_Op<"constant", []> {
  let summary = "integer constant";
  let arguments = (ins I32Attr:$value);
  let results = (outs I32:$result);
}
