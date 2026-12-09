# L03.1 在 Clang 中暴露 Zvt C Builtins：`BuiltinsRISCV.td` 与 `CGBuiltin.cpp`

## 1. 现场问题（Symptom）：业务代码不可能手写 LLVM IR，怎么在 C/C++ 里调用 Zvt？

补丁只写到了 LLVM IR 层的 `@llvm.riscv.zvt.*`。如果你想在 C 算子库（例如 CoralNPU 的 GEMM/Conv2D 手写微核）里直接调用：

```c
__builtin_riscv_zvt_msetmtype(mtype, vtype);
__builtin_riscv_zvt_vtzero(0);
__builtin_riscv_zvt_vtmms_tvv(0, va, vb);
```

就需要走通 Clang 前端的 **Target Builtin 机制**：声明 Builtin → Sema 校验（常量立即数 + Feature 门禁）→ CodeGen 降级为 LLVM Intrinsic。

## 2. 底层原理（Under the Hood）：LLVM 24 Clang 的 `BuiltinsRISCV.td`

在较早的 LLVM 版本里，RISC-V Builtin 写在 `.def` 宏文件里；**到了 LLVM 24，已经全面迁移为 TableGen 文件 `clang/include/clang/Basic/BuiltinsRISCV.td`**。看真实源码基类（16–20 行）：

```tablegen
include "clang/Basic/BuiltinsBase.td"

class RISCVBuiltin<string prototype, string features = ""> : TargetBuiltin {
  let Spellings = ["__builtin_riscv_" # NAME];
  let Prototype = prototype;
  let Features = features;
}
```

这个短小的基类已经帮你包办了三件事：
1. 自动拼接 C 侧函数名 `__builtin_riscv_<NAME>`；
2. 用 `Prototype` 编码参数与返回类型，其中 **`I` 前缀表示编译期常量整数（ICE）**，在 Clang Sema 阶段就会直接拒绝非常量 tile 号（根本不用等到 LLVM 后端断言崩溃！）；
3. 用 `Features` 字符串（如 `"zvtbase"`、`"zvti8i32mm"`）自动做前端编译检查——如果用户没开对应扩展，Clang 会直接给出带行号的友好报错。

## 3. 动手实现（Implementation）：为 Zvt 设计 Clang Builtins 与降级代码

> **状态说明**：以下为面向 LLVM 24 API 的完整前端扩展方案（未包含在原始 9 文件后端补丁内），可按需接入 `clang/`。

### 第 1 步：在 `clang/include/clang/Basic/BuiltinsRISCV.td` 声明 Builtins

```tablegen
//===----------------------------------------------------------------------===//
// Zvt Vector Matrix Extension builtins
//===----------------------------------------------------------------------===//
let Attributes = [NoThrow] in {
  def zvt_msetmtype : RISCVBuiltin<"void(unsigned int, unsigned int)", "zvtbase">;
  def zvt_msettm    : RISCVBuiltin<"unsigned int(unsigned int)", "zvtbase">;
  def zvt_msettn    : RISCVBuiltin<"unsigned int(unsigned int)", "zvtbase">;
  def zvt_msettk    : RISCVBuiltin<"unsigned int(unsigned int)", "zvtbase">;

  // 'I' 表示编译期整型常量，供 Sema 检查 0..15 范围
  def zvt_vtzero    : RISCVBuiltin<"void(Iunsigned int)", "zvtbase">;
  def zvt_vtdiscard : RISCVBuiltin<"void()", "zvtbase">;

  def zvt_vtle8     : RISCVBuiltin<"void(unsigned int, void const *)", "zvt8e">;
  def zvt_vtse8     : RISCVBuiltin<"void(unsigned int, void *)", "zvt8e">;
}
```

注意：**不要**给 `zvt_*` 加上 `[Const]` 或 `[Pure]`！回顾 L01.4 的 GVN 灾难，加上 `Const` 就等于给生成的 IR 贴上 `memory(none)`，中端优化器会直接把你的矩阵指令优化没！

### 第 2 步：在 `clang/lib/Sema/SemaRISCV.cpp` 校验 Tile 号范围 `[0, 15]`

```cpp
case RISCV::BI__builtin_riscv_zvt_vtzero:
  return SemaRef.BuiltinConstantArgRange(TheCall, 0, 0, 15);
```

这样用户一旦误写 `__builtin_riscv_zvt_vtzero(16)`，Clang 前端就会直接报：
`error: argument value 16 is outside the valid range [0, 15]`。

### 第 3 步：在 `clang/lib/CodeGen/TargetBuiltins/RISCV.cpp` 降级到 LLVM Intrinsic

```cpp
case RISCV::BI__builtin_riscv_zvt_msetmtype: {
  llvm::Value *MType = EmitScalarExpr(E->getArg(0));
  llvm::Value *VType = EmitScalarExpr(E->getArg(1));
  Function *F = CGM.getIntrinsic(Intrinsic::riscv_zvt_msetmtype, {Int32Ty});
  return Builder.CreateCall(F, {MType, VType});
}
case RISCV::BI__builtin_riscv_zvt_vtzero: {
  llvm::Value *Tile = EmitScalarExpr(E->getArg(0));
  Function *F = CGM.getIntrinsic(Intrinsic::riscv_zvt_vtzero, {Int32Ty});
  return Builder.CreateCall(F, {Tile});
}
```

### 第 4 步：为什么矩阵乘 `vtmms.tvv` 更适合复用 RVV `riscv_vector.h` 类型？

对于接收 RVV 可伸缩向量（`vint8m1_t` / `vfloat32m4_t`）的 `vtmms.tvv` 和 `vtfmm.tvv`，普通 `BuiltinsRISCV.td` 的标量原型字符串难以直接表达 `vint8m1_t` 类型，上游有两种成熟做法：
1. 仿照 `clang/include/clang/Basic/riscv_vector.td`（`RVVBuiltin`），通过 `clang-tblgen -gen-riscv-vector-builtins` 生成强类型头文件 `riscv_zvt.h`；
2. 声明自定义类型检查（`CustomTypeChecking`），在 `SemaRISCV::CheckRISCVBuiltinFunctionCall` 里核对入参是否为 `BuiltinType::RVV*` 可伸缩向量类型。

## 4. 刻意破坏实验（Break-It Lab）：对比 Sema 报错与后端崩溃

对比下面两种情况的排错体验：
- **没有前端 Sema 检查**：在 IR 中写 `call void @llvm.riscv.zvt.vtzero.i32(i32 %runtime_var)` → LLVM `Verifier` / `SelectionDAG` 在后端深处触发 `ImmArg` 断言崩溃，开发者只看到一堆 C++ 栈帧；
- **有前端 `Iunsigned int` + `BuiltinConstantArgRange(0, 15)`**：编译 0.1 秒即给出精确到列号的语义错误提示。

## 5. 进阶思考（Deep Dive）

- 如果你的上层语言是 Triton / MLIR（如 `triton-coral`），它直接发射 LLVM IR Intrinsic 而不经过 Clang。那为什么芯片团队通常还是会同时维护一份 Clang `riscv_zvt.h`？想想 runtime 库、算子 microbenchmark、RTL 冒烟测试和手写 kernel 对比基线的需求。

下一节：直面 SelectionDAG 最经典的崩溃——定长向量 vs RVV 可伸缩向量的类型合法化 → [L03.2 SelectionDAG 类型合法化](02-type-legalizer-scalable-vs-fixed.md)。
