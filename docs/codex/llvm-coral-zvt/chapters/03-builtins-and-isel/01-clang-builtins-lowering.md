# L03.1 在 Clang 中暴露 Zvt C Builtins：`BuiltinsRISCV.td`、`SemaRISCV` 与端到端 C→ELF

## 1. 现场问题（Symptom）：业务代码不可能手写 LLVM IR，怎么在 C/C++ 里调用 Zvt？

`IntrinsicsRISCVZvt.td` 定义的是 **LLVM IR 层的 intrinsic**（`@llvm.riscv.zvt.*`），C 编译器前端 Clang 默认并不认识它们。要在 C 代码里直接写 `__builtin_riscv_zvt_vtmms_tvv(0, va, vb)` 并用 `clang --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -c` 一键编出 ELF 目标文件，必须打通 Clang 三件套：

```text
C 源码 (__builtin_riscv_zvt_*)
   │
   ├─ 1. 声明与特性门控: clang/include/clang/Basic/BuiltinsRISCV.td
   │        └─ 经 clang-tblgen -gen-clang-builtins 生成 BuiltinsRISCV.inc
   ├─ 2. 语义检查:       clang/lib/Sema/SemaRISCV.cpp (CheckBuiltinFunctionCall)
   │        └─ 校验 tile 立即数范围 [0, 15]、RVV 可伸缩向量类型、返回类型推导
   └─ 3. IR 降级:        clang/lib/CodeGen/TargetBuiltins/RISCV.cpp (EmitRISCVBuiltinExpr)
            └─ 标记 ICEArguments 并生成 llvm::Intrinsic::riscv_zvt_*
```

> **本节状态**：`[已验证]` —— 完整 23 个 Clang Zvt Builtins 与官方内置头文件 `<riscv_zvt.h>`（`clang/lib/Headers/riscv_zvt.h`）已落地到 `examples/patches/02-coral-zvt-clang-builtins.patch`，并在 `compiler-1` 上通过 `clang/test/CodeGen/RISCV/zvt-builtins.c`（含 `FULL` 全扩展覆盖）、`clang/test/Sema/riscv-zvt-builtins.c`（7 项 Sema + 1 项 Feature 门禁）以及 `examples/gemm_zvt.c` 端到端 C→ELF 实测。

## 2. 底层原理（Under the Hood）：LLVM 24 Clang Builtins 的三个核心机制

1. **绝不能给 Zvt Builtins 加 `Const` 属性**：在 `BuiltinsRISCV.td` 中，普通位操作（如 `orc_b_32`）放在 `let Attributes = [NoThrow, Const]` 块内；但 Zvt 指令读写隐藏矩阵状态（`mtype`/`mt*`/`vl`/`vtype`）或内存，只能标 `[NoThrow]`，否则 Clang 会生成 `readnone` 属性，导致 `-O2` CSE/DCE 直接把 `vtzero`/`msetmtype`/`vtmms.tvv` 删掉！
2. **用 `size_t` 统一 RV32 / RV64 的 `XLen` 标量参数**：`ClangBuiltinsEmitter.cpp` 将 `size_t` 映射为 `"z"`（RV32 为 `i32`，RV64 为 `i64`），天然匹配后端 `RISCVInstrInfoZvt.td` 中的 `XLenVT` 模式；tile 立即数参数使用 `_Constant unsigned int` 强制编译期常量检查。
3. **`CustomTypeChecking` + `ICEArguments` 协同接管 RVV 向量 Builtin**：对于接收或返回 RVV 可伸缩向量（`vint8m1_t` / `vint16m1_t` / `vint32m1_t` / `vfloat32m1_t`）的矩阵乘与搬运指令，原型声明为 `RISCVBuiltin<"void(...)">` 并标 `Attributes = [NoThrow, CustomTypeChecking]`：
   - 在 `SemaRISCV.cpp` 中用 `ArgTy->isRVVSizelessBuiltinType()` 校验向量入参，用 `SemaRef.BuiltinConstantArgRange(TheCall, 0, 0, 15)` 校验静态 tile 编号，用 `AssignmentAction::Passing` 将动态 tile 索引隐式转换为 `Context.getSizeType()`，并为 `vtmv_v_t_{i8m1,i16m1,i32m1,f32m1}` 设置 `Context.RvvInt8m1Ty` 等精确返回类型；
   - **关键坑点**：在 `clang/lib/CodeGen/TargetBuiltins/RISCV.cpp` 中，`GetBuiltinType()` 对 `"void(...)"` 不会自动设置 `ICEArguments` 位，**必须手工对 4 个矩阵乘 builtin 加上 `ICEArguments |= (1 << 0)`**，否则 `EmitScalarOrConstFoldImmArg` 不会对 arg 0 做常量折叠，后端 `ImmArg` 会直接报错！

## 3. 动手实现（Implementation）：23 个 Clang Zvt Builtins 完整三文件落地

### 第 1 步：`clang/include/clang/Basic/BuiltinsRISCV.td`

```tablegen
let Attributes = [NoThrow] in {
let Features = "zvtbase" in {
def zvt_msetmtype : RISCVBuiltin<"void(size_t, size_t)">;
def zvt_msettn    : RISCVBuiltin<"size_t(size_t)">;
def zvt_msettm    : RISCVBuiltin<"size_t(size_t)">;
def zvt_msettk    : RISCVBuiltin<"size_t(size_t)">;
def zvt_vtzero    : RISCVBuiltin<"void(_Constant unsigned int)">;
def zvt_vtdiscard : RISCVBuiltin<"void()">;
def zvt_vtle32    : RISCVBuiltin<"void(size_t, void const *)">;
def zvt_vtse32    : RISCVBuiltin<"void(size_t, void *)">;
}
let Features = "zvt8e" in {
def zvt_vtle8     : RISCVBuiltin<"void(size_t, void const *)">;
def zvt_vtse8     : RISCVBuiltin<"void(size_t, void *)">;
}
let Features = "zvt16e" in {
def zvt_vtle16    : RISCVBuiltin<"void(size_t, void const *)">;
def zvt_vtse16    : RISCVBuiltin<"void(size_t, void *)">;
}
let Features = "zvt64e" in {
def zvt_vtle64    : RISCVBuiltin<"void(size_t, void const *)">;
def zvt_vtse64    : RISCVBuiltin<"void(size_t, void *)">;
}
} // Attributes = [NoThrow]

let Attributes = [NoThrow, CustomTypeChecking] in {
def zvt_vtmms_tvv     : RISCVBuiltin<"void(...)", "zvti8i32mm">;
def zvt_vtmmu_tvv     : RISCVBuiltin<"void(...)", "zvti8i32mm">;
def zvt_vtfmm_tvv     : RISCVBuiltin<"void(...)", "zvtf16f32mm|zvtf32f32mm">;
def zvt_vtfmm_alt_tvv : RISCVBuiltin<"void(...)", "zvtf8f32mm|zvtf16f32mm">;
def zvt_vtmv_t_v      : RISCVBuiltin<"void(...)", "zvtbase">;
def zvt_vtmv_v_t_i8m1  : RISCVBuiltin<"void(...)", "zvtbase">;
def zvt_vtmv_v_t_i16m1 : RISCVBuiltin<"void(...)", "zvtbase">;
def zvt_vtmv_v_t_i32m1 : RISCVBuiltin<"void(...)", "zvtbase">;
def zvt_vtmv_v_t_f32m1 : RISCVBuiltin<"void(...)", "zvtbase,zve32f">;
} // Attributes = [NoThrow, CustomTypeChecking]
```

### 第 2 步：`clang/lib/Sema/SemaRISCV.cpp`（核心摘要）

- `BI__builtin_riscv_zvt_vtzero`：调用 `SemaRef.BuiltinConstantArgRange(TheCall, 0, 0, 15)`；
- 4 个矩阵乘 builtin：校验 3 参数、arg 0 属于 `[0, 15]`、arg 1/2 满足 `isRVVSizelessBuiltinType()`、**arg 1 与 arg 2 规范类型必须一致**（否则报 `diag::err_typecheck_call_different_arg_types`）、且元素宽度/LMUL 合法（`vtmms`/`vtmmu` 仅接受 `vint8m1_t`/`vuint8m1_t`，`vtfmm` 接受 `vfloat16m2_t`/`vfloat32m4_t`，`vtfmm_alt` 接受 `vint8m1_t`/`vuint8m1_t`/`vfloat16m2_t`/`vbfloat16m2_t`）；
- `vtmv_t_v` 与 `vtmv_v_t_{i8m1,i16m1,i32m1,f32m1}`：将 tile 索引转为 `Context.getSizeType()`，并分别校验向量入参或设置 `RvvInt8m1Ty`/`RvvInt16m1Ty`/`RvvInt32m1Ty`/`RvvFloat32m1Ty` 返回类型（完整代码见 `examples/patches/02-coral-zvt-clang-builtins.patch`）。

### 第 3 步：`clang/lib/CodeGen/TargetBuiltins/RISCV.cpp`（核心摘要）

```cpp
if (BuiltinID == RISCV::BI__builtin_riscv_zvt_vtmms_tvv ||
    BuiltinID == RISCV::BI__builtin_riscv_zvt_vtmmu_tvv ||
    BuiltinID == RISCV::BI__builtin_riscv_zvt_vtfmm_tvv ||
    BuiltinID == RISCV::BI__builtin_riscv_zvt_vtfmm_alt_tvv)
  ICEArguments |= (1 << 0);
```

随后在 `switch (BuiltinID)` 中把全部 23 个 `BI__builtin_riscv_zvt_*` 映射到对应的 `Intrinsic::riscv_zvt_*` 与精确的 `IntrinsicTypes` 列表。

### 第 4 步：提供用户级 SDK 头文件 `clang/lib/Headers/riscv_zvt.h` 与预定义宏

因为 `RISCVFeatures.td` 中的 `Zvt*` 继承自 `RISCVExtension<0, 3, ...>`，Clang 会**自动**根据 `RISCVISAInfo` 为 `-mcpu=coral-rv32` 注入预定义宏（版本 `0.3` 编码为 `3000`）：

```bash
clang --target=riscv32 -mcpu=coral-rv32 -dM -E -x c /dev/null | grep -i zvt
# #define __riscv_zvt8e 3000
# #define __riscv_zvtbase 3000
# #define __riscv_zvti8i32mm 3000
```

利用这些宏，我们在 `clang/lib/Headers/riscv_zvt.h`（并在 `clang/lib/Headers/CMakeLists.txt` 的 `riscv_files` 中注册）封装了面向业务代码的 `__riscv_zvt_*` API：
- 标量/访存/定型搬运接口（如 `__riscv_zvt_msetmtype`、`__riscv_zvt_vtle8`、`__riscv_zvt_vtmv_v_t_i8m1`）用 `static __inline__ __attribute__((__always_inline__, __nodebug__))` 实现；
- **带有静态 `ImmArg` tile 号或向量多态的接口**（`__riscv_zvt_vtzero`、`__riscv_zvt_vtmms_tvv`、`__riscv_zvt_vtmmu_tvv`、`__riscv_zvt_vtfmm_tvv`、`__riscv_zvt_vtfmm_alt_tvv`、`__riscv_zvt_vtmv_t_v`）必须用 `#define` 宏包装，因为 C 的 `static __inline__` 形参在语义检查阶段不是编译期常量表达式，无法透传给 `_Constant` / `BuiltinConstantArgRange`！

## 4. 可观测验证（Observe）：纯 C 矩阵乘 `examples/gemm_zvt.c` 一步编出 ELF

用本教程新增的 [examples/gemm_zvt.c](../../examples/gemm_zvt.c)（混合 `<riscv_vector.h>` 与 `__builtin_riscv_zvt_*`），仅靠 `-mcpu=coral-rv32` 一步完成 C→ELF 编译并反汇编：

```bash
clang --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -c   examples/gemm_zvt.c -o /tmp/gemm_zvt.o
llvm-objdump -d --mcpu=coral-rv32 /tmp/gemm_zvt.o
llvm-readelf -A /tmp/gemm_zvt.o
```

实测反汇编输出（`compiler-1`）：

```asm
00000000 <coral_gemm_i8_kloop>:
       0: 82f77057      msetmtype a4, a5
       4: 00400713      li        a4, 0x4
       8: 84177057      msettm    zero, a4
       c: 84077057      msettn    zero, a4
      10: 84277057      msettk    zero, a4
      14: 21007757      vsetvli   a4, zero, 0x210
      18: 43e06057      vtzero    mt0
      1c: 00068063      beqz      a3, 0x1c <coral_gemm_i8_kloop+0x1c>
      20: cc087057      vsetivli  zero, 0x10, e8, m1, ta, ma
      24: cc087057      vsetivli  zero, 0x10, e8, m1, ta, ma
      28: 02050407      vle8.v    v8, (a0)
      2c: 02058487      vle8.v    v9, (a1)
      30: fff68693      addi      a3, a3, -0x1
      34: 01050513      addi      a0, a0, 0x10
      38: 01058593      addi      a1, a1, 0x10
      3c: 60007757      vsetvli   a4, zero, 0x600
      40: f28480f7      vtmms.tvv mt0, v8, v9
      44: fe0690e3      bnez      a3, 0x24 <coral_gemm_i8_kloop+0x24>
      48: cd027057      vsetivli  zero, 0x4, e32, m1, ta, ma
      4c: 52067027      vtse32    zero, (a2)
      50: 43c06057      vtdiscard
      54: 00008067      ret
```

ELF `.riscv.attributes` 自动携带：
`rv32i2p1_m2p0_f2p2_zicsr2p0_zmmul1p0_zve32x1p0_zvl32b1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3`。

## 5. 刻意破坏实验（Break-It Lab）：Sema `-verify` 与 Target Feature 门禁实测

在 `clang/test/Sema/riscv-zvt-builtins.c` 中，前端已通过两阶段 `-verify` 验证 8 类非法调用（而非拖到 SelectionDAG 崩溃）：
- **Sema 阶段（`-fsyntax-only -verify`，7 项）**：
  - `__riscv_zvt_vtzero(16)` → `argument value 16 is outside the valid range [0, 15]`
  - `__riscv_zvt_vtzero(dyn_tile)` → `argument to '__builtin_riscv_zvt_vtzero' must be a constant integer`
  - `__riscv_zvt_vtmms_tvv(16, a, b)` → `argument value 16 is outside the valid range [0, 15]`
  - `__riscv_zvt_vtmms_tvv(0, dyn_tile, b)` → `2nd argument must be a vector type (was 'int')`
  - `__riscv_zvt_vtmms_tvv(0, a, wide)` → `arguments are of different types ('vint8m1_t' vs 'vint32m1_t')`
  - `__riscv_zvt_vtmms_tvv(0, wide, wide)` → `2nd argument must be a vector type (was 'vint32m1_t')`
  - `__riscv_zvt_vtmv_t_v(0, dyn_tile)` → `2nd argument must be a vector type (was 'int')`
- **CodeGen 扩展门禁（`-DFEAT_ERR -emit-llvm -verify=feat`，1 项）**：
  - 在仅启用 `coral-rv32`（不含 `zvt64e`）时调用 `__builtin_riscv_zvt_vtle64(0, p)` → `'__builtin_riscv_zvt_vtle64' needs target feature zvt64e`（注意：Clang 对 `Builtins*.td` 中 `Features` 的检查在 `CodeGenFunction::checkTargetFeatures` 阶段触发，因此需用 `-emit-llvm`/`-S`/`-c` 而非 `-fsyntax-only` 验证）。

> **实战注意**：在裸机 `riscv32` 环境下编译含 `<riscv_vector.h>` 的 C 文件时，务必加 `-ffreestanding`，防止 Clang 内置 `<stdint.h>` 试图 `#include_next` 宿主机的 `/usr/include/stdint.h`。

## 6. 进阶思考（Deep Dive）

- 观察上面 `coral_gemm_i8_kloop` 反汇编中的第 `20` 与 `24` 行（两条相邻 `vsetivli zero, 0x10, e8, m1, ta, ma`）以及循环体内的 `vsetvli a4, zero, 0x600`：为什么 `RISCVInsertVSETVLI` 在循环体内反复切换 `vtype`？这正是第 5 章与第 6 章分析的核心优化空间！

下一节：直面 SelectionDAG 最经典的崩溃——定长向量 vs RVV 可伸缩向量的类型合法化 → [L03.2 SelectionDAG 类型合法化](02-type-legalizer-scalable-vs-fixed.md)。
