# L02.3 从 Intrinsic、Clang Builtin 到 SelectionDAG 指令选择

MC 层通了只代表“汇编器认识这条指令”（四层里的第 3 层）。这一节完整演示**第 4 层（编译器自动生成）**的标准流水线——从 `IntrinsicsRISCVXVortex.td` → Clang `BuiltinsRISCV.td` → `TargetBuiltins/RISCV.cpp` → SelectionDAG `Pat` → `llvm-lit` 回归，并给出全书唯一的 **ISA 覆盖矩阵** 与 **标准扩展开关流程**。

## 一、四层流水线实战样板：端到端接通 `vx_vote_all`（拟实现）

为什么选 `vx_vote_all`？它已在 SimX `decode.cpp`（第 1 层）和 `vx_intrinsics.h`（第 2 层）中就绪，且 [L02.2](02-mc-custom-isa.md) 已给出其 MC 定义（第 3 层），正好用来走通第 4 层：

### 1. 定义 LLVM IR Intrinsic

新建 `llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td`，并在 `llvm/include/llvm/IR/IntrinsicsRISCV.td` 末尾 `include "llvm/IR/IntrinsicsRISCVXVortex.td"`：

```tablegen
// llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td
let TargetPrefix = "riscv" in {
  // RV64 下 GPR 合法类型是 i64 (XLenVT)，因此用 llvm_anyint_ty 并在 RV64 绑定 i64
  // 必须带 IntrConvergent：结果依赖当前活跃 lane 集合，严禁跨分支外提
  def int_riscv_vortex_vote_all
      : Intrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                  [IntrNoMem, IntrConvergent]>;
}
```

### 2. SelectionDAG 指令选择模式

在 `llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td` 追加：

```tablegen
let Predicates = [HasVendorXVortex, IsRV64] in {
  def : Pat<(i64 (int_riscv_vortex_vote_all GPR:$rs1)),
            (VX_VOTE_ALL GPR:$rs1)>;
}
```

**RV64 类型合法化陷阱**：如果在 Intrinsic 里把参数/返回写死为 `llvm_i32_ty`，SelectionDAG 在 RV64 上会把 `i32` 提升（Promote）为 `i64`，导致 `Pat<(i32 (int_... GPR:$rs1)), ...>` 直接无法编译或无法匹配！用 `i64`（匹配 `XLenVT`）即可一步零开销选中 `VX_VOTE_ALL`。

### 3. Clang 内建声明与 CodeGen 发射（含全书 20 个设备内建完整清单）

修改 `clang/include/clang/Basic/BuiltinsRISCV.td`（**不加 `Const` 属性**，防止前端把 `vote`/`cta`/`barrier` 当成可跨分支折叠的纯函数；下面一次性列出 [`examples/include/vortex_hip_device_runtime.h`](../../examples/include/vortex_hip_device_runtime.h) 用到的全部 **20 个**内建，后续第 4、6 章直接复用）：

```tablegen
// clang/include/clang/Basic/BuiltinsRISCV.td
let Attributes = [NoThrow] in {
  // ---- 第 4 章：12 个 CTA 坐标 CSR ----
  def vortex_cta_tid_x  : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_tid_y  : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_tid_z  : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_bid_x  : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_bid_y  : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_bid_z  : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_bdim_x : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_bdim_y : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_bdim_z : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_gdim_x : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_gdim_y : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_gdim_z : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  // ---- 第 6 章：块内屏障 + Warp 投票与洗牌 ----
  def vortex_cta_id      : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_cta_size    : RISCVBuiltin<"uint64_t()", "xvortex,64bit">;
  def vortex_barrier     : RISCVBuiltin<"void(uint64_t, uint64_t)", "xvortex,64bit">;
  def vortex_vote_all    : RISCVBuiltin<"uint64_t(uint64_t)", "xvortex,64bit">;
  def vortex_vote_any    : RISCVBuiltin<"uint64_t(uint64_t)", "xvortex,64bit">;
  def vortex_vote_ballot : RISCVBuiltin<"uint64_t(uint64_t)", "xvortex,64bit">;
  def vortex_shfl_down   : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)", "xvortex,64bit">;
  def vortex_shfl_bfly   : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)", "xvortex,64bit">;
}
```

修改 `clang/lib/CodeGen/TargetBuiltins/RISCV.cpp`，在 `CodeGenFunction::EmitRISCVBuiltinExpr` 的 `switch (BuiltinID)` 中一次性分发上述全部 20 个内建（分两类：带类型重载的 `vote_all` 与固定 `i64` 签名的其余 19 个）：

```cpp
// clang/lib/CodeGen/TargetBuiltins/RISCV.cpp (EmitRISCVBuiltinExpr)
case RISCV::BI__builtin_riscv_vortex_vote_all: {
  llvm::Function *F =
      CGM.getIntrinsic(llvm::Intrinsic::riscv_vortex_vote_all, {ResultType});
  return Builder.CreateCall(F, Ops);
}
#define VX_MAP_INTR(BI_NAME, INTR_NAME)                                        \
  case RISCV::BI__builtin_riscv_vortex_##BI_NAME: {                            \
    llvm::Function *F =                                                        \
        CGM.getIntrinsic(llvm::Intrinsic::riscv_vortex_##INTR_NAME);           \
    return Builder.CreateCall(F, Ops);                                         \
  }
VX_MAP_INTR(cta_tid_x,   cta_tid_x)
VX_MAP_INTR(cta_tid_y,   cta_tid_y)
VX_MAP_INTR(cta_tid_z,   cta_tid_z)
VX_MAP_INTR(cta_bid_x,   cta_bid_x)
VX_MAP_INTR(cta_bid_y,   cta_bid_y)
VX_MAP_INTR(cta_bid_z,   cta_bid_z)
VX_MAP_INTR(cta_bdim_x,  cta_bdim_x)
VX_MAP_INTR(cta_bdim_y,  cta_bdim_y)
VX_MAP_INTR(cta_bdim_z,  cta_bdim_z)
VX_MAP_INTR(cta_gdim_x,  cta_gdim_x)
VX_MAP_INTR(cta_gdim_y,  cta_gdim_y)
VX_MAP_INTR(cta_gdim_z,  cta_gdim_z)
VX_MAP_INTR(cta_id,      cta_id)
VX_MAP_INTR(cta_size,    cta_size)
VX_MAP_INTR(barrier,     barrier)
VX_MAP_INTR(vote_any,    vote_any)
VX_MAP_INTR(vote_ballot, vote_ballot)
VX_MAP_INTR(shfl_down,   shfl_down)
VX_MAP_INTR(shfl_bfly,   shfl_bfly)
#undef VX_MAP_INTR
```

### 4. `lit / FileCheck` 回归（`llvm/test/CodeGen/RISCV/xvortex-vote.ll`）

```llvm
; RUN: llc -mtriple=riscv64 -mcpu=vortex -verify-machineinstrs < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.vote.all.i64(i64)

define i64 @test_vote_all(i64 %pred) {
; CHECK-LABEL: test_vote_all:
; CHECK:       vx_vote_all a0, a0
; CHECK-NEXT:  ret
  %r = call i64 @llvm.riscv.vortex.vote.all.i64(i64 %pred)
  ret i64 %r
}
```

后续第 4 章的 CTA CSR（`CSRRS`）、第 5 章的 `vx_split`/`vx_join`、第 6 章的 `vx_bar` / `vx_vote_*` / `vx_shfl_*`，**100% 复用这同一套 4 步模板**。配套完整 `.ll` 模板见 [`examples/l02/xvortex-intrinsics.ll`](../../examples/l02/xvortex-intrinsics.ll)。

### 本节完整补丁清单与单测命令

| 序号 | 文件路径 | 修改要点 |
|---|---|---|
| 1 | `llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td` | 新建：定义 `int_riscv_vortex_*`（带 `IntrConvergent`） |
| 2 | `llvm/include/llvm/IR/IntrinsicsRISCV.td` | 文件末尾追加 `include "llvm/IR/IntrinsicsRISCVXVortex.td"` |
| 3 | `llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td` | 追加 SelectionDAG `Pat<(i64 (int_...)), (VX_...)>` |
| 4 | `clang/include/clang/Basic/BuiltinsRISCV.td` | 追加 `RISCVBuiltin`（注意**不加** `Const`） |
| 5 | `clang/lib/CodeGen/TargetBuiltins/RISCV.cpp` | `EmitRISCVBuiltinExpr` 中分发 `BI__builtin_riscv_vortex_*` |
| 6 | `llvm/test/CodeGen/RISCV/xvortex-vote.ll` | `llc -mtriple=riscv64 -mcpu=vortex -verify-machineinstrs` 回归 |

```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 --target clang llc FileCheck
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/llvm/test/CodeGen/RISCV/xvortex-vote.ll
```

## 二、全书 ISA 覆盖矩阵（单一事实源，按当前实测结算）

### 清单一：标准 RV64 扩展

| 扩展 | 作用 | 默认配置（`VX_config.toml`） | 当前状态 |
|---|---|---|---|
| I / M / F / D | 整数、乘除、单双精度浮点 | 开（`lp64d` 要求 D） | **支持**（LLVM 上游 + L03 实测） |
| Zicsr / Zifencei | CSR 读写与指令同步 | 开 | **支持**（第 4/6 章用于 CTA CSR） |
| Zicond | 条件置零 `czero.*` | 开（`VX_CFG_EXT_ZICOND_ENABLE=true`） | **支持**（第 5 章防 select 展开分支） |
| **A** | 原子（`amoadd.w` 等） | **默认关**（注：参考 `common.mk` 含 A） | **部分**（LLVM 可生成，需独立 A-enabled SimX 构建，见 [L06.3](../06-memory-and-sync/03-atomics-and-globals.md)） |
| **C** | 16 位压缩编码 | **默认关** | **未做**（编码型扩展，开启需同步核对 2B 对齐与 `vx_start.S` `.option norvc` 窗口） |
| Zacas / Zfhmin | 原子 CAS / FP16 转换 | 默认关 | **未做** |
| V (RVV) / RV32 | 向量扩展 / 32 位模式 | 范围外 | **不支持**（编译期拒绝） |

### 清单二：Vortex 自定义指令（`CUSTOM0 = 0x0b`）

| funct7 | funct3 | 指令 | 计划落点 | 当前四层状态（实测现状） |
|---|---|---|---|---|
| `0` | `0` | `vx_tmc` | [L02.2](02-mc-custom-isa.md) | **部分**：设备/SDK/MC 已验，缺第 4 层（编译器生成）；执行由参考 startup 触发 |
| `0` | `1` | `vx_wspawn` | — | **未做**（KMU 架构下不靠 kernel 调） |
| `0` | `2` | `vx_split` / `vx_split_n` | [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md) / [L05.1](../05-simt-isel-and-mir/01-pseudo-split-branch.md) | **未做**（设备与 SDK 已有，MC 与 Pass 待实现） |
| `0` | `3` | `vx_join` | 同上 | **未做** |
| `0` | `4` | `vx_bar` | [L06.2](../06-memory-and-sync/02-barrier-and-memory-order.md) | **未做** |
| `0` | `5` | `vx_pred` / `vx_pred_n` | [L02.2](02-mc-custom-isa.md) / [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md)（divergent 循环掩码） | **未做**（设备与 SDK 已有，MC 与循环 Pass 待合入） |
| `0` | `6` | `vx_bar.arrive/wait` | — | **未做** |
| `0` | `7` | `vx_wsync` | — | **未做**（当前由 `vx_start.S` 触发） |
| `1` | `0..3` | `vx_vote_{all,any,uni,ballot}` | 本节样板 / [L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md) | **未做**（设备与 SDK 已有，待合入代码） |
| `1` | `4..7` | `vx_shfl_{up,down,bfly,idx}` | [L02.2](02-mc-custom-isa.md) / [L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md) | **未做**（SimX `alu_unit.cpp` 已实现，MC 与内建待合入） |
| `CUSTOM2` | `0` | TFU `vx_{rcp,rsqrt,ex2,lg2,sinpi,cospi,tanh}f` | [L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md)（可选快路径） | **未做**（默认 `VX_CFG_EXT_TFU_ENABLE=false`，默认走裸机 `libm`） |
| — | — | TCU / DXA / 纹理光追 | 范围外/默认关 | **未做 / 不支持** |

## 三、开启默认关闭标准扩展（如 A/C）的三端对齐流程

打开标准扩展必须让三处严格一致：**编译器 `-march` → 对象 `llvm-readelf -A` → 独立构建的 SimX `VX_config.toml`**（同时用 `llvm-readelf -A old_lib.a` 检查复用的参考静态库是否混带旧扩展声明）。默认策略保持**默认保守、显式开启**，避免放宽默认 ISA 后污染既有基线结论。

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| `llvm-mc` 认识 `vx_tmc` 就把覆盖矩阵标成“支持” | 缺第 4 层，必须诚实标为“部分” |
| 用 `.insn` 发出指令编码就宣称支持 | 四层一层都没过，且绕过 feature 门控 |
| 在 `BuiltinsRISCV.td` 给 `vortex_vote_all` 错加 `Const` | O2 下跨分支 CSE，导致读到错误活跃掩码 |
| 复用参考 `common.mk`（含 A）跑通 demo 就推断默认 SimX 已开 A | 两者配置不同，必须对照 `VX_config.toml` |

## 这一节的产出

- `vx_vote_all` 的完整四层代码模板与 `lit` 测试。
- 全书统一的 ISA 覆盖矩阵（精确区分支持/部分/未做/不支持）。

下一章 [L03.1 独立 ELF 执行、check_store42.S 解剖与故障定位](../03-kernel-abi-and-image/01-standalone-elf.md)把这一节产出的 `store42.o` 变成能独立启动的 ELF。

---

[上一节 · L02.2](02-mc-custom-isa.md) · [本章目录](README.md) · [下一节 · L03.1](../03-kernel-abi-and-image/01-standalone-elf.md)
