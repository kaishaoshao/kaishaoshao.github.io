# L04.1 CTA 坐标 CSR Intrinsic 与 LLVM 23 ValueUniformity 分析

SIMT 编译器做的第一项静态分析叫 **Uniformity Analysis（一致性/分歧分析）**：回答 IR 中每一个 SSA 值在同一个 4-lane warp 内是否对所有活跃 lane 恒等。如果一个条件分支的条件是 **uniform**（比如 `for (int k = 0; k < K; ++k)`），所有 lane 走同一条路，**不需要**插 `vx_split`/`vx_join`；只有条件是 **divergent**（如 `if (i < n)`）才必须走硬件 IPDOM 栈。

## 一、LLVM 23 `GenericUniformityInfo` 的工作原理

LLVM 23 在 `llvm/include/llvm/ADT/GenericUniformityImpl.h` 与 `llvm/Analysis/UniformityAnalysis.h` 中实现了通用的不动点数据流分析，核心传播规则只有三条：
1. **源头查询**：对每条指令调用目标的 `TTI.getValueUniformity(V)`；若返回 `ValueUniformity::NeverUniform`，直接标为 `DIVERGENT`；若返回 `AlwaysUniform`，强制标为 uniform；
2. **数据依赖传染（Data Dependence）**：普通算术/地址指令返回 `Default`——只要任意一个操作数是 `DIVERGENT`，结果立刻传染成 `DIVERGENT`（例如 `blockIdx.x * blockDim.x + threadIdx.x` 中，前两项 uniform，加上 `threadIdx.x` 后整体变为 divergent）；
3. **同步/控制依赖传染（Sync Dependence）**：一旦某个条件分支 `br i1 %div_cond` 是 divergent，其汇合块（IPDOM）里的 `PHI` 节点即便两个来边都是常量（如 `phi i32 [1, %then], [2, %else]`），也会因**不同 lane 来自不同前驱块**而被标为 `DIVERGENT`！

## 二、为什么必须用 CSR Intrinsic 而不是裸 `asm("csrr ...")`

如果直接在头文件写 `__asm__("csrr %0, 0xCD3" : "=r"(v))`，在 `UniformityAnalysis` 眼里它只是一条不透明内联汇编，无法区分 `0xCD3`（`threadIdx.x`，divergent）和 `0xCD6`（`blockIdx.x`，uniform）。改用专属 Intrinsic 就能精确告诉分析器每一枚 CSR 的一致性语义。

### 修改文件 1：`llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td`

```tablegen
let TargetPrefix = "riscv" in {
  class VortexCSRIntrinsic
      : Intrinsic<[llvm_i64_ty], [], [IntrNoMem, IntrSpeculatable]>;

  // Divergent 线程坐标（0xCD3..0xCD5）与 lane ID（0xCC0）
  def int_riscv_vortex_cta_tid_x : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_tid_y : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_tid_z : VortexCSRIntrinsic;
  def int_riscv_vortex_thread_id : VortexCSRIntrinsic;

  // Uniform CTA 坐标与维度（0xCD6..0xCDE）：单次 CTA 内稳定，严禁跨 launch 缓存
  def int_riscv_vortex_cta_bid_x  : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_bid_y  : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_bid_z  : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_bdim_x : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_bdim_y : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_bdim_z : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_gdim_x : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_gdim_y : VortexCSRIntrinsic;
  def int_riscv_vortex_cta_gdim_z : VortexCSRIntrinsic;

  // ACTIVE_THREADS（0xCC4）：随分支变化，绝不能加 IntrNoMem / IntrSpeculatable
  def int_riscv_vortex_active_threads
      : Intrinsic<[llvm_i64_ty], [], [IntrConvergent]>;
}
```

### 修改文件 2：`llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td`

核对 `RISCVInstrInfo.td` 第 2297 行 `CSRRS` 用法，将 14 枚 Intrinsic 直接映射为 `csrr`（即 `CSRRS imm, X0`）：

```tablegen
let Predicates = [HasVendorXVortex, IsRV64] in {
  def : Pat<(i64 (int_riscv_vortex_thread_id)),      (CSRRS 0xCC0, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_active_threads)), (CSRRS 0xCC4, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_tid_x)),      (CSRRS 0xCD3, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_tid_y)),      (CSRRS 0xCD4, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_tid_z)),      (CSRRS 0xCD5, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_bid_x)),      (CSRRS 0xCD6, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_bid_y)),      (CSRRS 0xCD7, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_bid_z)),      (CSRRS 0xCD8, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_bdim_x)),     (CSRRS 0xCD9, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_bdim_y)),     (CSRRS 0xCDA, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_bdim_z)),     (CSRRS 0xCDB, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_gdim_x)),     (CSRRS 0xCDC, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_gdim_y)),     (CSRRS 0xCDD, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_gdim_z)),     (CSRRS 0xCDE, (XLenVT X0))>;
}
```

### 修改文件 3：`llvm/lib/Target/RISCV/RISCVTargetTransformInfo.h` 与 `.cpp`

**LLVM 23 精确 API**（`llvm/Analysis/TargetTransformInfo.h` 第 511–522 行）：重写 `hasBranchDivergence` 与 `getValueUniformity`（注意私有栈 `AllocaInst` 也必须返回 `NeverUniform`！因为 [L00.3](../00-hardware-and-boot/03-boot-chain-and-vxbin.md) 已证实每个 hart 的 `sp` 地址不同）：

```cpp
// llvm/lib/Target/RISCV/RISCVTargetTransformInfo.h
bool hasBranchDivergence(const Function *F = nullptr) const override;
ValueUniformity getValueUniformity(const Value *V) const override;

// llvm/lib/Target/RISCV/RISCVTargetTransformInfo.cpp
bool RISCVTTIImpl::hasBranchDivergence(const Function *F) const {
  if (!ST->hasVendorXVortex())
    return false;
  return !F || !F->isDeclaration();
}

ValueUniformity RISCVTTIImpl::getValueUniformity(const Value *V) const {
  if (!ST->hasVendorXVortex())
    return ValueUniformity::AlwaysUniform;

  // 每 hart 独立栈（vx_start.S 按 MHARTID 切分 sp），因此 alloca 地址天然逐 lane 不同！
  if (isa<AllocaInst>(V))
    return ValueUniformity::NeverUniform;

  if (const auto *II = dyn_cast<IntrinsicInst>(V)) {
    switch (II->getIntrinsicID()) {
    case Intrinsic::riscv_vortex_cta_tid_x:
    case Intrinsic::riscv_vortex_cta_tid_y:
    case Intrinsic::riscv_vortex_cta_tid_z:
    case Intrinsic::riscv_vortex_thread_id:
    case Intrinsic::riscv_vortex_shfl_up:
    case Intrinsic::riscv_vortex_shfl_down:
    case Intrinsic::riscv_vortex_shfl_bfly:
    case Intrinsic::riscv_vortex_shfl_idx:
      return ValueUniformity::NeverUniform;
    case Intrinsic::riscv_vortex_cta_bid_x:
    case Intrinsic::riscv_vortex_cta_bid_y:
    case Intrinsic::riscv_vortex_cta_bid_z:
    case Intrinsic::riscv_vortex_cta_bdim_x:
    case Intrinsic::riscv_vortex_cta_bdim_y:
    case Intrinsic::riscv_vortex_cta_bdim_z:
    case Intrinsic::riscv_vortex_cta_gdim_x:
    case Intrinsic::riscv_vortex_cta_gdim_y:
    case Intrinsic::riscv_vortex_cta_gdim_z:
    case Intrinsic::riscv_vortex_cta_id:
    case Intrinsic::riscv_vortex_cta_size:
    case Intrinsic::riscv_vortex_cta_lmem_addr:
    case Intrinsic::riscv_vortex_active_threads:
    case Intrinsic::riscv_vortex_vote_all:
    case Intrinsic::riscv_vortex_vote_any:
    case Intrinsic::riscv_vortex_vote_uni:
    case Intrinsic::riscv_vortex_vote_ballot:
      return ValueUniformity::AlwaysUniform; // 同 CTA/warp 内所有活跃 lane 恒等！
    default:
      break;
    }
  }
  // 原子操作（atomicrmw / cmpxchg）的返回值每 lane 不同，默认由 LLVM GenericUniformity 处理或保守标 NeverUniform
  if (isa<AtomicRMWInst>(V) || isa<AtomicCmpXchgInst>(V))
    return ValueUniformity::NeverUniform;

  return ValueUniformity::Default;
}
```

留意上面两处极其体现深度的细节：
1. **`AllocaInst` 判为 `NeverUniform`**：否则从私有栈 `alloca` load 出来的局部数组元素会被误判为 uniform；
2. **`vx_vote_*` 判为 `AlwaysUniform`**：投票结果对同一 warp 内所有活跃 lane 恒等，因此 `if (vx_vote_all(p))` 是 uniform 分支，可直接省掉 `vx_split`/`vx_join`！

## 三、`lit / FileCheck` 回归与坐标置换验证

```llvm
; llvm/test/CodeGen/RISCV/xvortex-uniformity.ll
; RUN: opt -mtriple=riscv64 -mcpu=vortex -passes='print<uniformity>' -disable-output < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=UNI
; RUN: llc -mtriple=riscv64 -mcpu=vortex < %s | FileCheck %s --check-prefix=ASM

declare i64 @llvm.riscv.vortex.cta.tid.x()
declare i64 @llvm.riscv.vortex.cta.bid.x()
declare i64 @llvm.riscv.vortex.cta.bdim.x()

define void @vecadd_idx(ptr %out, i64 %n) "vortex-hip-kernel" {
; UNI-NOT: DIVERGENT: %bid
; UNI-NOT: DIVERGENT: %bdim
; UNI-NOT: DIVERGENT: %base
; UNI:     DIVERGENT: %tid = call i64 @llvm.riscv.vortex.cta.tid.x()
; UNI:     DIVERGENT: %gid = add i64 %base, %tid
; UNI:     DIVERGENT: %cmp = icmp slt i64 %gid, %n
; UNI:     DIVERGENT: br i1 %cmp
; ASM-LABEL: vecadd_idx:
; ASM-DAG:   csrr {{[a-z0-9]+}}, 3283
; ASM-DAG:   csrr {{[a-z0-9]+}}, 3286
; ASM-DAG:   csrr {{[a-z0-9]+}}, 3289
entry:
  %tid = call i64 @llvm.riscv.vortex.cta.tid.x()
  %bid = call i64 @llvm.riscv.vortex.cta.bid.x()
  %bdim = call i64 @llvm.riscv.vortex.cta.bdim.x()
  %base = mul i64 %bid, %bdim
  %gid = add i64 %base, %tid
  %cmp = icmp slt i64 %gid, %n
  br i1 %cmp, label %then, label %exit
then:
  %p = getelementptr inbounds i32, ptr %out, i64 %gid
  store i32 42, ptr %p, align 4
  br label %exit
exit:
  ret void
}
```

## 常见反例

| 反例 | 为什么致命 |
|---|---|
| 忘记把 `AllocaInst` 判为 `NeverUniform` | 局部数组 `int tmp[4]; if (tmp[0] > 0)` 被误判为 uniform 分支，漏插 `vx_split` |
| 忘记把 `AtomicRMWInst` 判为 `NeverUniform` | 动态队列 `int ticket = atomicAdd(cnt, 1); if (ticket < N)` 被误判为 uniform |
| 实测坐标时只用 `block=4` 或只写 `out[i]=i` | `block=4` 抓不到 `0xCC0`/`0xCD3` 混用；`out[i]=i` 抓不到置换（必须用 `block=8` 与非对称二维坐标） |

## 这一节的产出

- `IntrinsicsRISCVXVortex.td`、`RISCVTargetTransformInfo.cpp` 完整实现与 `xvortex-uniformity.ll` 回归测试。

---

[上一节 · L03.3](../03-kernel-abi-and-image/03-link-vxbin-and-sdk.md) · [本章目录](README.md) · [下一节 · L04.2](02-structurize-cfg-walkthrough.md)
