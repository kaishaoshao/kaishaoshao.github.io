# L06.2 块内屏障 vx_bar（0xCD0/0xCD2）的三层语义与防重排建模

`__syncthreads()` 看似只有一行代码，在编译器后端里必须同时守住**三层完全独立的语义**——漏掉任何一层，小规模单 warp 都可能碰巧通过，一到 4 warp 跨块或 `-O2` 优化就会暴露出极难排查的竞争 Bug：

| 语义层 | 谁负责 | 编译器建模手段 | 漏了的后果 |
|---|---|---|---|
| 1. 执行汇合 | Vortex 硬件 `vx_bar` | `rs1 = csrr(0xCD0)`（本 CTA 独享 `bar_id`）、`rs2 = csrr(0xCD2)`（本 CTA `num_warps`） | 多个 CTA 同 core 运行时撞在 `bar_id=0` 死锁；或 warp 数传错导致提前放行 |
| 2. 内存可见性 | Vortex LMEM / dcache 硬件 | 确认 LMEM 写入经 `vx_bar` 后对同 CTA 其他 warp 可见；global 访存按需配 `fence rw, rw` | 读到旧缓存值 |
| 3. 编译器防重排 | LLVM IR + MIR 调度器 | **IR**：`IntrConvergent` + `IntrHasSideEffects` + **严禁 `IntrNoMem`**；**MIR**：`mayLoad=1, mayStore=1, hasSideEffects=1` | O2 下 GVN/LICM/MachineScheduler 把 `lw` 提到 `vx_bar` 之前 |

## 一、LLVM 23 完整建模代码（拟实现）

**1. Intrinsic（`llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td`）**：

```tablegen
let TargetPrefix = "riscv" in {
  def int_riscv_vortex_cta_id        : VortexCSRIntrinsic; // 0xCD0 (uniform)
  def int_riscv_vortex_cta_size      : VortexCSRIntrinsic; // 0xCD2 (uniform)
  def int_riscv_vortex_cta_lmem_addr : VortexCSRIntrinsic; // 0xCDF (uniform)

  // 关键：不写 IntrNoMem（默认 memory(readwrite)），确保 IR 优化器绝不把任何
  // load/store 跨过本屏障重排；同时带 IntrConvergent 禁止 CFG 优化把屏障复制进分支！
  def int_riscv_vortex_barrier
      : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty],
                  [IntrConvergent, IntrHasSideEffects]>;
}
```

**2. ISel 模式（`llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td`，`VX_BAR` 已在 L02.2 定义且带 `mayLoad=1, mayStore=1`）**：

```tablegen
let Predicates = [HasVendorXVortex, IsRV64] in {
  def : Pat<(i64 (int_riscv_vortex_cta_id)),        (CSRRS 0xCD0, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_size)),      (CSRRS 0xCD2, (XLenVT X0))>;
  def : Pat<(i64 (int_riscv_vortex_cta_lmem_addr)), (CSRRS 0xCDF, (XLenVT X0))>;
  def : Pat<(int_riscv_vortex_barrier GPR:$bar_id, GPR:$num_warps),
            (VX_BAR GPR:$bar_id, GPR:$num_warps)>;
}
```

## 二、为什么必须读 `0xCD0`（`CTA_ID`）而不是硬编码 `bar_id = 0`？

核对 `vortex/sw/kernel/include/vx_spawn2.h` 第 150 行：
```cpp
#define __syncthreads() vx_barrier(get_local_group_id(), get_num_sub_groups())
```
当一个 core 同时驻留 2 个 CTA（比如 `block=8` 占 2 个 warp，一个 4-warp core 可以并发跑 2 个 CTA）时，如果两个 CTA 都把 `bar_id` 写死成 `0`，它们会互相撞在同一个硬件屏障槽上发生伪唤醒或死锁！读取 `VX_CSR_CTA_ID (0xCD0)` 保证每个 CTA 自动使用独立的屏障 ID。

## 三、`lit / FileCheck` 回归：强验 `-O2` 防重排与防分支复制

```llvm
; llvm/test/CodeGen/RISCV/xvortex-barrier-order.ll
; RUN: opt -mtriple=riscv64 -mcpu=vortex -passes='default<O2>' -S < %s \
; RUN:   | llc -mtriple=riscv64 -mcpu=vortex -O2 | FileCheck %s

declare i64 @llvm.riscv.vortex.cta.id()
declare i64 @llvm.riscv.vortex.cta.size()
declare void @llvm.riscv.vortex.barrier(i64, i64)

define i32 @no_reorder_across_bar(ptr %lmem, i32 %val) "vortex-hip-kernel" {
; CHECK-LABEL: no_reorder_across_bar:
; CHECK:       sw a1, 0(a0)
; CHECK-DAG:   csrr [[ID:[a-z0-9]+]], 3280
; CHECK-DAG:   csrr [[SZ:[a-z0-9]+]], 3282
; CHECK:       vx_bar [[ID]], [[SZ]]
; CHECK:       lw a0, 4(a0)
  ; 如果误标了 IntrNoMem，O2 GVN/调度器会把下面 lw 挪到 sw 或 vx_bar 之前！
  store i32 %val, ptr %lmem, align 4
  %id = call i64 @llvm.riscv.vortex.cta.id()
  %sz = call i64 @llvm.riscv.vortex.cta.size()
  call void @llvm.riscv.vortex.barrier(i64 %id, i64 %sz)
  %p1 = getelementptr inbounds i32, ptr %lmem, i64 1
  %r = load i32, ptr %p1, align 4
  ret i32 %r
}
```

## 四、Shared 可见性、Global 可见性与 `__threadfence*()` 映射

| HIP 同步原语 | 推荐 LLVM IR 映射 | 最终 RV64 汇编 | 作用范围 |
|---|---|---|---|
| `__syncthreads()` | `fence seq_cst`（若测出 dcache 需排空）+ `vx_bar(0xCD0, 0xCD2)` | `(fence rw, rw); csrr; csrr; vx_bar` | 块内全部 warp 执行汇合 + 访存可见 |
| `__threadfence_block()` | `fence acq_rel`（或 `fence rw, rw`） | `fence rw, rw` | 仅内存可见性，**不阻塞**其他 warp |
| `__threadfence()` | `fence seq_cst` | `fence rw, rw` | 跨 core / 全局内存可见性（不阻塞执行） |

在 SimX 上验证完 shared 互写互读后，把同一段测试缓冲换成 global memory 再测一次：如果硬件 `vx_bar` 仅同步 warp 执行流而 dcache 写缓冲仍需显式排空，则在 `__syncthreads()` 的 `vx_bar` 之前保留 `fence rw, rw`，确保块内对 shared 和 global 的写入都对屏障后的其他 warp 可见。配套回归模板见 [`examples/l06/barrier-order.ll`](../../examples/l06/barrier-order.ll)：

```bash
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/llvm/test/CodeGen/RISCV/xvortex-barrier-order.ll
```

## 常见反例

| 反例 | 为什么致命 |
|---|---|
| `int_riscv_vortex_barrier` 误加 `IntrNoMem` | `-O2` 下读被提到屏障前，或相同地址的写后读被 GVN 直接转发旧值 |
| 硬编码 `bar_id = 0` | 单 CTA 测全绿，多 CTA 并发驻留同一 core 时死锁或错唤醒 |
| 用 `__threadfence()`（纯 `fence rw, rw`）顶替 `__syncthreads()` | 只保内存序不阻塞执行流，消费者 warp 抢跑读脏值 |
| 把 `__syncthreads()` 放进 divergent `if` 分支内 | 部分 warp 永不到达，SimX 直接卡死直到 `timeout` |

## 这一节的产出

- `VX_BAR` 与 `0xCD0`/`0xCD2` 完整建模代码、防 `-O2` 重排 `lit` 测试与三层语义验收规范。

---

[上一节 · L06.1](01-shared-mem-and-addrspace.md) · [本章目录](README.md) · [下一节 · L06.3](03-atomics-and-globals.md)
