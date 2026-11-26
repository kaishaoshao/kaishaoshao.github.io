# L05.2 token 寄存器活跃期、非内联 __device__ 调用与每线程栈帧

把 `vx_split` 绑牢之后，紧接着要直面两个 GPU 后端深水区问题：
1. **寄存器分配（RA）时，`token` 寄存器在分支内被溢出（spill）到栈上安不安全？**
2. **当 `__device__` 辅助函数因为体积太大或 `-O0` 没有被内联时，在分歧分支内部发生 `call`（`jal`/`jalr`）会发生什么？**

## 一、`token` 虚拟寄存器的活跃期与安全溢出原理

看一段两层嵌套分歧：
```text
%tok1 = PseudoVXSplitBeq %c1, %exit     # %tok1 定义点
  ...（中间可能调用函数或做大量浮点计算，寄存器不够用，RA 决定把 %tok1 spill 到栈！）
  %tok2 = PseudoVXSplitBeq %c2, %exit   # %tok2 定义点
  ...
exit:
  VX_JOIN %tok2                         # %tok2 消费点
  VX_JOIN %tok1                         # %tok1 消费点
```

为什么在 Vortex 上 **RA 把 `%tok1` spill 到栈上是安全的**，但必须守住两条前提？
- **安全原因**：核对 [L00.3](../00-hardware-and-boot/03-boot-chain-and-vxbin.md) 的 `vx_start.S`，每个硬件 lane（`MHARTID`）都有**独立的私有栈帧**，且 `wctl_unit.cpp` 第 119 行把相同的 `stack_size` 写入了所有 lane 的 `rd`！因此，如果 `%tok1` 在分歧前被写入当前 lane 的栈槽 `sd a3, 24(sp)`，在汇合点 `%exit` 处活跃 lane 从各自栈槽 `ld a3, 24(sp)` 读回的值都是同一个 `stack_size`！
- **必须守住的两条前提**：
  1. **Spill 只能发生在 `PseudoVXSplitBeq` 定义之后、且在所有活跃 lane 仍覆盖汇合点读取 lane 的位置**——注意：`PseudoVXSplitBeq` 定义 `%tok1` 时，由于是 `isTerminator = 1`，**LLVM 的 `MachineVerifier` 要求 Terminator 定义的虚拟寄存器不能在同一个块内作为普通指令被后续插入 spill**！
     - **关键工程技巧**：在 LLVM MIR 中，**普通 `Terminator` 指令通常不应定义需要跨块存活的虚拟寄存器**（因为 RA 无法在 Terminator 之后、块尾之前插入 spill 指令）！
     - **两种合法工程解法**：
       - **解法 A（物理捆绑 `MachineInstrBundle`）**：在 `Post-RA` 之前用标准 `VX_SPLIT`（非 Terminator）定义 `%tok`（允许 RA 自由 spill `%tok`），在 `Post-RA` 调度前用 `finalizeBundle(MBB, SplitMI, BrMI)` 把 `VX_SPLIT` 和 `BEQ` 捆绑成不可拆分的硬件 bundle，发射前再拆包校验；
       - **解法 B（`Split` 定义在 Terminator 前 + 保留 `Pseudo` 仅做标记）**：`VX_SPLIT` 在正常位置定义 `%tok`，条件寄存器 `$cond` 单独冻结，并紧贴 `BEQ`。
     - **结论**：对照 LLVM 寄存器分配器（`RegAllocGreedy` / `RegAllocFast`）的真实约束，**解法 A（非 Terminator `VX_SPLIT` + Post-RA 捆绑/防插队 + 发射前 `VerifySIMTPass` 强校验）** 更贴合 LLVM RA 内部假设，不会触发 `MachineVerifier: Instruction after terminator` 断言！

## 二、非内联 `__device__` 函数调用：栈帧、寄存器与分歧继承

在 `-O0` 或递归/大型 helper 下，`__device__` 函数不会被内联，调用方会直接发出 `call _Z5twicei`：

```cpp
__device__ __attribute__((noinline)) int branchy_helper(int x) {
  if (x > 3) return x * 2;
  return x + 1;
}

__global__ void caller(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {                  // 外层分歧：IPDOM 栈深 0 -> 1
    out[i] = branchy_helper(i); // 在缩小后的 tmask 下进入 helper！
  }
}
```

逐层核对此时 Vortex 硬件发生的事：
1. **活跃掩码继承**：`caller` 执行 `jal ra, branchy_helper` 时，warp 的 `tmask` 保持为外层分歧后的子集（例如 lane 0..2 活跃、lane 3 关闭）；
2. **每线程私有栈与 Callee-Saved 寄存器**：进入 `branchy_helper` 后，RISC-V 标准序言 `addi sp, sp, -16; sd ra, 8(sp)` 只对活跃的 lane 0..2 执行；因为每个 lane 有独立 `sp`，不会踩坏 lane 3 的栈；
3. **Callee 内部的分歧叠加在 Caller 的 IPDOM 栈顶**：`branchy_helper` 内部执行 `vx_split` 时，硬件 IPDOM 栈深从 1 压到 2，返回 `token = 1`。因此 **`__device__` 函数也必须同样经过 `UnifyFunctionExitNodes` + `StructurizeCFG` + `RISCVVortexDivergencePass`**！如果 [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md) 只对带 `vortex-hip-kernel` 的函数运行 SIMT Pass 而漏掉了普通 `__device__` 函数，一旦 `branchy_helper` 不内联，整个分歧语义就彻底失效！
4. **收口修正**：在 `RISCVVortexDivergencePass` 中，正确的门控条件应当是**“当前 Subtarget 开启 `hasVendorXVortex()` 且函数非声明”**（覆盖模块内所有设备函数：既包括 `vortex-hip-kernel`，也包括非内联的 `__device__` 辅助函数），而 `RISCVVortexKEntryPass` 才只针对 `vortex-hip-kernel` 生成外部 `__vx_kentry_*` 入口！

## 三、硬件栈深与函数调用风险边界

| 风险点 | 根因 | 工程对策 |
|---|---|---|
| 深层递归 + 分歧 | 硬件 IPDOM 栈深度有限，溢出直接 `abort()` | 明确把设备侧递归划入不支持/受限范围，并在支持矩阵声明 |
| 漏对 `__device__` helper 跑 SIMT Pass | `-O2` 内联时碰巧全对，`-O0` 不内联立刻错 | SIMT Pass 覆盖所有 `+xvortex` 设备函数，不仅限 `vortex-hip-kernel` |
| 大型局部数组 `int tmp[4096]` 放私有栈 | 超出 `2^VX_MEM_STACK_LOG2_SIZE` 踩坏相邻 hart 的栈 | 关注 `llvm-objdump` 栈帧大小 `addi sp, sp, -N`，大缓冲改放 shared/global |

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 让 `isTerminator = 1` 的伪指令输出跨块虚拟寄存器并送进 `RegAllocGreedy` | 触发 `MachineVerifier` 报错或无法在 Terminator 后插入 spill |
| `RISCVVortexDivergencePass` 只检查 `hasFnAttribute("vortex-hip-kernel")` | `-O0` 下非内联 `__device__` helper 的 `if` 全漏 `vx_split`/`vx_join` |
| 只在 `-O2` 测试带 `__device__` helper 的 kernel | helper 被内联掩盖了跨函数 SIMT bug |

## 这一节的产出

- 明确 `RegAllocGreedy` 与 Terminator 输出寄存器的真实冲突及 `Post-RA` 捆绑对策。
- 修正 SIMT Pass 的作用范围：覆盖所有 `+xvortex` 设备函数（含 `__device__` helper），并通过 `-O0` 非内联 helper 用例验收。

---

[上一节 · L05.1](01-pseudo-split-branch.md) · [本章目录](README.md) · [下一节 · L05.3](03-machine-branch-and-zicond.md)
