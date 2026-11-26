# L08.2 Vortex SimX Debug Trace 与反汇编联动排错：IPDOM 失衡、屏障死锁与栈溢出

编译、链接、`VerifySIMTPass` 全过了，结果一放进 Vortex SimX 跑起来却遇到**死锁超时**、`abort()` 或**数据算错**——这时候就需要把视角从 LLVM 切到硬件模拟器，把 **SimX 的逐指令 Trace（PC、warp ID、`tmask`、指令助记符）** 直接对回 **`llvm-objdump` 反汇编与源码行号**。

## 一、如何打开 Vortex SimX 的 Debug Trace（核对本机源码）

核对本机 `/home/kaikai/vortex-word/vortex/sim/simx/Makefile`（第 131 行）与 `sim/simx/debug.h`（第 16～62 行）：
- SimX 使用编译期宏 `DT(lvl, expr)` 控制输出，级别由 `VX_DBG_DEBUG_LEVEL` 决定；
- **Level 1～2**：仅输出设备配置与高层调度事件；
- **Level 3**（默认调试级别，最实用）：输出 `core.cpp` 中每条指令的 `pipeline schedule`、`pipeline decode`、`pipeline issue`、`pipeline commit`（含 PC、warp ID、`tmask` 与指令内容），以及 `icache-req`/`icache-rsp`；
- **Level 4**：额外输出 `ibuffer-stall` 等细粒度停顿日志（体量极大，仅在查流水线死锁时开启）。

推荐在独立的 `build64-debug` 目录构建带 Debug Trace 的 SimX，避免污染正常高速回归目录：

```bash
# 在独立目录构建 DEBUG=3 版 SimX（核对 sim/simx/Makefile: CXXFLAGS += -g -O0 -DVX_DBG_DEBUG_LEVEL=$(DEBUG)）
make -C /home/kaikai/vortex-word/vortex/build64/sim/simx DEBUG=3 -j4
# 或者运行前将输出重定向到文件（千万不要让几十万行 trace 直接刷爆终端！）
VORTEX_DRIVER=simx timeout 30s ./host_app > simx_trace.log 2>&1
```

## 二、把 SimX Trace 里的 PC 一键对回反汇编与源码行号

编译设备代码时加上 `-gline-tables-only`（只生成行号表，不改变任何优化和机器码布局），然后用本仓库提供的 [`examples/l08/trace_correlate.py`](../../examples/l08/trace_correlate.py) 自动把 `simx_trace.log` 中的每一条 `PC=0x180000...` 标注出函数名、偏移与反汇编指令：

```bash
# 1) 生成带符号的反汇编快照
/home/kaikai/vortex-word/build/llvm/bin/llvm-objdump -d -l ./kernel.elf > kernel.dis

# 2) 用联动脚本提取 commit/issue 轨迹，附加上符号名与汇编文本
python3 docs/codex/llvm-hip-vortex/examples/l08/trace_correlate.py \
  --dis kernel.dis --trace simx_trace.log --max-lines 120
```

典型联动输出一目了然（一眼看到每个 warp 的 `tmask` 如何随 `vx_split`/`vx_join` 变化）：

```text
[commit] wid=0 pc=0x180000120 tmask=1111 | <__vx_kentry__Z6vecadd+0x20>  slt      a2, a4, a3
[commit] wid=0 pc=0x180000124 tmask=1111 | <__vx_kentry__Z6vecadd+0x24>  vx_split a5, a2
[commit] wid=0 pc=0x180000128 tmask=0001 | <__vx_kentry__Z6vecadd+0x28>  beq      a2, zero, 0x180000140
[commit] wid=0 pc=0x18000012c tmask=0001 | <__vx_kentry__Z6vecadd+0x2c>  flw      fa0, 0(a1)
...
[commit] wid=0 pc=0x180000140 tmask=0001 | <__vx_kentry__Z6vecadd+0x40>  vx_join  a5
[commit] wid=0 pc=0x180000144 tmask=1111 | <__vx_kentry__Z6vecadd+0x44>  ret
```

## 三、四类最常见运行时故障的 Trace 指纹与精准排障手册

### 故障 1：SimX 直接 `abort()`，报 IPDOM 栈溢出或栈空

- **Trace 典型指纹**：
  - 同一 PC 处的 `vx_split` 被反复执行十几次且从未见过对应的 `vx_join` → **Divergent 循环回边漏走了循环掩码，每轮压栈一次**（回查 [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md)）；
  - 或在某个汇合块里，连续两条 `vx_join` 的 `token` 顺序是 `0` 在前、`1` 在后 → **共享 IPDOM 块的 `vx_join` 没按 `DominatorTree` 深度逆序排列**（外层先弹出直接破坏内层栈帧）。
- **验证方法**：在 `trace_correlate.py` 输出中过滤 `vx_split|vx_join`，人工配对每一对 `(split_pc, join_pc)`，确认栈深始终在 `[0, MAX_DEPTH]` 内且退出前精确归零。

### 故障 2：`timeout 30s` 挂死，最后几十行停在 `vx_bar`

- **Trace 典型指纹**：
  - 看到 `wid=0, 1, 2` 都执行到 `vx_bar` 后停住，唯独 `wid=3` 已经执行了 `tmc x0` 退出或停在另一个 PC → **`__syncthreads()` 被放进了分歧分支，或某个 warp 提前 `return`**！
  - 若 4 个 warp 都到达了 `vx_bar` 却依然卡死 → 核对 `vx_bar rs1, rs2` 传入的两个寄存器值：`rs2`（来自 `0xCD2` `VX_CSR_CTA_SIZE`）是否大于实际启动的 warp 数？或者两个并发 CTA 误用了同一个硬编码 `bar_id = 0`（回查 [L06.2](../06-memory-and-sync/02-barrier-and-memory-order.md)）？

### 故障 3：跑完不崩，但混合 lane（如 `N=37`）的结果算错或越界改写哨兵

- **Trace 典型指纹**：
  - 查 `vx_split` 下一条提交的指令 PC 是否恰好是 `split_pc + 4` 且是一条条件分支；若中间多了一条 `sd`/`mv`/`addi`，说明 Post-RA 调度或 RA 插队破坏了 `PC + 4` 铁律（回查 [L05.1](../05-simt-isel-and-mir/01-pseudo-split-branch.md) / [L05.2](../05-simt-isel-and-mir/02-token-ra-and-device-calls.md)）；
  - 若根本没出现 `vx_split`，但在目标函数里看到了 `beq`/`bne`/`blt` 跳转且紧接着 `tmask` 一直是 `1111` → 撞上了未保护的机器层分支（如 [L05.3](../05-simt-isel-and-mir/03-machine-branch-and-zicond.md) 的浮点 `emitSelectPseudo` 或 [L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md) 预编译标量 `libm` 内部分支）。

### 故障 4：数据在局部数组或深层调用后莫名被破坏（每线程私有栈溢出）

- **排查命令（不跑模拟器 1 秒查出）**：
  ```bash
  # 扫描整个 kernel.elf 里所有函数的栈帧分配大小
  llvm-objdump -d ./kernel.elf | rg '<.*>:|addi\s+sp,\s+sp,\s+-'
  ```
- 对照 `VX_config.toml` 与 `vx_start.S` 中的 `VX_MEM_STACK_LOG2_SIZE`（单 hart 栈空间大小）：只要某条调用链的累计 `addi sp, sp, -N` 超过单 hart 栈上限，lane `k` 的栈就会直接踩进 lane `k+1` 的栈帧！解法是把大局部数组搬到 `__shared__` 或全局显存，或调大构建配置里的栈尺寸。

## 常见反例

| 反例 | 为什么低效甚至误判 |
|---|---|
| 开 `DEBUG=3` 直接打印到终端不重定向 | 终端 I/O 拖慢 100 倍，正常 1 秒的用例也会被 `timeout 30s` 误杀成“死锁” |
| 改完 `.hip` 忘了重编 `.vxbin` 就对照新反汇编看旧 trace | PC 全部错位；务必核对 `sha256sum` 与 ELF 时间戳 |
| 不带 `-gline-tables-only` 就强行对照 `-O2` 汇编 | 内联和重排后很难定位回具体某行 C++ 代码 |

## 这一节的产出

- 独立 `DEBUG=3` SimX 构建与 trace 采集流程。
- [`examples/l08/trace_correlate.py`](../../examples/l08/trace_correlate.py) 联动脚本与四类核心故障（IPDOM、屏障、隐式分支、栈溢出）的逐条排查手册。

---

[上一节 · L08.1](01-llvm-ir-mir-debugging.md) · [本章目录](README.md) · [下一节 · L08.3](03-perf-profiling-and-opt.md)
