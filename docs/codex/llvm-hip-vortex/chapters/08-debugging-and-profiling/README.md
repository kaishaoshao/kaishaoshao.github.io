# 第 8 章 编译器排错、SimX Trace 联动与 Vortex 性能剖析

> 本章立意：**写编译器后端时，至少 70% 的时间花在排错和调优上，而不是写新 Pass**。当你面对 `-O0 PASS / -O2 FAIL`、`MachineVerifier` 报错、SimX 卡死超时、或结果在第 37 个元素悄无声息算错时，靠肉眼猜代码只会浪费一整天。本章提供一套完整的工业级排错与剖析工具箱：**LLVM IR/MIR 截断二分 → SimX Debug Trace 与反汇编逐周期联动 → Vortex MPM 性能计数器剖析与针对性优化**。

## 这一章解决什么问题

| 典型故障 / 诉求 | 传统盲猜的做法 | 本章给的工程方法 |
|---|---|---|
| `-O0` 通过、`-O2` 算错或崩溃 | 一行行看几百行汇编 | `-mllvm -opt-bisect-limit=N` 二分法 + `-print-changed` 10 分钟定位罪魁 Pass |
| 某条 MIR 指令触发 `MachineVerifier` 或 `VerifySIMT` 报错 | 重编整份大工程反复试 | `llc -stop-before=...` 截出 20 行 `.mir` + `llc -run-pass=...` 秒级复现 + `llvm-reduce` 自动缩减 |
| SimX 跑 `vx_bar` 死锁或 `IPDOM stack` 崩溃 | 加一堆 host printf 干瞪眼 | 编译 `DEBUG=3` 版 SimX + [`examples/l08/trace_correlate.py`](../../examples/l08/trace_correlate.py) 把 PC/`tmask` 直接对回源码行号 |
| 算子跑通了但不知道瓶颈在哪 | 凭感觉改循环 | 用 `VORTEX_PROFILING` 读 `CoreCounters`（IPC、`divergence`、`stall_scrb`/`stall_lsu`、`dcache`）定向优化 |

## 这一章不解决什么

不替代硬件 RTL 波形仿真（Verilator VCD 调试）；本章聚焦于软件编译器（LLVM 23）与周期级模拟器（SimX）的协同排错和代码生成优化。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 已理解第 1～7 章全链路 Pass 与运行时 | 一套可复用的 IR/MIR 截断、二分与自动缩减脚本（[`examples/l08/debug_pipeline.sh`](../../examples/l08/debug_pipeline.sh)） |
| 可运行的 SimX 与 `llvm-objdump` | SimX Debug Trace 与反汇编联动脚本（[`examples/l08/trace_correlate.py`](../../examples/l08/trace_correlate.py)）与四类故障速查表 |
| — | Vortex MPM 指标解读清单与 5 项后端/核函数优化手段 |

## 本章目录

- [L08.1 LLVM/Clang 编译器排错实战：print-changed、opt-bisect、MIR 截断与 llvm-reduce](01-llvm-ir-mir-debugging.md)
- [L08.2 Vortex SimX Debug Trace 与反汇编联动排错：IPDOM 失衡、屏障死锁与栈溢出](02-simx-trace-and-disasm.md)
- [L08.3 Vortex MPM 性能剖析与后端优化：IPC、分歧率、寄存器溢出与 LMEM 布局](03-perf-profiling-and-opt.md)

## 开始前

确认 `build/llvm/bin/` 下已构建 `llc`、`opt`、`llvm-objdump`、`llvm-reduce`、`llvm-addr2line`，并了解 `vortex/sim/simx/Makefile` 支持用 `DEBUG=3` 开启 `VX_DBG_DEBUG_LEVEL=3` 调试构建。

## 完成这一章

- **通过条件** 能独立用 `-opt-bisect-limit` / `-stop-before` / `-run-pass` 截出单个 Pass 的最小 `.ll`/`.mir` 复现；能把 SimX trace 里的 PC 映射回 `llvm-objdump` 符号并诊断 IPDOM 与 `vx_bar` 故障；能读懂 `VORTEX_PROFILING` 输出的 IPC、分歧和 stall 指标。
- **交付产物** `examples/l08/debug_pipeline.sh`、`examples/l08/trace_correlate.py` 与性能剖析基线记录模板。

---

[上一章](../07-driver-and-runtime/README.md) · [全书目录](../../tutorial.md) · [下一章](../09-verification-and-porting/README.md)
