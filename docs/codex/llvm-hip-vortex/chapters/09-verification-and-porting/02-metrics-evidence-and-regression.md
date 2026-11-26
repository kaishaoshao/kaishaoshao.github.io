# L09.2 全链路度量、取证与 CI 自动化回归门禁

在 SimX 模拟器上做优化与回归，必须守住两条底线：**用静态结构指标、MPM 模型计数器与输出字节比对说话**，以及**绝不以宿主机墙钟时间推断真实硬件性能**。这一节把全书的验证沉淀为一套可重复跑、不可造假的证据包格式和 CI 门禁流水线。

## 一、SimX 上哪些数字可信、哪些无意义

| 指标 | 有意义吗 | 用途与边界 |
|---|---|---|
| 静态指令条数、`vx_split`/`vx_join` 对数、`(sp)` spill 次数、访存指令条数 | **高可信** | 精确量化优化是否消除了冗余 CSR、冗余 load、栈溢出或多余分支 |
| 同版本同配置 `VORTEX_PROFILING=1` MPM 周期数、`IPC`、`divergence`、`stall_*` | **可做相对对比** | 仅限同一份 SimX 二进制内的 Before/After A/B 相对评估（见 [L08.3](../08-debugging-and-profiling/03-perf-profiling-and-opt.md)） |
| 宿主机墙钟运行时间（`time ./host`） | **无意义** | 由宿主机 CPU 调度、Trace 打印 I/O 与模拟器自身开销决定 |
| 与真实 NVIDIA/AMD GPU 的绝对速度比 | **无意义** | 架构与建模粒度完全不同 |

## 二、标准取证命令四件套

```bash
# 1. 静态结构计数
llvm-objdump -d kernel.elf | wc -l
llvm-objdump -d kernel.elf | rg -c '\bvx_split\b'
llvm-objdump -d kernel.elf | rg -c '\b(lw|sw|ld|sd|flw|fsw)\b'
llvm-objdump -d kernel.elf | rg -c '\b(ld|sd|lw|sw|flw|fsw)\b.*\(sp\)'

# 2. 区分镜像指纹与输出数据（核心纪律！）
#    -O0 与 -O2 的机器码不同 -> 镜像 SHA-256 应当不同（证明没跑旧产物）
sha256sum kernel-O0.vxbin kernel-O2.vxbin
#    -O0 与 -O2 的计算输出数组 -> 二进制内容（及 SHA-256）必须完全一致！
cmp out-O0.bin out-O2.bin && sha256sum out-O0.bin out-O2.bin

# 3. 带超时的完整日志 + MPM 指标留档
( cd "$RUN" && VORTEX_DRIVER=simx VORTEX_PROFILING=1 timeout 30s ./host_runner > run.log 2>&1; echo "exit=$?" ) | tee exit.txt

# 4. 锁死工具链身份
{
  "$CLANG" --version | head -n 2
  git -C /home/kaikai/vortex-word/llvm-project rev-parse --short HEAD
  git -C /home/kaikai/vortex-word/vortex rev-parse --short HEAD
  llvm-readelf -A kernel.elf
} > env_identity.txt
```

## 三、每次优化 / 合并前必留的四行标准记录格式

```text
变更：把循环内 CTA 坐标链外提到循环前逐 lane 求值，并启用 FP select -> Zicond bitcast
用例：vecadd N=37 block=8 grid=5，-O2（镜像 SHA-256 已核对变化）
结构：vx_split=1 vx_join=1，spill(sp)=0，访存 12 次（改前 12），指令 41（改前 47）
结果：out-O2.bin 与 out-O0.bin 经 cmp 逐字节一致；VerifySIMTPass 零告警；MPM cycles 降 11%
```

## 四、四层分级 CI 回归门禁（从秒级到分钟级）

每次改完 LLVM/Clang/Runtime 代码，按下面 4 层从快到慢依次执行；任何一层红灯立刻停下排障，避免在慢层浪费时间：

| 层级 | 耗时量级 | 执行命令 | 拦截的问题 |
|---|---|---|---|
| **Gate 0：文档与夹具自检** | < 1s | `python3 docs/codex/llvm-hip-vortex/examples/check_docs.py` | 链接断裂、章节编号错、脚本语法错 |
| **Gate 1：LLVM/Clang `lit` 回归** | 2～10s | `llvm-lit -v llvm/test/MC/RISCV/xvortex-*.s llvm/test/CodeGen/RISCV/xvortex-*.ll clang/test/CodeGenHIP/vortex-*.hip clang/test/Driver/hip-vortex-*.hip` | MC 编码冲突、ISel 退化、Pass 崩溃、Driver 参数泄露 |
| **Gate 2：L01 前端 + L03 42/43 冒烟** | 10～20s | `python3 examples/run_l01.py --clang ...` + `examples/l03/run-sim.sh`（O0/O2 + 42/43） | 前端 Sema 退化、ELF 装载与 `vxbin.py` 打包退化 |
| **Gate 3：L09 全阶梯算子压测套** | 30～120s | `python3 examples/l09/run_suite.py --clang ... --mode all` | SIMT 控制流、LMEM 屏障、原子、Warp、异步流端到端退化 |

## 五、CSR 与优化安全红线速查（与第 4、5、6 章呼应）

- **可循环外提（逐 lane 各自算一次）**：`threadIdx`（`0xCD3`–`0xCD5`）、`blockIdx`/`blockDim`/`gridDim`（`0xCD6`–`0xCDE`）；
- **严禁跨 launch 缓存**：所有 CTA CSR（warp slot 复用或下一次 launch 必变）；
- **严禁外提、严禁标 `IntrNoMem`/`pure`**：`ACTIVE_THREADS`（`0xCC4`）、`vx_bar`（`0xCD0`/`0xCD2`）与 `VX_VOTE_*`/`VX_SHFL_*`（均受 `IntrConvergent` 约束）；
- **严禁把 `threadIdx` 当跨 lane uniform 标量传播**：单线程测试永远通过，一到 4-lane 立刻静默算错。

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 混淆 `out-O0.bin` 与 `kernel-O0.vxbin` 的 SHA-256 预期 | 镜像应随优化级变化，输出数据必须逐字节相同 |
| 只看打印 `PASS` 不执行 `cmp` 与尾部哨兵检查 | 主区间对了但越界写坏尾部哨兵 |
| 用 SimX 墙钟耗时写“优化提速 35%” | 伪性能结论，无法复现 |
| 改完 Pass 只跑最后一个大算子，不先跑秒级 `llvm-lit` | 定位范围太大，排错耗时增加 10 倍 |

## 这一节的产出

- 一份标准取证脚本与四行格式优化记录模板。
- 从秒级 `lit` 到端到端 SimX 算子套的四层 CI 回归门禁体系。

---

[上一节 · L09.1](01-operator-verification-suite.md) · [本章目录](README.md) · [下一节 · L09.3](03-porting-sdk-and-release.md)
