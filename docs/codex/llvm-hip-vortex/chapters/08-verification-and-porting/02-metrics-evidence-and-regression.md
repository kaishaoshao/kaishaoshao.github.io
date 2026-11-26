# L08.2 全链路度量、取证与 O0/O2 回归

在 SimX 模拟器上做优化与回归，必须守住两条底线：**用静态结构指标和输出字节比对说话**，以及**绝不以 SimX 墙钟时间推断真实硬件性能**。

## 一、SimX 上哪些数字可信、哪些无意义

| 指标 | 有意义吗 | 用途 |
|---|---|---|
| 静态指令条数、`vx_split`/`vx_join` 对数、访存指令条数 | **有** | 精确量化优化是否消除了冗余 CSR、冗余 load 或多余分支 |
| 同版本同配置 SimX 模型周期数 | **有限** | 仅可用于同一份 SimX 二进制内的 A/B 相对对比 |
| 宿主机墙钟运行时间 | **无** | 由宿主机 CPU 调度与模拟器自身开销决定 |
| 与真实 GPU 的绝对速度比 | **无** | 架构与建模粒度不同，完全不可比 |

## 二、标准取证命令四件套

```bash
# 1. 静态结构计数
llvm-objdump -d kernel.elf | wc -l
llvm-objdump -d kernel.elf | rg -c '\bvx_split\b'
llvm-objdump -d kernel.elf | rg -c '\b(lw|sw|ld|sd|flw|fsw)\b'

# 2. 区分镜像指纹与输出数据（核心纪律！）
#    -O0 与 -O2 的机器码不同 -> 镜像 SHA-256 应当不同（证明没跑旧产物）
sha256sum kernel-O0.vxbin kernel-O2.vxbin
#    -O0 与 -O2 的计算输出数组 -> 二进制内容（及 SHA-256）必须完全一致！
cmp out-O0.bin out-O2.bin && sha256sum out-O0.bin out-O2.bin

# 3. 带超时的完整日志留档
( cd "$RUN" && VORTEX_DRIVER=simx timeout 30s ./host_runner > run.log 2>&1; echo "exit=$?" ) | tee exit.txt
```

## 三、每次优化/重构必留的四行记录格式

```text
变更：把循环内 CTA 坐标链外提到循环前逐 lane 求值，并启用 FP select -> Zicond bitcast
用例：vecadd N=37 block=8 grid=5，-O2（镜像 SHA-256 已核对变化）
结构：vx_split=1 vx_join=1，访存 12 次（改前 12），指令 41（改前 47）
结果：out-O2.bin 与 out-O0.bin 经 cmp 逐字节一致；VerifySIMTPass 零告警
```

## 四、CSR 与优化安全红线速查（与第 4、5 章呼应）

- **可循环外提（逐 lane 各自算一次）**：`threadIdx`（`0xCD3`–`0xCD5`）、`blockIdx`/`blockDim`/`gridDim`（`0xCD6`–`0xCDE`）；
- **严禁跨 launch 缓存**：所有 CTA CSR（warp slot 复用或下一次 launch 必变）；
- **严禁外提、严禁标 `IntrNoMem`/`pure`**：`ACTIVE_THREADS`（`0xCC4`）与 `vx_bar`（`0xCD0`/`0xCD2`）；
- **严禁把 `threadIdx` 当跨 lane uniform 标量传播**：单线程测试永远通过，一到 4-lane 立刻静默算错。

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 混淆 `out-O0.bin` 与 `kernel-O0.vxbin` 的 SHA-256 预期 | 镜像应随优化级变化，输出数据必须逐字节相同 |
| 只看打印 `PASS` 不执行 `cmp` 与尾部哨兵检查 | 主区间对了但越界写坏尾部哨兵 |
| 用 SimX 墙钟耗时写“优化提速 35%” | 伪性能结论，无法复现 |

## 这一节的产出

- 一份四行格式优化记录模板与全维度 O0/O2 回归脚本。

---

[上一节 · L08.1](01-operator-verification-suite.md) · [本章目录](README.md) · [下一节 · L08.3](03-porting-sdk-and-release.md)
