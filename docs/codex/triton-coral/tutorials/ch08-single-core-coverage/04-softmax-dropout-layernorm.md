# 8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm

## 1. 这节课做什么

在 [8.3](03-official-fp32-vector-add.md) 的浮点有掩码访存基础上，引入归约、数学函数和随机数。先用 RV32 设备叶函数核对语义，之后在 Linalg/Vector 保留归约结构，按目标能力做 fusion、分块和 RVV 降级。

| 官方源码 | 首版工作 |
| --- | --- |
| `02-fused-softmax.py` | 有效行 max、减最大值、exp、sum 和归一化。保留输入输出各自的行 stride。 |
| `04-low-memory-dropout.py` | 先接显式 mask 的 select，再接 Philox 的乘积高位和随机数转换。 |
| `05-layer-norm.py` | 先做前向，分别对照 Mean、Rstd 和 Y，再推进锁式反向。 |

## 2. 把叶函数接到转换组件

将完整的 [PortableWorkloadLeaves.c](../../examples/ch08/PortableWorkloadLeaves.c) 放到 `third_party/coral/backend/runtime/`，并在 [6.1 节](../ch06-vector-rvv/01-vlen-vectorization.md) 预留的 `compiler.py` `_RUNTIME_EXTRA_SRCS` 中加入 `"PortableWorkloadLeaves.c"`（自动随 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 的 `make_elf()` 静态链接并纳入缓存哈希）。在现有转换组件分析实际 TTIR 的布局、有效区和 alias，给匹配路径声明设备函数并生成 LLVM 调用。第 5 章的 MemRef 内部描述符提供行偏移和 stride，传给叶函数的 `cols` 是逻辑有效列数。

`coral_softmax_row_f32` 使用减去最大值后的非正指数近似，首版接受有限输入。Y 可暂存分子，要求输出与输入相离或精确原地。任意带洞的 mask 要保留逐 lane 谓词。有限输入、非有限输入和指数下溢分别验收。

`coral_seeded_dropout_f32` 的最后一步如下。64 位 seed 的高低两字分别进入 Philox key。改变 block 或 RVV 的 `vl` 时，仍以全局逻辑 offset 取相同随机值。

```c
uint32_t bits = coral_philox_u32(seed, offset + i);
uint32_t folded = (bits & 0x80000000u) ? ~bits : bits;
float random = (float)folded * 4.6566127342e-10f;
y[i] = random > p ? x[i] / (1.0f - p) : 0.0f;
```

`coral_layer_norm_row_f32` 先求均值再求方差，然后应用 weight 和 bias。官方锁式反向需要 9 个指针，超出 v3 的 8 个槽，首版应诊断。后续通过版本化 ABI 或等价的 workspace 拆分解决，再验证两个反向 kernel、原子 CAS/exchange、barrier 和锁进展。

### 生成真正的 LLVM 调用

把 [PortableWorkloadCalls.h](../../examples/ch08/PortableWorkloadCalls.h) 和 [PortableWorkloadCalls.cpp](../../examples/ch08/PortableWorkloadCalls.cpp) 加入原转换组件。只有在上游分析已经得到连续有效区、正确元素类型及可用的设备指针后，才调用 `emitPortableWorkloadCall`。它用实际参数类型生成或复用 LLVM 函数声明，不按 kernel 名字选择。三条入口的参数按 C 签名排序：

| 叶函数 | 参数 |
| --- | --- |
| Softmax | `x, y, cols` |
| Dropout | `x, y, n, offset, seed, p`，`seed` 保留 i64 |
| LayerNorm | `x, weight, bias, y, stats, cols, eps` |

调用返回 i32。保留它作为错误分支的条件，只有状态为 0 才允许 wrapper 写完成字。编译设备对象时用现有 `rv32imf/ilp32`，加 `-fno-math-errno -ffp-contract=off`。前者让 freestanding 的 LayerNorm 使用 `fsqrt.s`，避免链接到宿主式 `sqrtf`。官方 TTIR 的融合图识别、layout/alias 证明以及设备端的整图测试仍各自实现。

## 3. 编译与测试

从教程仓库根目录执行。 [完整构建与测试代码](../../examples/ch08/check_workload_leaves.py)

```bash
cd "${CORAL_DOCS:-$PWD}"
sdk="${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install"
python3 -B docs/codex/triton-coral/examples/ch08/check_workload_leaves.py \
  --sdk "$sdk" --out /tmp/coral-workload-leaves
```

预期 `PASS 26 portable leaf checks`。本节包含 6 个 Softmax、4 个 Philox/Dropout、4 个 LayerNorm 检查，其余检查由 8.5 使用。RV32 对象无未解析符号，反汇编包含 `mulhu`、`fdiv.s`、`fsqrt.s`。数值在宿主上用同一 C 源码与独立参考核对，真实源 kernel 另跑 [官方测试](02-single-core-acceptance.md#运行新增的官方源码测试)。正式 backend 还要把实际 TTIR 的调用、ELF 与设备读回对应起来。

下一节补齐 FP16 点积与官方矩阵工作负载：[8.5 节：补齐 FP16 点积与官方矩阵工作负载](05-fp16-dot-and-attention.md)。
