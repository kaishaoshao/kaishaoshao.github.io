# 8.1 节：补齐单核类型、数学库（coral_libm / libdevice）与核心算子

`S9-03` 可以在 G5 后独立开展。以 [单核覆盖表](02-single-core-acceptance.md#单核语法与指令覆盖表) 为进度清单，每次挑一个合法组合，定义精度和边界，生成 TTIR，增加 lowering 和独立参考，然后分别跑 AOT 与标准 JIT。

| 组 | 已有入门用例 | 课上需要补齐的边界 |
| --- | --- | --- |
| 整数、浮点与转换 | `S1.wrap`、`S9.fp32`、`S9.bf16` | 符号、位宽、窄化、舍入、特殊值和数学函数误差。BF16 入门用例覆盖读取后扩宽。 |
| 间接访问和排序 | `S9.gather`、`S9.scatter`、`S9.sort` | 越界、有效 lane、重复索引、并列规则及 scratch。 |
| 原子与目标接口 | `S9.atomic-add` | 读旧值和更新、支持的操作与作用域、越界和不支持接口诊断。跨核竞争留到 ch11。 |

原生路径保留实际指令证据；软件 lowering 在设备执行，检查运行库符号、资源和结果。额外精度格式或 descriptor 逐组合登记。对已知不支持的目标专用组合写诊断负例。

区分两条源码路径。`S9.gather` / `S9.scatter` 检查基于索引的全局地址访问。`S9.tensor-gather.axis0` / `S9.tensor-gather.axis1` 检查载入张量后的 `tl.gather`，对应 `tt.gather`。错误 axis 要在启动前诊断。以后按实际接口给 descriptor gather/scatter 独立加用例。

`S9.fp32-ieee-add` 用严格浮点配置测试 `x + (-0.0)`。AOT 和 JIT 都应保留零、无穷和次正规数的精确位模式。NaN 比较类别，允许 payload 变化。适配器依据 `encoding=ieee_bits` 把无符号整数搬到对应浮点缓冲，并按原位宽回读。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S9 --case S9.fp32-ieee-add \
  --case S9.tensor-gather.axis0 --case S9.tensor-gather.axis1 --output "$CORAL_TEST_OUT/s9-types-ir"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S9 --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s9-types"
```

这些是入门用例。补完后，用同一条实现和测试流程覆盖剩余的单核语义。建议每批按依赖推进。

1. 先补类型转换、形状变换和嵌套 JIT helper。用合法形状、动态 N、零迭代和非法形状做回归。
2. 再补数学、带 combine 的归约和扫描、排序、选择与随机数。分别验证浮点误差、并列规则、固定种子和跨 VLEN 边界。
3. 补间接访存、块指针和可移植 descriptor。先用普通访存检查 mask、stride、padding 和尾部，再进第 10 章验证 DMA。
4. 补齐可移植矩阵签名、单 program 原子及核内同步。矩阵核对累加类型、尾块与精度，原子核对旧值、更新和作用域。

每批通过标准源码、小 kernel 与适用的上游回归。完成后继续 [8.2](02-single-core-acceptance.md) 核销覆盖表。

## 第一批新增用例与实现位置

五个 kernel 在 [s9_extended.py](../../examples/kernels/s9_extended.py)，输入和独立真值在 [阶段用例](../../examples/stage_cases/s9_extended.py)。每个正例都进入 AOT 和标准 JIT。先用表中的标量实现对照出错的 lane，再在正式流水线对应的转换中实现。

| Kernel | 正式 lowering 要实现什么 | 如何对照 |
| --- | --- | --- |
| `joined_halves_i32` | 先内联普通 JIT helper。`tt.join` 在末维交织两组值，`tt.split` 取末维的第 0、1 项。`tl.cat` 在本版本由 join、转置与 reshape 构造。用结构化张量操作表达元素映射，或在 bufferization 后用索引循环。 | `S9.shape.join-cat` 让 `N=3`、`BLOCK=4`。两段输出分别观察 join 的交织顺序及 split/cat 的拼接顺序，末尾缺的 lane 为 0。 |
| `running_max_i32` | 在结构化转换中保留 `tt.scan` 的 combine 和方向。先把一维扫描映射成带携带值的 `scf.for`。正向从低索引推进，反向从最后一个有效 lane 推进。保留 combine 的操作数顺序，便于接非交换的 combine。 | `S9.scan-max.forward` 和 `S9.scan-max.reverse` 比较全负输入的每个前缀或后缀，`S9.scan-max.bad-axis` 检查非法轴诊断。 |
| `masked_histogram_i32` | 先在单 program 的 scratch 清零 bin，再为每个有效输入更新对应 bin，最后一次写回。掩码和 bin 范围检查都要早于更新。 | `S9.histogram.masked` 的尾部载入值为 0，假 lane 不能增加 bin 0。 |
| `descriptor_tail_i32` | 在 descriptor 展开中保留动态 shape、行 stride、tile shape 和 padding。分别算每维坐标并做界限判断，合法 lane 走普通 load，越界 lane 产出零。固定 32 位目标上，先证明地址计算落在设备窗口再降低指针。 | `S9.descriptor.zero-padding` 的逻辑宽度为 8、行 stride 为 12，从第 2 行起读取两行。只允许读取元素 24–31，第二行全为零。`S9.descriptor.bad-stride` 断言末维 stride 必须为 1。 |
| `atomic_cas_i32` | 在目标转换中保留 CAS 的旧值、比较失败语义、`acq_rel` 和 `cta`。按实际设备同步契约选择原子实现。只有证明核内同步与内存效果仍成立时，才可简化 `ttg.barrier`。 | `S9.atomic-cas.hit` 写回 72 并返回旧值 41，`S9.atomic-cas.miss` 读旧值且原计数器保持 41。lit 检查前端保留作用域及 barrier，设备内存序另做交互验证。 |

在本节参考程序中，descriptor 的标量展开形如下面。`source_row` 落在动态 shape 内才读取设备地址。步骤移到正式转换时，用 `scf.if` 或有真实屏蔽语义的 load 表达该分支。

```c
for (uint32_t row = 0; row < 2; ++row) {
  uint32_t source_row = 2 + row;
  for (uint32_t col = 0; col < 8; ++col)
    y[row * 8 + col] = source_row < rows ? x[source_row * 12 + col] : 0;
}
```

在已配置的开发环境运行源码 lit 检查。预期 `advanced-source.test` 通过，包括 scan 反向属性、descriptor 读取、CAS 与 barrier，以及非法轴和 stride 的前端诊断。

```bash
TRITON_BACKENDS_IN_TREE=1 "$(dirname "$CORAL_PYTHON")/lit" -v \
  -D frontend=coral -D python="$CORAL_PYTHON" -D filecheck="$CORAL_FILECHECK" \
  -D out="$CORAL_TEST_OUT/s9-lit" "$CORAL_TUTORIAL/lit/advanced-source.test"
```

正式后端加入转换后，用同一个测试 runner 先测一个算子的 AOT/JIT，再练下一项。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S9 \
  --case S9.shape.join-cat --case S9.shape.join-cat.jit \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s9-shape-device"
```

## 运行扩展算子的参考源码

源码在 [extended.c](../../examples/ch08/extended.c)，测试在 [run.py](../../examples/ch08/run.py)。按 [统一命令](../../README.md#第-6-到-10-章参考测试) 设置环境：

```bash
"$py" -B "$examples/ch08/run.py" --sdk "$sdk" --out "$out"
```

预期打印 `PASS ch08: 19 RV32/QEMU reference checks`。C 程序验证标量展开的数值，CAS 部分只模拟隔离调用的结果。`summary.json` 标明 QEMU 参考执行，G9 的证据仍由正式适配器收集。


打开 `ttir/` 区分按地址的 gather/scatter 与 `tt.gather`，打开 `extended.dis` 核对 `fadd.s`。IEEE 用例检查负零、无穷和次正规数的位模式，并允许 NaN payload 变化。非法轴执行前拒绝写出。`S9.atomic-add` 的参考只验证单 program 的旧值和新值。并发原子性、scope 和内存序需要正式设备的专门竞争测试。

## 缺失数学函数的统一架构：`MathToLibm` + `libdevice.py` 双路收敛到 `libcoral_math`

在 [2.4 节](../ch02-scalar-single-core/04-full-scalar-and-scf.md) 中，我们只开放了能直接出 RV32F 硬件指令的 `math.sqrt`/`absf`/`fma`，把超越函数留到本章统一解决。Triton 用户代码里的数学调用来自**两条不同入口**，最优架构是让它们**统一收敛到标准 C99 单精度符号**（`expf`/`logf`/`tanhf`/`erff`/`sinf`/`cosf`/`asinf`/`floorf`/`ceilf` + 扩展 `__coral_rsqrt_f32`），只维护一份零宿主依赖的 RV32F 数学库：

```text
来源 1：标准 Triton 数学 API                     来源 2：扩展/第三方数学 API
  tl.exp / tl.log / tl.erf / tl.sin / tl.cos       tl.extra.libdevice.asin / tanh / rsqrt / exp
        │ (Triton 前端)                                  │ (Coral libdevice.py + get_module_map)
        ▼                                                ▼
  MLIR `math.*` 方言 Op                             TTIR `tt.extern_elementwise`
        │                                                │
   ┌────┴──────────────────────┐                         │
   ▼                           ▼                         ▼
硬件直出 (sqrt/absf/fma)   超越函数 (exp/log/erf/...)  ExternElementwiseLowering
   │                           │                         │
   ▼ MathToLLVM                ▼ ConvertMathToLibmPass   ▼ (Linalg 或标量 LLVM)
llvm.sqrt.f32 (fsqrt.s)    func.call @expf / @erff     func.call @asinf / @__coral_rsqrt_f32
                               │                         │
                               └────────────┬────────────┘
                                            ▼
                     统一收敛到标准 C99 符号（同时接住 LLVM intrinsic 回退！）
                                            │
                                            ▼
                     make_elf() 静态链接 libcoral_math.a（加 --gc-sections）
                     （或 make_llir() 链接 coral_libm.bc + internalize/globaldce）
```

> **为什么不照搬 AMD 那样全起私有 `__ocml_*` 符号名？**
> AMD GPU 没有标准 ELF 链接器，只能全走私有符号 + Bitcode；而 Coral 是标准 RV32 ELF 目标：
> 1. MLIR 上游自带的 `createConvertMathToLibmPass()`（见 [C++ 流水线参考](../../examples/ch05/StandardPipeline.cpp)）直接生成标准 C99 名 `expf`/`logf`/`erff`/`sinf`/`cosf`/`tanhf`，**零手写 C++ 转换代码**；
> 2. LLVM 后端在个别场景下也会把 `llvm.exp.f32` intrinsic 回退为 `call expf`；用标准 C99 符号名可以一次性同时接住 `ConvertMathToLibmPass`、`libdevice.py` 和 LLVM 回退，不维护两套重复数学库！

完整且已通过锁定 LLVM 24 `-Wall -Wextra -Werror` 编译验证（0 警告、0 未定义符号）的源码位于：
- [examples/ch08/libdevice.py](../../examples/ch08/libdevice.py)：模仿 `third_party/amd/language/hip/libdevice.py` 的前端映射（映射到标准 C99 名 + `__coral_rsqrt_f32`）；
- [examples/ch08/ExternElementwiseLowering.cpp](../../examples/ch08/ExternElementwiseLowering.cpp)：同时提供 `triton-shared`/Linalg 路线（`linalg.generic + func.call`）与 Ch02–Ch03 标量直降路线（`llvm.call`）；
- [examples/ch08/coral_libm.c](../../examples/ch08/coral_libm.c)：零宿主 libc/libm 依赖的 RV32F 数学库（**35 项 `libdevice` 映射**，覆盖基础与 C99 扩展 `f32` 超越/反三角/双曲/特殊函数，`sqrt` 直接内联 `fsqrt.s`；已配合 [softfp_builtins.c](../../examples/ch08/softfp_builtins.c) 补齐 RV32 纯整数 `__fixunssfdi`/`__floatundisf`，并用 `-ffunction-sections` + `--gc-sections` 把单算子 ELF 缩减约 **3.4 KiB**）。

### Step 1 注册前端模块映射（`backend/compiler.py`）

将 [examples/ch08/libdevice.py](../../examples/ch08/libdevice.py) 放到 `third_party/coral/language/coral/libdevice.py`，并在 `CoralBackend.get_module_map()` 中注册重定向（替换 2.5 时的空字典 `return {}`）：

```python
  def get_module_map(self) -> Dict[str, ModuleType]:
    # 将用户代码里的 `from triton.language.extra import libdevice` 重定向到 Coral 实现，
    # 前端自动把 libdevice.asin / tanh / exp / rsqrt 等转为 tt.extern_elementwise。
    from triton.language.extra.coral import libdevice
    return {"triton.language.extra.libdevice": libdevice}
```

### Step 2 接入 MLIR 降级（两条路线无缝兼容）

- **结构化 Linalg 主线（`triton-shared` / 5.6 节）**：
  1. 在 `TritonToLinalg` 中注册 `populateExternElementwiseToLinalgPatterns(converter, patterns)`（处理 `libdevice.*`）；
  2. [C++ 流水线参考](../../examples/ch05/StandardPipeline.cpp) 展示先运行 MathToLibm，再把其余支持的 math op 降到 LLVM。使用 5.6 的 SDK 命令时，在 `structured.py` 的 LLVM 转换序列里按同一顺序加入 pass，并逐个核对生成的外部符号。
- **标量/1D Block 直降主线（Ch02–Ch03）**：
  1. 在 `TritonCoralToLLVM.cpp` 中放宽 2.4 的 `verifyScalarArithmeticAndMath` 白名单，注册 `populateMathToLibmConversionPatterns` 与 `populateExternElementwiseToLLVMPatterns`（需先将 `func.call` 经 `FuncToLLVM` 转为 `llvm.call`）。

### Step 3 构建 `libcoral_math.a` 并在 `make_elf()` 中按需裁剪链接

编译 `coral_libm.c` 时**必须加 `-fno-builtin`**（防止 Clang 把手写的 `expf`/`floorf` 优化成对自身的递归调用）与 **`-ffunction-sections`**（让 `ld.lld --gc-sections` 只把本次 kernel 真正调用的数学函数链进 8 KiB ITCM）：

```bash
sdk="${CORAL_LLVM_ROOT:-${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install}"
examples="${CORAL_TUTORIAL:?先按第一次运行配置 CORAL_TUTORIAL}"
repo="${CORAL_REPO:?先按第一次运行配置 CORAL_REPO}"
cflags="--target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax -O2 -ffreestanding -fno-builtin -fno-stack-protector"

# 路线 A（推荐）：编译为静态归档 libcoral_math.a，放入 third_party/coral/backend/runtime/
"$sdk/bin/clang" $cflags -ffunction-sections -c "$examples/ch08/coral_libm.c" -o /tmp/coral_libm.o
"$sdk/bin/llvm-ar" rcs "$repo/third_party/coral/backend/runtime/libcoral_math.a" /tmp/coral_libm.o

# 路线 B（可选，对齐 AMD/NVIDIA Bitcode）：编成 coral_libm.bc 供 make_llir() 调 llvm.link_extern_libs()
"$sdk/bin/clang" $cflags -emit-llvm -c "$examples/ch08/coral_libm.c" -o /tmp/coral_libm.bc
```

在 [6.1 的设备叶对象链接步骤](../ch06-vector-rvv/01-vlen-vectorization.md) 基础上，将 `libcoral_math.a` 加进 `_RUNTIME_EXTRA_OBJECTS`。归档排在引用数学符号的对象后。使用 `--gc-sections` 裁掉未用代码时，在定义 `link_flags` 的位置加入该选项，Coral ELF 和 QEMU 配套 ELF 会使用同一参数。原有 linker script 仍负责保留各自的启动入口。

```python
_RUNTIME_EXTRA_OBJECTS = ("libcoral_math.a",)
# make_elf()：延续 6.1 的 objects 元组和两份 ELF 的链接调用。
link_flags = ("-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined",
              "--gc-sections")
```

## 手写 RVV 数学函数

以 `tl.exp` 为例，先在 lowering 保留指数语义。使用 `math.exp` 表达这一操作，等类型、布局、有效范围和目标特性已知，再选用设备数学例程。首版可以给连续 FP32 块定义一个普通 C ABI 接口。 [MLIR Math](https://mlir.llvm.org/docs/Dialects/MathOps/) · [RISC-V psABI](https://riscv-non-isa.github.io/riscv-elf-psabi-doc/)

```c
#include <stdint.h>

void coral_exp_f32(const float *input, float *output, uint32_t count);
```

1. lowering 按连续有效区间传指针与元素数。helper 内部按实际 `vl` 分段，`count=0` 时不访存。非连续 mask 需分解成连续有效区段，或提供明确接收 mask 的实现。先规定缓冲区别名契约和支持的浮点模式。
2. 编译 helper 时使用与 kernel 一致的目标、ABI 和锁定 SDK。浮点向量实现需要目标具备相应浮点向量能力，例如 `Zve32f`。用实际 RTL 配置与指令探针确认。`Zve32x` 可用于 ch06 的整数路径。选择与当前目标匹配的合法 lowering，或给出不支持诊断。
3. 在 `make_elf` 的设备端静态链接阶段加入 helper 对象或归档。检查调用目标解析、ITCM/DTCM 预算及向量状态。手写汇编按 ABI 保存需要保留的寄存器，避免在活跃的 Zvt 状态区间插入会改变向量配置的调用。JIT 编译缓存包含 helper 的版本或内容摘要。
4. 增加数值参考并约定误差度量、NaN/无穷、下溢与上溢行为。覆盖零长度、单元素、跨 VLEN 长度和尾部哨兵。分别检查最终 ELF、实际调用与设备结果，再判定是否启用该实现。

这是可选的实现接口。当前 `S9.fp32-ieee-add` 仍用于加法及位模式核对。启用 `coral_exp_f32` 时为指数函数单独登记参考和验证结果。

## 可选阅读 TOSA 量化重缩放

`tosa.rescale` 适合用来学习 Zvt INT32 累加结果如何变为 INT8 量化输出。定义输入和输出零点、整数 multiplier、shift、舍入模式以及最终饱和范围。下例采用每张量缩放和 `SINGLE_ROUND`。按锁定 SDK 的语法，把片段保存为 `"$CORAL_TEST_OUT/rescale.mlir"`。 [TOSA rescale 语义](https://mlir.llvm.org/docs/Dialects/TOSA/#tosarescale-mlirtosarescaleop)

```mlir
func.func @requantize(%acc: tensor<6xi32>) -> tensor<6xi8> {
  %m = "tosa.const"() {values = dense<1073741824> : tensor<1xi32>} : () -> tensor<1xi32>
  %s = "tosa.const"() {values = dense<31> : tensor<1xi8>} : () -> tensor<1xi8>
  %izp = "tosa.const"() {values = dense<0> : tensor<1xi32>} : () -> tensor<1xi32>
  %ozp = "tosa.const"() {values = dense<0> : tensor<1xi8>} : () -> tensor<1xi8>
  %out = tosa.rescale %acc, %m, %s, %izp, %ozp {
    scale32 = true, rounding_mode = SINGLE_ROUND, per_channel = false,
    input_unsigned = false, output_unsigned = false
  } : (tensor<6xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<6xi8>
  return %out : tensor<6xi8>
}
```

用至少 64 位的乘加和算术右移计算参考值。该例等效于 `clamp((x * 2**30 + 2**30) >> 31, -128, 127)`。输入 `[-300, -5, -4, 4, 5, 300]` 时，参考输出为 `[-128, -2, -2, 2, 3, 127]`，涵盖正负舍入和两端饱和。对照 MLIR lowering 时可运行：

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/rescale.mlir" \
  --pass-pipeline='builtin.module(func.func(tosa-to-linalg))' \
  -o "$CORAL_TEST_OUT/rescale-linalg.mlir"
```

观察生成的 `linalg.generic` 以及缩放、截幅和截断操作。该命令验证 TOSA 到 Linalg 的转换。Triton 的 `tl.dot` 仍按其累加类型和精度契约降级。量化重缩放由调用者显式请求，今后若增加 TOSA 模型入口，可由该入口降低到 Linalg。 [MLIR 的 TOSA 转换 pass](https://mlir.llvm.org/docs/Passes/#-tosa-to-linalg)

下一节按覆盖表汇总并验收单核语法与指令：[8.2 节：单核累计验收、ABI v4 变长参数与 FlagGems 算子适配](02-single-core-acceptance.md)。

## 完整的标量数学设备库及转换

设备叶函数 `coral_libm.c` 放进 `backend/runtime/`，前端映射放进 `language/coral/`，C++ 转换放进 `lib/TritonCoralToLLVM/`。与上文的模块映射和静态链接配合使用。增量验证先检查调用符号可解析，再用实际 Triton kernel 核对数值与容差。

### `libdevice.py`

```python
"""Coral NPU frontend mapping for triton.language.extra.libdevice.

放置位置（triton-coral 工程）：
  third_party/coral/language/coral/libdevice.py
并在 CoralBackend.get_module_map() 中注册：
  {"triton.language.extra.libdevice": libdevice}

符号命名策略：
- 凡 C99 libm 已有标准单精度函数（expf/exp2f/logf/tanhf/erff/sinf/cosf/asinf/floorf/ceilf），
  直接映射到同一套 C99 符号，从而与 MLIR `ConvertMathToLibmPass`（处理 `tl.exp`/`tl.log` 等）
  以及 LLVM intrinsic 回退共享同一份 `libcoral_math.a`（或 `coral_libm.bc`），不维护两套库！
- C99 未定义的扩展函数（如 rsqrt），使用 `__coral_*` 前缀并在同一库中实现。
"""
from triton.language import core


@core.extern
def exp(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("expf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def exp2(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("exp2f", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def log(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("logf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def tanh(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("tanhf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def erf(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("erff", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def sin(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("sinf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def cos(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("cosf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def asin(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("asinf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def floor(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("floorf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def ceil(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("ceilf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def rsqrt(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_rsqrt_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)
```

### `ExternElementwiseLowering.cpp`

```cpp
// 完整可编译参考实现：将 tt.extern_elementwise（来自 libdevice.py）分别降级到：
//   1) triton-shared / Linalg 结构化主线（linalg.generic + func.call @expf/@asinf/@__coral_*）；
//   2) Ch02–Ch03 标量直降主线（llvm.call @expf/@asinf/@__coral_*）。
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::coral {
namespace tt = mlir::triton;

namespace {

// 在模块顶层查找或插入私有外部函数声明 `func.func private @symbol(args...) -> res`。
static FailureOr<func::FuncOp> getOrDeclareFunc(ModuleOp module, Location loc,
                                                StringRef symbol,
                                                FunctionType fnType,
                                                OpBuilder &builder) {
  if (Operation *existing = module.lookupSymbol(symbol)) {
    auto fn = dyn_cast<func::FuncOp>(existing);
    if (!fn || fn.getFunctionType() != fnType)
      return failure();
    return fn;
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto fn = func::FuncOp::create(builder, loc, symbol, fnType);
  fn.setPrivate();
  return fn;
}

// 路线 1（适配 triton-shared / Ch05 结构化 Linalg 主线）：
// 将张量或标量 tt.extern_elementwise 降成 linalg.generic + func.call @expf/@asinf/@__coral_*。
struct ExternElementwiseToLinalg : OpConversionPattern<tt::ExternElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::ExternElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    StringRef symbol = op.getSymbol();
    if (symbol.empty())
      return rewriter.notifyMatchFailure(op, "extern_elementwise missing symbol");

    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    if (!module)
      return failure();

    Type resTy = op.getResult().getType();

    // 情况 A：纯标量调用 -> 直接替换为 func.call @symbol(...)。
    if (!isa<RankedTensorType>(resTy)) {
      SmallVector<Type> argTypes(adaptor.getSrcs().getTypes());
      auto fnType = rewriter.getFunctionType(argTypes, {resTy});
      if (failed(getOrDeclareFunc(module, loc, symbol, fnType, rewriter)))
        return rewriter.notifyMatchFailure(op, "conflicting extern declaration");
      rewriter.replaceOpWithNewOp<func::CallOp>(op, symbol, TypeRange{resTy},
                                                adaptor.getSrcs());
      return success();
    }

    // 情况 B：张量逐元素调用 -> 构造 linalg.generic，循环体内对每个标量元素调 func.call。
    auto tensorResTy = cast<RankedTensorType>(resTy);
    if (!tensorResTy.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "expected static-shape tensor");

    SmallVector<Type> elemArgTypes;
    for (Value src : adaptor.getSrcs()) {
      auto srcTensor = dyn_cast<RankedTensorType>(src.getType());
      if (!srcTensor || srcTensor.getShape() != tensorResTy.getShape())
        return rewriter.notifyMatchFailure(op, "mismatched operand tensor shape");
      elemArgTypes.push_back(srcTensor.getElementType());
    }
    Type elemResTy = tensorResTy.getElementType();
    auto fnType = rewriter.getFunctionType(elemArgTypes, {elemResTy});
    if (failed(getOrDeclareFunc(module, loc, symbol, fnType, rewriter)))
      return rewriter.notifyMatchFailure(op, "conflicting extern declaration");

    unsigned rank = tensorResTy.getRank();
    AffineMap idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> indexingMaps(adaptor.getSrcs().size() + 1, idMap);
    SmallVector<utils::IteratorType> iterTypes(rank, utils::IteratorType::parallel);

    Value emptyOut = tensor::EmptyOp::create(rewriter, loc, tensorResTy.getShape(),
                                             elemResTy);
    auto generic = linalg::GenericOp::create(
        rewriter, loc, TypeRange{tensorResTy}, adaptor.getSrcs(),
        ValueRange{emptyOut}, indexingMaps, iterTypes,
        [&](OpBuilder &nested, Location bodyLoc, ValueRange blockArgs) {
          // blockArgs 前 N 个对应输入标量元素，最后一个是输出槽占位。
          ValueRange callInputs = blockArgs.drop_back(1);
          auto call = func::CallOp::create(nested, bodyLoc, symbol,
                                           TypeRange{elemResTy}, callInputs);
          linalg::YieldOp::create(nested, bodyLoc, call.getResults());
        });

    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

// 路线 2（适配 Ch02–Ch03 直接 LLVM 标量主线）：
// 将标量 tt.extern_elementwise 直接降为 llvm.call @symbol(...)。
struct ExternElementwiseToLLVM : OpConversionPattern<tt::ExternElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::ExternElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<RankedTensorType>(op.getResult().getType()))
      return rewriter.notifyMatchFailure(op, "scalarize 1D tensor before LLVM lowering");

    StringRef symbol = op.getSymbol();
    if (symbol.empty())
      return rewriter.notifyMatchFailure(op, "extern_elementwise missing symbol");

    auto module = op->getParentOfType<ModuleOp>();
    if (!module)
      return failure();

    Type resTy = getTypeConverter()->convertType(op.getResult().getType());
    if (!resTy)
      return failure();
    SmallVector<Type> argTypes(adaptor.getSrcs().getTypes());
    auto llvmFnTy = LLVM::LLVMFunctionType::get(resTy, argTypes, /*isVarArg=*/false);

    if (Operation *existing = module.lookupSymbol(symbol)) {
      auto fn = dyn_cast<LLVM::LLVMFuncOp>(existing);
      if (!fn || fn.getFunctionType() != llvmFnTy)
        return rewriter.notifyMatchFailure(op, "conflicting LLVM extern declaration");
    } else {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), symbol, llvmFnTy,
                               LLVM::Linkage::External);
    }

    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, TypeRange{resTy}, SymbolRefAttr::get(rewriter.getContext(), symbol),
        adaptor.getSrcs());
    return success();
  }
};

} // namespace

void populateExternElementwiseToLinalgPatterns(TypeConverter &converter,
                                               RewritePatternSet &patterns) {
  patterns.add<ExternElementwiseToLinalg>(converter, patterns.getContext());
}

void populateExternElementwiseToLLVMPatterns(TypeConverter &converter,
                                             RewritePatternSet &patterns) {
  patterns.add<ExternElementwiseToLLVM>(converter, patterns.getContext());
}

} // namespace mlir::triton::coral
```

### `coral_libm.c`

```c
/* Freestanding RV32F math library for Coral NPU (zero libc/libm dependencies).
 *
 * 统一服务两条路径：
 * 1) 标准 `tl.exp/log/erf/sin/cos/tanh` -> MLIR `ConvertMathToLibmPass` -> `expf/logf/erff/sinf/cosf/tanhf`
 * 2) 扩展 `tl.extra.libdevice.*` -> `tt.extern_elementwise` -> 同名 C99 符号 + `__coral_rsqrt_f32`
 *
 * 两种构建方式（均使用锁定 LLVM 24 SDK；务必加 -fno-builtin 防止编译器把实现本身优化回自身调用）：
 * 1) 静态归档路线（make_elf + ld.lld --gc-sections，推荐，省 8 KiB ITCM）：
 *      clang --target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax  *        -O2 -ffreestanding -fno-builtin -fno-stack-protector -ffunction-sections  *        -c coral_libm.c -o coral_libm.o
 *      llvm-ar rcs libcoral_math.a coral_libm.o
 * 2) LLVM Bitcode 路线（make_llir + llvm.link_extern_libs）：
 *      clang --target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax  *        -O2 -ffreestanding -fno-builtin -fno-stack-protector -emit-llvm  *        -c coral_libm.c -o coral_libm.bc
 */
#include <stdint.h>

static inline uint32_t f32_to_bits(float x) {
  uint32_t b;
  __builtin_memcpy(&b, &x, sizeof(b));
  return b;
}

static inline float bits_to_f32(uint32_t b) {
  float x;
  __builtin_memcpy(&x, &b, sizeof(x));
  return x;
}

static inline float coral_fabsf(float x) {
  return bits_to_f32(f32_to_bits(x) & 0x7fffffffu);
}

static inline float coral_sqrtf(float x) {
  /* 直接发 RV32F 硬件平方根指令 fsqrt.s（不依赖 libm sqrtf）。 */
  float out;
  __asm__("fsqrt.s %0, %1" : "=f"(out) : "f"(x));
  return out;
}

float floorf(float x) {
  uint32_t bits = f32_to_bits(x);
  int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127;
  if (exp >= 23)
    return x;
  if (exp < 0) {
    if ((bits & 0x7fffffffu) == 0u)
      return x;
    return (bits >> 31) ? -1.0f : 0.0f;
  }
  uint32_t frac_mask = 0x007fffffu >> exp;
  if ((bits & frac_mask) == 0u)
    return x;
  uint32_t truncated = bits & ~frac_mask;
  float res = bits_to_f32(truncated);
  return (bits >> 31) ? (res - 1.0f) : res;
}

float ceilf(float x) {
  return -floorf(-x);
}

float __coral_rsqrt_f32(float x) {
  return 1.0f / coral_sqrtf(x);
}

/* 范围归约 + 5 阶多项式逼近 exp(x) = 2^k * exp(r)，|r| <= ln(2)/2。 */
float expf(float x) {
  if (x <= -88.0f)
    return 0.0f;
  if (x >= 88.0f)
    return bits_to_f32(0x7f800000u); /* +inf */

  const float inv_ln2 = 1.4426950408889634f;
  const float ln2 = 0.6931471805599453f;
  float kf = floorf(x * inv_ln2 + 0.5f);
  int32_t k = (int32_t)kf;
  float r = x - kf * ln2;

  float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
            r * (0.04166667f + r * 0.00833333f))));
  uint32_t scale_bits = (uint32_t)(k + 127) << 23;
  return p * bits_to_f32(scale_bits);
}

float exp2f(float x) {
  return expf(x * 0.6931471805599453f);
}

/* 范围归约 x = 2^e * m (m in [0.7071, 1.4142]) + 奇数次多项式逼近 ln(m)。 */
float logf(float x) {
  uint32_t bits = f32_to_bits(x);
  if (x <= 0.0f)
    return (x == 0.0f) ? bits_to_f32(0xff800000u) : bits_to_f32(0x7fc00000u);

  int32_t e = (int32_t)((bits >> 23) & 0xffu) - 127;
  float m = bits_to_f32((bits & 0x007fffffu) | 0x3f800000u);
  if (m > 1.41421356f) {
    m *= 0.5f;
    e += 1;
  }
  float t = (m - 1.0f) / (m + 1.0f);
  float t2 = t * t;
  float ln_m = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * 0.14285715f)));
  return (float)e * 0.6931471805599453f + ln_m;
}

float tanhf(float x) {
  if (x > 9.0f)
    return 1.0f;
  if (x < -9.0f)
    return -1.0f;
  float e2x = expf(2.0f * x);
  return (e2x - 1.0f) / (e2x + 1.0f);
}

/* Abramowitz-Stegun 7.1.26 有理逼近 erf(x)（最大绝对误差 < 1.5e-7，满足 GELU 需求）。 */
float erff(float x) {
  float ax = coral_fabsf(x);
  float t = 1.0f / (1.0f + 0.3275911f * ax);
  float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
               t * (-1.453152027f + t * 1.061405429f))));
  float res = 1.0f - poly * expf(-ax * ax);
  return (x < 0.0f) ? -res : res;
}

/* 归约到 [-pi/2, pi/2] + 7 阶泰勒多项式计算 sinf / cosf（满足 RoPE 需求）。 */
float sinf(float x) {
  const float inv_two_pi = 0.15915494309189535f;
  const float two_pi = 6.283185307179586f;
  const float pi = 3.141592653589793f;
  const float half_pi = 1.5707963267948966f;

  float k = floorf(x * inv_two_pi + 0.5f);
  float r = x - k * two_pi;
  if (r > half_pi)
    r = pi - r;
  else if (r < -half_pi)
    r = -pi - r;

  float r2 = r * r;
  return r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333338f - r2 * 0.0001984127f)));
}

float cosf(float x) {
  return sinf(x + 1.5707963267948966f);
}

/* 对应官方 07-extern-functions.py 的 asin(x)（|x| <= 1）。 */
float asinf(float x) {
  float ax = coral_fabsf(x);
  if (ax > 1.0f)
    return bits_to_f32(0x7fc00000u); /* NaN */
  const float half_pi = 1.5707963267948966f;
  float s = coral_sqrtf(1.0f - ax);
  float poly = 1.5707288f + ax * (-0.2121144f + ax * (0.0742610f - ax * 0.0187293f));
  float res = half_pi - s * poly;
  return (x < 0.0f) ? -res : res;
}
```

---

## 导航

- 上一节：[7.4 节：验收 core0 矩阵、尾块与指令状态](../ch07-matrix-zvt/04-single-core-matrix.md)
- 下一节：[8.2 节：单核累计验收、ABI v4 变长参数与 FlagGems 算子适配](02-single-core-acceptance.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
