# 0.1 节：读懂 Triton 源码、TTIR 与后端中间产物

```text
【编译期（宿主机 Python + C++ MLIR）】                    【运行期（Coral 单核 RTL / 设备）】
  @triton.jit Python 源码
     │  constexpr 常量折叠 + AST 解析
     ▼
  TTIR (tt.func / tt.addptr / tt.load / tt.store)
     │  C++ MLIR Pass (Ch02 标量 / Ch03 Block / Ch05 tts+Linalg)
     ▼
  LLVM Dialect ──► RV32 LLVM IR ──► Clang+LLD (+start.S +link.ld)
                                         │
                                         ▼
                                   静态裸机 ELF ────► 装载进 8 KiB ITCM + 32 KiB DTCM
                                                      写入 ABI 参数帧 ──► core0 执行 ──► 读回输出
```

本节用工程里已有的 kernel 学读 IR。先分清编译期值、运行时参数和逻辑 program，再确认每一层打印的到底是哪一种 IR。只需能运行已有的 Triton Python 环境，不要求已实现 Coral ELF 或设备驱动。

Coral 计算核包含 RISC-V 标量、向量和矩阵执行资源。第 2 章由 Coral core0 执行 Triton 标量 kernel，覆盖访存、算术和控制流。需要区分指令、ABI 和存储时，见 [同一套 ISA 下的 CPU 与 Coral](../../README.md#同一套-risc-v-isa-下coral-单核与通用-cpu-的差别)。

## 1. 从标量和向量加法读起

先读 [标量 kernel](../../examples/kernels/s1_scalar.py) 和 [向量加法 kernel](../../examples/kernels/s2_block.py)。例如标准的 `vector_add`：

```python
@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    # pid 是逻辑 program ID。用 BLOCK 个连续位置描述一个逻辑块。
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    # 两次 load 共享 mask。屏蔽 lane 的 SSA 值来自 other，不读输入。
    x = tl.load(X + offsets, mask=valid, other=0)
    y = tl.load(Y + offsets, mask=valid, other=0)
    # store 自己携带 mask。换成无 mask store 会改变写入范围。
    tl.store(Z + offsets, x + y, mask=valid)
```

### 三个必须先分清的核心概念

1. **编译期常量（`tl.constexpr`）与运行时参数**：
   - `BLOCK: tl.constexpr` 在 Python AST 编译为 TTIR 时直接内联为常量（并决定张量静态形状如 `tensor<16xi32>`），**不会**出现在最终 `tt.func` 或设备函数的运行时形参列表中。
   - 需要注意：Triton 默认会对运行时整数参数的值 `1` 或 16 字节对齐指针做自动特化；需要确保参数真正走 ABI 槽位时，使用 `@triton.jit(do_not_specialize=("N",))`。
2. **逻辑 program / 逻辑 Grid 与物理核**：
   - `tl.program_id(axis)` 与 `tl.num_programs(axis)` 描述的是逻辑任务坐标系。
   - `N=37, BLOCK=16` 时，逻辑 Grid 为 `(3, 1, 1)`：program 0/1/2 分别处理 `0..15`、`16..31`、`32..47`（其中 program 2 只有 `32..36` 有效）。这些 program 可以先在 `core0` 上顺序跑（第 3 章），也可以分派到 1/2/4 个物理核上跑（第 11 章），源语义完全不变。
3. **逻辑块宽（`BLOCK`）与硬件位宽（`VLEN`）**：
   - TTIR 中的 `tensor<16xi32>` 表示一个逻辑块，不要求硬件有一条指令能同时算 16 个元素。后端既可以用 `scf.for` 逐元素循环（第 3 章），也可以按 RVV 的动态 `vl` 分段执行（第 6 章）。

### Triton 语法与 TTIR 映射速查表

| Triton 写法 | 在 TTIR 找什么 | 为什么值得看 |
| --- | --- | --- |
| `@triton.jit` 函数、`tl.constexpr` | `tt.func` 的形参及函数体中的 `arith.constant` | `N` 来自运行时，`BLOCK` 用于特化，生成代码的形参里没有 `BLOCK`。 |
| `tl.program_id(0)` / `tl.num_programs(0)` | `tt.get_program_id x` / `tt.get_num_programs x` | 逻辑坐标和总 program 数独立于物理核分配。 |
| `tl.arange(0, BLOCK)`、标量加张量 | `tt.make_range`、`tt.splat`、张量 `arith.addi` | 标量与张量运算前，前端先用 `tt.splat` 广播为同形状张量。 |
| `base + offsets` | `tt.addptr` | 偏移以**元素**为单位，对 `i32` 每步对应 4 字节地址间隔。 |
| `tl.load` / `tl.store` | `tt.load` / `tt.store` 的 `mask` 和 `other` | 检查谓词是否同时保护访存与写回；屏蔽 lane 绝不能触发实际物理读。 |
| `x[:, None]`、广播、`tl.trans` | `tt.expand_dims`、`tt.broadcast`、`tt.trans` | 逻辑坐标映射和内存 stride 分别检查（第 5 章重点）。 |
| 动态 `for`、`while`、`if` | `scf.for`、`scf.while`、`scf.if` | 从 `iter_args` 和 `yield` 跟踪跨迭代状态；`constexpr` 条件会在前端被折叠。 |
| `tl.sum`、`tl.dot` | `tt.reduce`、`tt.dot` | 拿到算术与布局信息后，再决定标量、RVV 或 Zvt 的实现。 |

参考文档：[Triton `tl.load` 语义](https://triton-lang.org/main/python-api/generated/triton.language.load.html)。

## 2. 从真实前端生成 TTIR 和断言

按 [第一次运行](../../README.md#第一次运行) 设置工具路径。使用 `$CORAL_WORKSPACE/triton-coral` 的 `.venv`，并将 `CORAL_LLVM_BUILD` 指向锁定 SDK 的 install 或 build 根目录。

```bash
export TRITON_BACKENDS_IN_TREE=1
dump="$CORAL_TEST_OUT/ch00"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S2 --cumulative   --case S1.add --case S2.vector-add --output "$dump"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=VECADD   --input-file="$dump/S2.vector-add.0.ttir"
rg -n 'tt\.(func|make_range|addptr|load|store)|arith.cmpi' "$dump/S2.vector-add.0.ttir"
```

预期：`dump_ttir.py` 打印 `FRONTEND ONLY (coral): 3 TTIR specializations verified.`；两条 `FileCheck`/`rg` 命令退出码 0。

比较 `S1.add.0.ttir` 和 `S2.vector-add.0.ttir` 的签名、常量、访存类型。`FileCheck` 用捕获变量（如 `[[MASK:%.+]]`）跟踪同一个 mask 的 SSA 值，避免仅凭 op 数量判断正误。`FRONTEND ONLY` 表示仅生成并验证了 TTIR，尚未做设备执行。

## 3. 在正式编译入口按阶段与按 Pass 打印

用 `triton.compile(ASTSource(...))` 可以离线跑完编译阶段而不触发设备 launch，并把每个阶段及每个 Pass 的 IR 转储出来：

```bash
log_dir=$(mktemp -d /tmp/coral-ir-XXXXXX)
TRITON_CACHE_DIR="$log_dir/cache" TRITON_ALWAYS_COMPILE=1 TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR="$log_dir/stages" TRITON_STORE_BINARY_ONLY=0 MLIR_ENABLE_DUMP=vector_add MLIR_DUMP_PATH="$log_dir/passes.log" PYTHONPATH="$CORAL_TUTORIAL" "$CORAL_PYTHON" - <<'PY'
from triton import compile
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from kernels.s2_block import vector_add

# 明确指定 Coral，离线生成编译产物，不触发 kernel 启动。
signature = {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32", "BLOCK": "constexpr"}
src = ASTSource(vector_add, signature, {"BLOCK": 16})
compiled = compile(src, target=GPUTarget("coral", "coral-rv32", 1))
print(sorted(compiled.asm))
PY
find "$log_dir" -maxdepth 3 -type f | sort
```

预期：`print(sorted(compiled.asm))` 输出包含 `ttir`、`llir`、`elf` 等阶段名；`find` 列出 `stages/`、`cache/` 下的文件。

| 要找什么 | 打开哪里 |
| --- | --- |
| Triton 前端函数、布局和 mask | `*.ttir` |
| TTS/SCF/Linalg、bufferized IR | 第 5 章接入对应 stage 后的 `*.structured`、`*.bufferized` |
| 每个 MLIR pass 的输入输出变化 | `passes.log`（仅覆盖调用了 `pm.enable_debug()` 的 pass manager） |
| 真正的 LLVM IR | `*.llir`，看是否有 `define`、`target triple`，再用 `opt -passes=verify` 检查 |
| 设备二进制及指令 | `*.elf`，先用 `llvm-readelf -h -l`，再用 `llvm-objdump -d` |

后端骨架阶段可能已经出现占位的 `*.llir` 和 `*.elf` 文件，要先根据内容判断是否已接通真实 lowering。缓存命中会跳过 Pass，因此调试时常配合独立 `TRITON_CACHE_DIR` 和 `TRITON_ALWAYS_COMPILE=1`。 [Triton 调试选项](https://github.com/triton-lang/triton/blob/main/README.md)

## 4. 常见排错思路

- **导入错误或找不到 Coral 后端**：确认 `CORAL_PYTHON`、`TRITON_BACKENDS_IN_TREE=1` 和实际加载的 `triton._C.libtriton` 路径。改动 Python 重启进程即可；改动 C++ Pass 或 nanobind 绑定需重新构建扩展（`scripts/build-coral.sh`）。
- **前端正确，lowering 失败**：用 `triton-opt` 解析真实 TTIR；对只含上游方言的子段，可用 `mlir-opt --mlir-print-ir-after-all --mlir-print-ir-after-change` 定位具体失败的 Pass。 [MLIR Pass 打印](https://mlir.llvm.org/docs/PassManagement/#ir-printing)
- **能生成汇编但没看到 RVV**：用 Clang 的 `-Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize` 查别名、谓词和成本模型，再对照反汇编。 [LLVM 自动向量化](https://llvm.org/docs/Vectorizers.html)
- **有 ELF 但读回结果错误**：按“ABI 帧字节 → 实际装载地址 → 入口与参数寄存器 → 数据写回与 `fence` → 完成字”五步逐段排查。

下一步学习 [0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](02-mlir-tablegen-and-passes.md)。

---

## 导航

- 上一页：[第 0 章导读](README.md)
- 下一节：[0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](02-mlir-tablegen-and-passes.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
