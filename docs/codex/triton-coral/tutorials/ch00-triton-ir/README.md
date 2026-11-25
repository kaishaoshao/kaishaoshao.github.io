# 第 0 章：读懂 Triton 源码、TTIR 和后端中间产物

本章用工程里已有的 kernel 学读 IR。先分清编译期值、运行时参数和逻辑 program，再确认每一层打印的到底是哪一种 IR。只需能运行已有的 Triton Python 环境，不要求已实现 Coral ELF 或设备驱动。

Coral 核包含 RISC-V 标量、向量和矩阵执行资源。第 2 章的 `core0` 计算在 NPU 核内进行，控制 SoC 模型中另外有 PicoRV32 启动和管理它。需要区分指令、ABI 和存储时，见 [同一套 ISA 下的 CPU 与 Coral](../../tutorial.md#同一套-risc-v-isa-下coral-单核与通用-cpu-的差别)。

## 0.1 从标量和向量加法读起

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

| Triton 写法 | 在 TTIR 找什么 | 为什么值得看 |
| --- | --- | --- |
| `@triton.jit` 函数、`tl.constexpr` | `tt.func` 的形参及函数体中的 `arith.constant` | `N` 来自运行时，`BLOCK` 用于特化，生成代码的形参里没有 BLOCK。 |
| `tl.program_id(0)` / `tl.num_programs(0)` | `tt.get_program_id x` / `tt.get_num_programs x` | 逻辑坐标和总 program 数独立于物理核分配。 |
| `tl.arange(0, BLOCK)`、标量加张量 | `tt.make_range`、`tt.splat`、张量 `arith.addi` | 一个 Triton block 是逻辑元素集合。Coral 可以先用循环，再按 RVV 的实际 `vl` 分段。 |
| `base + offsets` | `tt.addptr` | 上游偏移以元素为单位。对 i32 每个元素对应四字节地址间隔。 |
| `tl.load` / `tl.store` | `tt.load` / `tt.store` 的 mask 和 load 的 other | 检查谓词是否同时保护访存与写回，留意 load 和 store 使用不同 mask 的情况。 |
| `x[:, None]`、广播、`tl.trans` | `tt.expand_dims`、`tt.broadcast`、`tt.trans` | 逻辑坐标映射和内存 stride 分别检查。 |
| 动态 `for`、`while`、`if` | `scf.for`、`scf.while`、`scf.if` | 从 `iter_args` 和 `yield` 跟踪跨迭代状态。constexpr 条件可在前端消失。 |
| `tl.sum`、`tl.dot` | `tt.reduce`、`tt.dot` | 拿到算术与布局信息后，再决定标量、RVV 或 Zvt 的实现。 |

`N=37, BLOCK=16` 时，逻辑 Grid 为 `(3,1,1)`。program 2 生成索引 `32..47`，其中只有 `32..36` 可以访存。运算产物里的固定 `tensor<16xi32>` 体现逻辑宽度，硬件一次处理多少元素由后端决定。 [Triton 的 load 语义](https://triton-lang.org/main/python-api/generated/triton.language.load.html)

## 0.2 从真实前端生成 TTIR 和断言

按 [第一次运行](../../plan.md#第一次运行) 设置工具路径。在 WSL 使用 `/home/kaikai/work/coral/triton-coral` 的 venv，并将 `CORAL_LLVM_BUILD` 指向锁定 SDK 的 install 或 build 根目录。

```bash
export TRITON_BACKENDS_IN_TREE=1
dump="$CORAL_TEST_OUT/ch00"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S2 --cumulative \
  --case S1.add --case S2.vector-add --output "$dump"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=VECADD \
  --input-file="$dump/S2.vector-add.0.ttir"
rg -n 'tt\.(func|make_range|addptr|load|store)|arith.cmpi' "$dump/S2.vector-add.0.ttir"
```

比较 `S1.add.0.ttir` 和 `S2.vector-add.0.ttir` 的签名、常量、访存类型。`FileCheck` 用捕获变量跟踪同一个 mask 的 SSA 值，避免仅凭 op 数量判断正误。`FRONTEND ONLY` 表示生成并验证了 TTIR。

## 0.3 在正式编译入口按阶段与按 pass 打印

先创建本次专用输出目录，再用同一个 Triton 解释器环境运行编译脚本。下面以 `triton.compile(ASTSource(...))` 编译同一个 `vector_add`；此处只检查编译产物。

```bash
log_dir=$(mktemp -d /tmp/coral-ir-XXXXXX)
TRITON_CACHE_DIR="$log_dir/cache" TRITON_ALWAYS_COMPILE=1 \
TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR="$log_dir/stages" \
TRITON_STORE_BINARY_ONLY=0 MLIR_ENABLE_DUMP=vector_add \
MLIR_DUMP_PATH="$log_dir/passes.log" \
PYTHONPATH="$CORAL_TUTORIAL" "$CORAL_PYTHON" - <<'PY'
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

| 要找什么 | 打开哪里 |
| --- | --- |
| Triton 格式的函数、布局和 mask | `*.ttir` |
| TTS/SCF/Linalg、bufferized IR | 第 5 章接入对应 stage 后的 `*.structured`、`*.bufferized` |
| 每个 MLIR pass 的输入 | `passes.log`，仅覆盖调用了 `pm.enable_debug()` 的 pass manager |
| 真正的 LLVM IR | `*.llir`，看是否有 `define`、`target triple`，再用 `opt -passes=verify` |
| 设备二进制及指令 | `*.elf`，先用 `llvm-readelf -h -l`，再用 `llvm-objdump -d` |

后端骨架阶段可能已经出现 `*.llir` 和 `*.elf` 文件，先根据内容验证阶段是否接通。缓存命中也可能跳过 pass，以上命令为本次运行使用独立缓存并强制重编译。 [Triton 调试选项](https://github.com/triton-lang/triton/blob/main/README.md)

## 0.4 快速定位问题

- **导入错误或没有 Coral**。确认 `CORAL_PYTHON`、`TRITON_BACKENDS_IN_TREE` 和当前加载的 `triton._C.libtriton`。Python 改动重启进程，原生 pass 或 binding 改动执行仓库根目录的 `scripts/build-coral.sh`。
- **前端正确，lowering 失败**。用 `triton-opt` 解析真实 TTIR，用 `mlir-opt --mlir-print-ir-after-all --mlir-print-ir-after-change` 单跑只包含上游方言的后续小段。Triton 专用 pass 需要由注册它的工具或 Python binding 运行。 [MLIR Pass 打印](https://mlir.llvm.org/docs/PassManagement/#ir-printing)
- **能生成汇编但没看到 RVV**。用 Clang 的 `-Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize` 查别名、谓词和成本模型，再对照 ELF 反汇编。第 6 章用实际执行轨迹确认 RVV 路径。 [LLVM 自动向量化](https://llvm.org/docs/Vectorizers.html)
- **有 ELF 但结果错误**。先检查该 ELF 与本次 launch 的 ABI、实际装载地址和输入字节，再核对数据写回和完成字。

下一步做 [1.1 工具链与插件骨架](../ch01-skeleton/01-toolchain-discovery.md)。
