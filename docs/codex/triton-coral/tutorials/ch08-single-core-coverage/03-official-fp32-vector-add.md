# 8.3 节：在 Coral 计算核运行官方 FP32 Vector Add

## 1. 这节课做什么

`S9-03` 的工作负载练习，G5 后可开展。沿用第 3 章的一维 block、mask 和逻辑 Grid，将上游 `python/tutorials/01-vector-add.py` 的原 kernel 降到 LLVM，再生成 RV32 ELF。这里用 **同一个 Coral 计算核的标量 FP32 流水线** 建立数值基线，第 6 章的 RVV 路径可复用相同输入和断言。

> **架构位置说明**：本节直接在第 2 章的 `TritonCoralToLLVM.cpp` 上挂载定向匹配器 [Fp32VectorAdd.cpp](../../examples/ch08/Fp32VectorAdd.cpp)，属于**最小垂直切片**，目的是在不等待第 5 章完整 TTS/Linalg 和第 6 章 RVV 自动向量化合入主线前，先验证官方 FP32 源码、RV32F 裸机启动（`mstatus.FS` / `fcsr`）及精确原地语义。正式后端收敛后，FP32 逐元素算子应统一由第 5–6 章的通用结构化与向量化主线承接，不再保留单算子定向特判。

| 修改文件 | 操作 |
| --- | --- |
| `third_party/coral/lib/TritonCoralToLLVM/Fp32VectorAdd.cpp` | 新建，复制[完整 C++ 源码](../../examples/ch08/Fp32VectorAdd.cpp)。按 SSA 分析有限的加法图，再生成带 guard 的 LLVM 循环。 |
| 同目录 `TritonCoralToLLVM.cpp`、`CMakeLists.txt` | 在现有 pass 内调用新转换，复用完整转换与 LLVM 导出。 |
| `backend/runtime/` 的启动和入口 | 实验用 [启动汇编](../../examples/ch08/fp32_start.S) 和 [v2 入口](../../examples/ch08/fp32_entry.c)。三个 FP32 指针、一个 i32 `N`，最后追加内部 context。 |

## 2. 接入现有 pass

在 `TritonCoralToLLVM.cpp` 的 `mlir::triton::coral` 命名空间声明函数，在 `runOnOperation()` 取得 module 后调用。原有 `applyFullConversion()` 保留。

```cpp
// 放在文件的 mlir::triton::coral 命名空间内。
void lowerFp32VectorAdds(ModuleOp module);

// 在 runOnOperation() 取得 ModuleOp 后调用。
lowerFp32VectorAdds(module);
```

在同目录 `add_triton_library(TritonCoralToLLVM ...)` 的源文件列表增加 `Fp32VectorAdd.cpp`，保留原有 CMake 依赖，给 `LINK_LIBS` 增加 `MLIRArithDialect`。Python 继续调用已有的 `add_to_llvmir()`。

分析从 store 检查共享的索引和 mask、两个 FP32 load、`arith.addf` 和一维连续偏移。只有数据流完全匹配，才重建函数。新函数从 ABI context 第 2 个字读取 `program_id.x`，在 `lane < BLOCK && pid * BLOCK + lane < N` 成立的分支计算三个地址，再读写并生成 `fadd float`。未匹配的 TTIR 继续由现有转换处理或给出诊断。

## 3. 对齐设备入口和地址契约

[fp32_entry.c](../../examples/ch08/fp32_entry.c) 从 v2 帧还原三个指针与运行时 `N`，并把帧本身传作 context。入口检查对齐、RV32 地址上界和逻辑坐标，允许相离缓冲和同索引的精确原地。部分重叠要保留整块旧值，首版会拒绝。Launcher 在写帧前校验分配长度和生命周期。

```c
add_kernel((const float *)(uintptr_t)x, (const float *)(uintptr_t)y,
           (float *)(uintptr_t)out, n, args);
__asm__ volatile("fence rw,rw" ::: "memory");
*(volatile uint32_t *)(uintptr_t)args->done = 1u;
```

裸机 [fp32_start.S](../../examples/ch08/fp32_start.S) 设置栈和参数，按 RV32F 设置 `mstatus.FS` 和 `fcsr`。在选定 RTL 上还要验证状态、trap 和实际指令。QEMU user-mode 使用 Linux 启动桩及相同的 `entry.o/kernel.o`，浮点上下文由 Linux 环境提供。

## 4. 编译与测试

接好 C++ 后从 Triton 根目录构建。脚本从正式 `triton.compile()` 取 LLVM IR，独立链接裸机 ELF 和 QEMU ELF。正式版再按 [2.5](../ch02-scalar-single-core/05-static-elf.md) 把启动、入口和链接资源交给 `make_elf()`。

```bash
cd "${CORAL_WORKSPACE:-$HOME/work/coral}/triton-coral"
./scripts/build-coral.sh

guide="${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}"
.venv/bin/python -B "$guide/ch08/upstream_vector.py" --repo "$PWD" \
  --sdk ../coralnpu-compiler/out/llvm-zvt/install --out /tmp/coral-fp32
```

| 产物 | 通过条件 |
| --- | --- |
| `vector-add.ttir` | FP32、`arith.addf` 和共享 mask。 |
| `vector-add.ll`、`vector-add.dis` | LLVM verifier 通过，设备 kernel 可见 `flw`、`fadd.s`、`fsw`。 |
| `summary.json` | BLOCK=64 和 128 各通过 8 个数值/保护区检查和 1 个部分重叠拒绝。覆盖空 Grid、全假 mask、尾块和精确原地。 |
| 算术负例 | 临时把 add 改为 sub，预期在本次限定的 LLVM 降级处报错。 |

隔离构建的实际 Coral 扩展已通过上述实验。G9 还需要正式 AOT/JIT 使用同一 ELF 在 Coral RTL 或硬件装载、执行，核对真实访存和读回。
