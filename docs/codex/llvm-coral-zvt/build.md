# Coral LLVM 24（Zvt）构建、增量编译与回归指南

本文沉淀 `llvm-coral-zvt` 教程依赖的 Coral LLVM `24.0.0git`（`iree-org/llvm-project` `6cce5bca3b` + Zvt 补丁）完整构建、增量编译与测试命令。

## 1. 源码与基线清单

| 组件 | 路径 / 锚点 |
| --- | --- |
| Coral 编译器仓 | `$CORAL_ROOT/coralnpu-compiler`（`5c68026757`）；实测机为 `/home/compiler-1/work/coral` |
| LLVM 24 源码 | `coralnpu-compiler/third_party/llvm-project`（`6cce5bca3b901ec32e250fb43e88eb0fe511af93`） |
| 原始 Zvt 补丁 | `coralnpu-compiler/llvm-project-0001-add-zvt-support.patch`（9 文件 / 824 行） |
| 构建目录 | `coralnpu-compiler/out/llvm-zvt/build` |
| 安装目录（SDK） | `coralnpu-compiler/out/llvm-zvt/install` |
| 教程参考补丁 | [examples/patches/](examples/patches/) |

## 2. 首次全量配置与构建

```bash
CORAL_ROOT="${CORAL_ROOT:-$HOME/work/coral}"   # 实测机为 /home/compiler-1/work/coral
ROOT="$CORAL_ROOT/coralnpu-compiler"
SRC="$ROOT/third_party/llvm-project"
OUT="$ROOT/out/llvm-zvt"
BOOT="${RISCV_TOOLCHAIN:-$HOME/work/riscv-llvm-musl-toolchain}/.bootstrap/bin"
export PATH="$BOOT:$PATH"

# 1. 应用原始 Zvt 补丁（若已应用会自动跳过）
patch="$ROOT/llvm-project-0001-add-zvt-support.patch"
git -C "$SRC" apply --reverse --check "$patch" 2>/dev/null || git -C "$SRC" apply "$patch"

# 2. CMake 配置（开启 Assertions 供开发期捕获 DAG/MIR 断言）
cmake -S "$SRC/llvm" -B "$OUT/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$BOOT/clang" \
  -DCMAKE_CXX_COMPILER="$BOOT/clang++" \
  -DCMAKE_INSTALL_PREFIX="$OUT/install" \
  '-DLLVM_ENABLE_PROJECTS=clang;mlir;lld' \
  '-DLLVM_TARGETS_TO_BUILD=X86;RISCV;NVPTX;AMDGPU' \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=OFF -DLLVM_ENABLE_EH=OFF \
  -DLLVM_USE_LINKER=lld \
  -DLLVM_INCLUDE_TESTS=ON -DLLVM_BUILD_TESTS=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_ENABLE_BINDINGS=OFF -DLLVM_ENABLE_OCAMLDOC=OFF \
  -DLLVM_ENABLE_TERMINFO=OFF -DLLVM_ENABLE_LIBEDIT=OFF \
  -DCLANG_INCLUDE_TESTS=OFF \
  -DMLIR_INCLUDE_TESTS=OFF -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DLLVM_PARALLEL_COMPILE_JOBS=24 -DLLVM_PARALLEL_LINK_JOBS=2 \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

# 3. 编译核心与测试辅助工具
cmake --build "$OUT/build" --parallel 24
cmake --build "$OUT/build" --parallel 24 --target FileCheck not count split-file
```

> **提示**：如当前机器同时运行 `triton-coral`，建议日常实验只增量构建 `$OUT/build/bin`，确认全部 lit 测试无误后再决定是否覆盖 `$OUT/install`。

## 3. 应用本教程增量补丁（可选一键复现）

`examples/patches/` 中保存了按教程章节整理的参考补丁，可在干净的 Zvt 基线上检查或应用：

```bash
# 在教程根目录（docs/codex/llvm-coral-zvt）执行；git -C 会先切到 $SRC，补丁路径必须是绝对路径
PATCH="$PWD/examples/patches/01-coral-zvt-backend-enhancements.patch"
git -C "$SRC" apply --check "$PATCH"
git -C "$SRC" apply "$PATCH"
```

## 4. 日常秒级增量编译

只改了 `RISCV*.td` 或 `RISCV*.cpp` 时，无需全量编译，直接按需构建目标工具：

```bash
CORAL_ROOT="${CORAL_ROOT:-$HOME/work/coral}"
BOOT="${RISCV_TOOLCHAIN:-$HOME/work/riscv-llvm-musl-toolchain}/.bootstrap/bin"
export PATH="$BOOT:$PATH"
BUILD="${CORAL_BUILD:-$CORAL_ROOT/coralnpu-compiler/out/llvm-zvt/build}"

# 仅改 RISCV 后端 TableGen / C++（通常 10~30 秒）
ninja -C "$BUILD" -j 24 llc llvm-mc llvm-mca llvm-objdump

# 改了 IntrinsicsRISCVZvt.td 时追加 opt
ninja -C "$BUILD" -j 24 opt llc llvm-mc llvm-mca llvm-objdump

# 验证 Clang Driver / Builtins / <riscv_zvt.h> 时追加 clang、riscv-resource-headers 和 llvm-readelf
# （16 GiB 内存机器建议 -j 12，防止 lld 并行链接 OOM；若源码目录曾整体移动过，请确认 CMakeCache.txt 中 CMAKE_HOME_DIRECTORY 与当前路径一致）
ninja -C "$BUILD" -j 24 clang riscv-resource-headers llvm-readelf
```

## 5. 一键运行全部教程示例与 lit 回归

```bash
# 以下命令在教程根目录（docs/codex/llvm-coral-zvt）执行；SRC / BUILD 同第 2、4 节
SRC="${SRC:-${CORAL_ROOT:-$HOME/work/coral}/coralnpu-compiler/third_party/llvm-project}"
BUILD="${BUILD:-${CORAL_BUILD:-${CORAL_ROOT:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/build}}"

# 1. 文档链接、锚点与围栏自检
python3 -B examples/check_docs.py

# 2. 一键验证 examples/ 下全部 17 项实测样例（含 <riscv_zvt.h> C->ELF、Sema 与 VSETVLI 精度校验）
bash examples/verify_examples.sh "$BUILD/bin"

# 3. 运行 12 项 LLVM Zvt lit、2 项 Clang Zvt 测试与 RISCV MC/MCA 全量回归门禁
"$BUILD/bin/llvm-lit" -v \
  "$SRC/llvm/test/MC/RISCV/rvv/zvt.s" \
  "$SRC/llvm/test/MC/RISCV/zvt-basic.s" \
  "$SRC/llvm/test/MC/RISCV/zvt-matmul.s" \
  "$SRC/llvm/test/CodeGen/RISCV/zvt-cpu.ll" \
  "$SRC/llvm/test/CodeGen/RISCV/zvt-vsetvli.mir" \
  "$SRC/llvm/test/CodeGen/RISCV/zvt-alt-fmm.ll" \
  "$SRC/llvm/test/CodeGen/RISCV/zvt-vtse64.ll" \
  "$SRC/llvm/test/CodeGen/RISCV/zvt-sched.mir" \
  "$SRC/llvm/test/CodeGen/RISCV/zvt-sched-barrier.mir" \
  "$SRC/llvm/test/CodeGen/RISCV/zvt-hazard-verifier.mir" \
  "$SRC/llvm/test/Transforms/GVN/RISCV/zvt-vtmv-side-effects.ll" \
  "$SRC/llvm/test/tools/llvm-mca/RISCV/coral-zvt.s"

"$BUILD/bin/llvm-lit" --no-progress-bar \
  "$SRC/llvm/test/MC/RISCV" \
  "$SRC/llvm/test/tools/llvm-mca/RISCV"
```
