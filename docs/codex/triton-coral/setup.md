# 环境搭建与验收清单

> 适用环境：Ubuntu 22.04 / WSL2（本教程的验证环境）。其他发行版请替换包管理器与 QEMU 包名。
>
> 本文按 2026-12-05 的验证环境整理，版本与提交见第 7 节。构建脚本以各仓库自带的 README 为准；本页只保留跑通教程所需的最小步骤。

## 1. 资源与依赖

| 项目 | 要求 | 说明 |
| --- | --- | --- |
| 系统 | Ubuntu 22.04（WSL2 可用） | 教程命令按 bash 编写 |
| 磁盘 | ≥ 40 GB 可用 | 本机实测：`coralnpu-compiler` 连同 LLVM 构建产物 21 GB，`triton-coral` 源码与构建 2.9 GB |
| 内存 | 建议 ≥ 16 GB | LLVM 链接阶段占用较高 |
| CPU | 8 核以上 | 并行度按 `nproc` 设置 |

```bash
sudo apt update
sudo apt install -y build-essential clang lld cmake ninja-build ccache git curl \
  zlib1g-dev liblz4-dev python3.10 python3.10-venv qemu-user
```

> **初学者必读：什么时候用 Coral RTL（`coral-rvv-sim`），什么时候用 `qemu-riscv32`？**
> - **主线裸机 ELF（第 2.6–5 章及全部正式后端）**：统一运行在 **Coral 单核 Verilator RTL 仿真器（`coral-rvv-sim`）**，见下文第 6 节构建步骤，**不需要** Linux/QEMU 双套启动脚本。
> - **独立 C 叶函数参考测试（第 6 / 8 章 `examples/ch06`、`examples/ch08`）**：为了在宿主上快速做数值回归（如 `libcoral_math.a`、`collectives.c`），独立参考脚本支持可选的用户态 `qemu-riscv32`（Ubuntu 22.04 自带 6.2 不含 RVV 1.0，仅运行第 6 章 QEMU 256-bit VLEN 对比时才需要 7.2 静态版，命令见 [README 第 6 到 10 章参考测试](README.md#第-6-到-10-章参考测试)）。

## 2. 目录布局

三个仓库必须是同级目录，教程的默认路径与构建脚本都按这个布局解析：

```text
$CORAL_WORKSPACE/            # 默认 $HOME/work/coral
├── triton-coral/            # Learn-Compiler/triton：Triton 后端主线
├── coralnpu/                # Learn-Compiler/coralnpu：RTL、固件与仿真器
└── coralnpu-compiler/       # Learn-Compiler/coralnpu-compiler：LLVM 24 与 Zvt 补丁
```

## 3. 获取源码

```bash
export CORAL_WORKSPACE="${CORAL_WORKSPACE:-$HOME/work/coral}"
mkdir -p "$CORAL_WORKSPACE" && cd "$CORAL_WORKSPACE"

git clone https://github.com/Learn-Compiler/triton.git triton-coral
git clone https://github.com/Learn-Compiler/coralnpu.git
git clone https://github.com/Learn-Compiler/coralnpu-compiler.git
```

各节引用的固定点不同，按目的选择检出；检出后用 `git rev-parse HEAD` 记录实际提交，写进你的实验报告：

| 仓库 | 检出 | 用途 |
| --- | --- | --- |
| `triton-coral` | `dev/triton-coral`；逐字复现 1.1 时用 `4f045a9d77` | 后端主线，第 1–9 章（官方单核）+ 第 10–12 章（实验多核） |
| `coralnpu` | 第 1、7、10–12 章引用 `f9ab975c`（在 `origin/dev/ncoral-hbf-3dpim` 上）；2.6 的仿真器用 `feat/coralnpu-sim` 分支 | RTL、固件、`coral-rtl-sim` |
| `coralnpu-compiler` | `5c68026` | LLVM 24 源码与 `llvm-project-0001-add-zvt-support.patch` |

选择你的学习模式检出 `triton-coral`（二选一）：

- **模式 A（从零亲手敲代码，推荐初学者）**：从干净上游基线 `4f045a9d77` 切出自己的练习分支 `my-coral-practice`，跟着第 1.1 节一步步写出 `coral` 后端；
- **模式 B（直接运行/对照参考实现）**：直接检出 `dev/triton-coral`。

```bash
# 模式 A（初学者从零动手推荐）：
git -C triton-coral checkout -b my-coral-practice 4f045a9d77
# 模式 B（直接体验已建好的骨架）：
# git -C triton-coral checkout dev/triton-coral

git -C coralnpu checkout feat/coralnpu-sim
git -C coralnpu-compiler checkout 5c68026
# third_party/llvm-project 是 git 子模块，普通 clone 后必须初始化，否则第 4 节会报找不到目录
git -C coralnpu-compiler submodule update --init third_party/llvm-project
```

> 注：官方单核仿真器 `coral-rvv-sim` 位于 `coralnpu` 的 `feat/coralnpu-sim` 分支；后续仅在进入第 7 章 Zvt RTL 或第 10–12 章魔改多核实验时，才需要额外参考提交 `f9ab975c`。

## 4. 构建 LLVM 24（含 Zvt）

`coralnpu-compiler` 自带 `third_party/llvm-project` 和 Zvt 补丁。补丁可重复执行，已应用时会跳过：

```bash
cd "$CORAL_WORKSPACE/coralnpu-compiler"
patch=llvm-project-0001-add-zvt-support.patch
git -C third_party/llvm-project apply --reverse --check "$patch" 2>/dev/null || \
  git -C third_party/llvm-project apply "$patch"

cmake -G Ninja -S third_party/llvm-project/llvm -B out/llvm-zvt/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_INSTALL_PREFIX="$PWD/out/llvm-zvt/install" \
  '-DLLVM_ENABLE_PROJECTS=clang;mlir;lld' \
  '-DLLVM_TARGETS_TO_BUILD=X86;RISCV;NVPTX;AMDGPU' \
  -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_ENABLE_RTTI=OFF -DLLVM_ENABLE_EH=OFF \
  -DLLVM_USE_LINKER=lld \
  -DLLVM_INCLUDE_TESTS=ON -DLLVM_BUILD_TESTS=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_ENABLE_BINDINGS=OFF -DLLVM_ENABLE_OCAMLDOC=OFF \
  -DLLVM_ENABLE_TERMINFO=OFF -DLLVM_ENABLE_LIBEDIT=OFF \
  -DCLANG_INCLUDE_TESTS=OFF \
  -DMLIR_INCLUDE_TESTS=OFF -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF

cmake --build out/llvm-zvt/build --parallel "$(nproc)"
cmake --install out/llvm-zvt/build
cmake --build out/llvm-zvt/build --parallel "$(nproc)" --target FileCheck not count
install -m 755 out/llvm-zvt/build/bin/{FileCheck,not,count} out/llvm-zvt/install/bin/
```

首次全量构建以小时计。产物固定在 `out/llvm-zvt/install`，教程的 `CORAL_LLVM_ROOT` 默认指向这里。

## 5. 构建 Triton 后端

```bash
cd "$CORAL_WORKSPACE/triton-coral"
python3.10 -m venv .venv
. .venv/bin/activate
pip install -r python/requirements.txt

LLVM="$CORAL_WORKSPACE/coralnpu-compiler/out/llvm-zvt/install"
cmake -G Ninja -S . -B build/coral-llvm24 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$LLVM/bin/clang" -DCMAKE_CXX_COMPILER="$LLVM/bin/clang++" \
  -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld \
  -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld \
  -DLLVM_SYSPATH="$LLVM" \
  -DLLVM_DIR="$LLVM/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM/lib/cmake/mlir" \
  -DLLD_DIR="$LLVM/lib/cmake/lld" \
  -DTRITON_VERSION=3.9.0 \
  -DTRITON_BUILD_PYTHON_MODULE=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python" \
  -Dnanobind_DIR="$PWD/.venv/lib/python3.10/site-packages/nanobind/cmake"

cmake --build build/coral-llvm24 --parallel "$(nproc)"

# 让 venv 直接导入源码树；等价于可编辑安装
echo "$PWD/python" > .venv/lib/python3.10/site-packages/triton.pth
```

离线机器需要额外加 `-DTRITON_OFFLINE_BUILD=ON -DJSON_SYSPATH=<nlohmann/json 路径>`，否则构建会尝试下载 JSON 依赖。也可以按 `triton-coral/README.md` 的 “Building with a custom LLVM” 用 `pip install -e .` 完成第 5 步，二者选一。

## 5.5 构建单核 Verilator RTL 仿真器（`coral-rvv-sim`，2.6 起必需）

从 [2.6 节](tutorials/ch02-scalar-single-core/06-single-core-execution.md) 开始，全书裸机 ELF 统一运行在真实 Coral 单核 Verilator RTL 仿真器上（原生支持 `RV32IMF_Zve32f` + `VLEN=128`）。前面第 1 节已安装 `liblz4-dev` 与 `zlib1g-dev`，在 `coralnpu` 的 `feat/coralnpu-sim` 分支一键构建即可：

```bash
cd "$CORAL_WORKSPACE/coralnpu"
git checkout feat/coralnpu-sim
bash ./build-sim.sh --target rtl
ls -lh out/coral-sim/bin/coral-rvv-sim
```

> 首次构建会自动下载 Bazel 并编译 Verilator RTL，约需 5–10 分钟；若报错 `fatal error: lz4.h: No such file or directory`，执行 `sudo apt install -y liblz4-dev zlib1g-dev` 后重跑即可。如果只是先学习第 1.1–2.5 节（纯编译器与 ELF 生成），也可以等到进入 2.6 节前再执行本步。

## 5.6 怎么跑仿真：两种 Verilator RTL 仿真器对照

CoralNPU 官方仓库包含两套**不同构建配置**的 Verilator RTL 仿真器：

| 仿真器 | 构建配置（`flags.bzl`） | 支持指令 | 用途 |
| --- | --- | --- | --- |
| **`coral-rvv-sim`**（默认） | `RVV_CORE_MINI_AXI_VOPTS`（`-DVLEN_128 -DZVE32F_ON`） | `RV32IMF_Zicsr_Zve32f`（**不含 `-DZVT_ON`**） | 跑通第 2.6–9 章全部单核 JIT、中端管线、`01–05/07` 与 FlagGems |
| **`smoke_die_vme`**（Zvt 专用） | `VME_CORE_MINI_AXI_VOPTS`（加 `--enableVme=True -DZVT_ON -DZVTBF16FMM_ON`） | 上述全部 + **真实 Zvt 矩阵指令**（`vtmms.tvv` / `vtfmm.tvv`） | 实跑 `coral_zvt.S` 与官方 `zvt.c`（需装 `bazel` + `verilator` + `java`） |

### 跑单核 RVV 仿真（`coral-rvv-sim`）

```bash
export TRITON_DEFAULT_BACKEND=coral
export TRITON_BACKENDS_IN_TREE=1
export CORAL_LLVM_ROOT=/path/to/llvm-zvt/install
export CORAL_RTL_SIM=/path/to/coral-sim/bin/coral-rvv-sim
export CORAL_ENABLE_RVV=1
# 可选：auto（默认，1D 仿射核走 structured）/ structured / direct
export CORAL_PIPELINE=auto

# 方式 A：直接跑教程回归脚本
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L04/test_jit_rtl.py
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L08/test_official_and_flaggems_rtl.py
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L08/test_structured_pipeline_rtl.py
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L08/test_flaggems_accuracy_and_structured_rtl.py

# 方式 B：直接调用 coral-rvv-sim 跑单个已注入 ABI 帧的裸机 ELF
"$CORAL_RTL_SIM" /path/to/core0.elf --cycles=200000 --dump_memory=/tmp/memory.bin
```

### 跑 Zvt 矩阵仿真（`smoke_die_vme`）

```bash
# 1) 在装有 Bazel 9.1.0 + Verilator + Java 的构建机上（coralnpu 分支 feat/ncoral-dma-events-zvt）
python3 experiments/multicore/tools/die/build_sim.py --vme --jobs 12
# 产物：bazel-bin/experiments/multicore/smoke_die_vme

# 2) 在无 Verilator 的机器上验证真实 Zvt ELF 编码与 K-major 参考数值
.venv/bin/python -u -B third_party/coral/unittest/L07/test_zvt_codegen_e2e.py
```

## 6. 环境变量与验收

把下面写入 `~/.coral-env`，每个新终端 `source ~/.coral-env`：

```bash
export CORAL_WORKSPACE="$HOME/work/coral"
export CORAL_REPO="$CORAL_WORKSPACE/triton-coral"
export CORAL_PYTHON="$CORAL_REPO/.venv/bin/python"
export CORAL_LLVM_ROOT="$CORAL_WORKSPACE/coralnpu-compiler/out/llvm-zvt/install"
export CORAL_LLVM_BUILD="$CORAL_LLVM_ROOT"
export CORAL_TRITON_OPT="$CORAL_REPO/build/coral-llvm24/bin/triton-opt"
export CORAL_FILECHECK="$CORAL_LLVM_ROOT/bin/FileCheck"
export CORAL_RTL_SIM="$CORAL_WORKSPACE/coralnpu/out/coral-sim/bin/coral-rvv-sim"
export CORAL_TEST_OUT="$(mktemp -d /tmp/coral-tutorial-XXXXXX)"
export TRITON_BACKENDS_IN_TREE=1
```

在文档仓库根目录设置教程路径，然后逐项验收：

```bash
export CORAL_TUTORIAL="$PWD/docs/codex/triton-coral/examples"
# 可选：无硬件时验证适配器调用链；它总是失败，不产生执行证据
# export CORAL_ADAPTER="$CORAL_TUTORIAL/adapter_stub.py"
```

| 检查 | 命令 | 期望 |
| --- | --- | --- |
| LLVM 版本 | `"$CORAL_LLVM_ROOT/bin/llvm-config" --version` | `24.0.0git` |
| RISC-V 目标 | `"$CORAL_LLVM_ROOT/bin/clang" --print-targets` | 输出含 `riscv32` |
| Triton 版本 | `"$CORAL_PYTHON" -c 'import triton; print(triton.__version__)'` | `3.9.0` |
| Coral 绑定 | `"$CORAL_PYTHON" -c 'from triton._C.libtriton import coral; print(coral.hello())'` | 模式 B 立即可见 `Hello from Coral backend!`（模式 A 在学完 1.1 后验收） |
| `triton-opt` | `test -x "$CORAL_TRITON_OPT"` | 退出码 0 |
| 单核 RTL 仿真器 | `test -x "$CORAL_RTL_SIM"` | 退出码 0（2.6 节起需要） |
| 教程自检 | `"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py -q` | `OK` |

全部通过后回到 [第一次运行](README.md#第一次运行)，执行 `dump_ttir.py` 应看到 `FRONTEND ONLY (coral): 1 TTIR specializations verified.`。

## 7. 版本清单

| 组件 | 验证版本 | 备注 |
| --- | --- | --- |
| Ubuntu | 22.04（WSL2） | |
| Python | 3.10.12 | venv 建在 `triton-coral/.venv` |
| LLVM | `24.0.0git`（`iree-org/llvm-project` `6cce5bca3b` + Zvt 补丁） | `coralnpu-compiler/third_party/llvm-project` |
| Triton | 3.9.0 | `-DTRITON_VERSION=3.9.0` |
| nanobind | 2.10.2 | 由 `python/requirements.txt` 锁定 |
| triton-coral | 练习分支 `dev/triton-coral`（1.1 基线 `4f045a9d77`）；**完整单核 v1.0 分支 `coral-tutorial-v1 @ a340cda660`** | 默认 `CORAL_PIPELINE=auto` |
| Python 依赖（零环境变量模式） | `.venv` 安装 `torch`（CPU）、`numpy`、`tabulate` 并注册 `triton.backends` `entry_points.txt` | `compiler.py` / `rtl_transport.py` 自动探测同级 `llvm-zvt/install` 与 `coral-sim/bin/coral-rvv-sim` |
| coralnpu | 第 1、7、10–12 章引用 `f9ab975c` | |
| coralnpu-compiler | `5c68026` | Zvt LLVM 补丁 |
| QEMU | 7.2.0（静态） | 仅 RVV 测试需要 |

## 8. 常见故障

- **`KeyError: 'coral'`**：没有设置 `TRITON_BACKENDS_IN_TREE=1`，Triton 只发现默认后端。确认环境变量在启动 Python 前已导出。
- **`qemu-riscv32` 报非法指令（第 6 章独立参考）**：系统 QEMU 6.2 不支持 RVV 1.0。若仅验证 `VLEN=128` 可直接使用 Coral RTL（`coral-rvv-sim`）与 `check_rvv_codegen.py`；若需跑 QEMU 256-bit 对比，按 [README 第 6 到 10 章参考测试](README.md#第-6-到-10-章参考测试) 下载 7.2 静态版并用 `--qemu` 指定。
- **clang 版本不是 24**：Triton 构建必须使用 `$CORAL_LLVM_ROOT/bin/clang`。不要依赖系统 PATH 里的 clang，也不要把 `-mattr=...` 传给 clang（该选项属于 `llc` 与 `llvm-objdump`）。
- **`NameError: name 'true' is not defined`**：`CoralOptions` 的默认值要用 Python 的 `True`/`False`，见 README 的常见问题。
- **LLVM 链接被 OOM 杀死**：降低 `--parallel`，或把链接并行度单独压到 1–2。
- **找不到 `coral-rvv-sim` / `coral-rtl-sim`**：按本页第 5.5 节在 `coralnpu`（`feat/coralnpu-sim` 分支）运行 `bash ./build-sim.sh --target rtl` 构建单核 RTL 仿真器；若编译报缺少 `lz4.h`，安装 `liblz4-dev` 后重跑。更多编译与仿真排障见 [调试实战速查手册](debugging.md)。
- **干净 Ubuntu 24.04 主机（`compiler-1` 实测）CMake 配置与 `triton.pth` 常见坑**：
  - 链接 LLD 24 需安装 `libzstd-dev`（缺少则报 `zstd::libzstd_shared not found`）；
  - 独立调用 CMake 构建 `libtriton.so` 时需显式传入 `-DTRITON_CACHE_PATH=$HOME/.triton/cache -DTRITON_BUILD_PROTON=OFF -DTRITON_BUILD_UT=OFF -DTRITON_WHEEL_DIR=$PWD/build/coral-llvm24/wheel`；
  - 修改 `CMakeLists.txt` 触发重配时，为避免重复下载 `amd-codegen`/NVIDIA 工具包，传入 `-DTRITON_OFFLINE_BUILD=ON -DJSON_SYSPATH=$HOME/.triton/cache/json -DTRITON_AMD_CODEGEN_PATH=$PWD/third_party/amd/backend/lib/libtriton_amd_codegen.so`（以及已落盘的 `third_party/nvidia/backend/` 路径）；
  - 使用 `triton.pth` 开发模式运行前，需确认 `python/triton/backends/coral` 软链指向 `third_party/coral/backend`，并把 `build/coral-llvm24/libtriton.so` 复制到 `python/triton/_C/libtriton.so`（否则 `available_backends` 为空）。
  - 升级第 4 章 ABI v3 / JIT 时，除了复制 `driver.py`/`entry_codegen.py`/`runtime_abi.py`，还必须在 `compiler.py` 的 `make_ttir` 写入 `metadata["shared"] = 0` 与 `metadata["warp_size"] = 1`，并同步把 `runtime/entry.c.in`、`runtime/task_abi.h` 升至 `examples/ch04/device/` 版本（避免 `NcKernelArgs *` 与 `NcKernelArgsV3 *` 冲突）。
