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

`qemu-user` 在 Ubuntu 22.04 上是 QEMU 6.2，不包含 RVV 1.0。第 6 章需要 7.2 静态版，命令见 [README 的第 6–9 章参考测试](README.md#第-6-到-10-章参考测试)。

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

```bash
git -C triton-coral checkout dev/triton-coral
git -C coralnpu checkout f9ab975c
git -C coralnpu-compiler checkout 5c68026
# third_party/llvm-project 是 git 子模块，普通 clone 后必须初始化，否则第 4 节会报找不到目录
git -C coralnpu-compiler submodule update --init third_party/llvm-project

# 2.6 的仿真器命令按本地分支名读取 start.S 与 link.ld，先建同名跟踪分支
git -C coralnpu branch --track feat/coralnpu-sim origin/feat/coralnpu-sim 2>/dev/null || true
```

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
| Coral 绑定 | `"$CORAL_PYTHON" -c 'from triton._C.libtriton import coral; print(coral.hello())'` | `Hello from Coral backend!` |
| `triton-opt` | `test -x "$CORAL_TRITON_OPT"` | 退出码 0 |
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
| triton-coral | `dev/triton-coral`；1.1 基线 `4f045a9d77` | |
| coralnpu | 第 1、7、10–12 章引用 `f9ab975c` | |
| coralnpu-compiler | `5c68026` | Zvt LLVM 补丁 |
| QEMU | 7.2.0（静态） | 仅 RVV 测试需要 |

## 8. 常见故障

- **`KeyError: 'coral'`**：没有设置 `TRITON_BACKENDS_IN_TREE=1`，Triton 只发现默认后端。确认环境变量在启动 Python 前已导出。
- **`qemu-riscv32` 报非法指令（第 6 章）**：系统 QEMU 6.2 不支持 RVV 1.0。按 [README 的 6–9 章测试](README.md#第-6-到-10-章参考测试) 下载 7.2 静态版并用 `--qemu` 指定。
- **clang 版本不是 24**：Triton 构建必须使用 `$CORAL_LLVM_ROOT/bin/clang`。不要依赖系统 PATH 里的 clang，也不要把 `-mattr=...` 传给 clang（该选项属于 `llc` 与 `llvm-objdump`）。
- **`NameError: name 'true' is not defined`**：`CoralOptions` 的默认值要用 Python 的 `True`/`False`，见 README 的常见问题。
- **LLVM 链接被 OOM 杀死**：降低 `--parallel`，或把链接并行度单独压到 1–2。
- **没有 `coral-rtl-sim`**：它需要 Verilator 构建 RTL 仿真器；未构建时先用 2.6 的 QEMU 路径，设备验收再补。
