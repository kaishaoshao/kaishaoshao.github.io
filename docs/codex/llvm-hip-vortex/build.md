# 构建准备：LLVM 编译器与 Vortex SimX

更新日期为 2026-11-26（Asia/Shanghai，历史验证保留原日期）。本页汇总 LLVM、Vortex SDK/SimX 的构建与环境基线。

| 你要构建什么 | 工作目录/脚本 | 输出 | 使用时点 |
|---|---|---|---|
| 新 LLVM 23 编译器 | `llvm-project/build.sh` | `build/llvm`、`install/llvm` | L02 首次源码改动前；后续增量编译 |
| 参考 Vortex SDK/SimX | `vortex/build.sh` | `vortex/build64`、`build64/install` | L03 执行前；修改 SDK/配置后重建 |

两个脚本已经存在于本机的各自源码树，不是本 Markdown 仓库内可自动下载的文件。新 LLVM 的构建与 Vortex/HIP 扩展完成分别验收。

<a id="llvm-build"></a>

## 1. LLVM 23 编译器

源码目录：`/home/kaikai/vortex-word/llvm-project`。

完整章节顺序见 [全书目录](tutorial.md)。L01 的前端观察可以先用已安装参考 Clang 跑通，不必等待完整 LLVM 构建；L02 修改源码前需构建 LLVM 23，并重跑前面的观察实验。参考编译器和新编译器的证据分开记录。

本地分支 `dev/vortex` 基于 LLVM 官方 tag `llvmorg-23.1.4`，基线提交为 `7a941dfb2877a0b8cf30323fefa85ad019e0b0f5`。`origin` 保留为 `git@github.com:Learn-Compiler/llvm-project.git`；`upstream` 是官方 `https://github.com/llvm/llvm-project.git`。2026-11-19 源码已包含用户提交 `c447d813c43ffd97e973c7e582175a60286c1b50`（构建脚本与 L01 实验），不要重置到基线。

### 首次构建与增量构建

```bash
cd /home/kaikai/vortex-word/llvm-project

# 只生成构建目录
./build.sh --configure-only

# 配置并编译
./build.sh

# 配置、编译并安装
./build.sh --install
```

默认构建 Clang、LLD 和 LLVM，目标为：

| target | 用途 |
|---|---|
| AMDGPU | AMD GPU 后端 |
| RISCV | RISC-V 后端，后续承载 Vortex 扩展 |
| NVPTX | NVIDIA GPU 的 PTX 后端 |
| X86 | 本机 host 代码生成 |

默认 Release、assertions=ON、4 个编译任务、1 个链接任务。可用 ccache 时自动启用；可用 LLD 时使用它链接。这里构建编译器和链接器，Vortex/HIP 扩展仍由你后续实现。

构建目录是 `/home/kaikai/vortex-word/build/llvm`，安装目录是 `/home/kaikai/vortex-word/install/llvm`。

```bash
# 调整并行度
JOBS=6 ./build.sh

# 指定其他构建/安装位置
BUILD_DIR=/绝对路径/build INSTALL_DIR=/绝对路径/install ./build.sh --install

# 传入额外 CMake 参数
./build.sh -- -DLLVM_ENABLE_ASSERTIONS=OFF
```

还可设置 `CC`、`CXX`、`BUILD_TYPE`、`ASSERTIONS`、`LINK_JOBS`。

编译完成后查看版本与后端：

```bash
../build/llvm/bin/clang --version
../build/llvm/bin/llvm-config --targets-built
../build/llvm/bin/llc --version
```

检验编译器与参考 SDK 的设备编译链时，使用已有脚本并保存第一处诊断。

```bash
cd /home/kaikai/vortex-word
bash scripts/validate-compiler.sh "$PWD/build/llvm"
```

构建记录：2026-11-17 配置/dry-run 是历史记录。2026-11-19 已查询本机 Clang 23.1.4（assertions 开启）、AMDGPU/RISCV/NVPTX/X86 四个目标，并确认 llvm-mc、FileCheck、llvm-lit 工具存在；本次未重新执行完整 LLVM 编译。源码 HEAD、--version 内嵌构建修订和构建日志分别记录，不能因提交了新实验就声称二进制也重新编译。

编译器修改后优先构建受影响工具，例如：

```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 \
  --target clang llvm-mc llvm-objdump llc opt FileCheck
```

随后对自己新增的对应测试做定向 lit/FileCheck，不每次运行全部后端测试。用户目前放在 llvm/unittests/Vortex/101 的手工教学输入继续保留，但没有因为目录名是 unittests 就自动注册到 CMake/lit；正式回归分别放入 Clang CodeGen/Sema/Driver 和 LLVM MC/CodeGen/Transforms 的相应测试目录。

<a id="simx-build"></a>

## 2. 参考 Vortex SDK/SimX

```bash
cd /home/kaikai/vortex-word/vortex
./build.sh --help
./build.sh --configure-only
./build.sh -j 4 --test
```

默认 RV64、4 个 make 任务，构建设备库、host stub、SimX/runtime 并安装到 build64/install；--test 运行 native demo。日志在 build64/build.log，可通过 BUILD_DIR、TOOLDIR、INSTALL_DIR 指定其他路径；不同主配置使用独立目录，不清理或覆盖另一配置来切换位宽。

该脚本已有一次 demo PASSED 的历史执行记录；本次文档复核没有重跑它，也不将它计为新 HIP 后端执行。它复用现有参考工具链：设备库当前用 RV64 GNU 工具链，demo 的设备应用由参考 Clang 编译。精确组件来源见实际命令，不统称为“全由 LLVM 23 构建”。

A/C 的启用状态来自所选 SDK/SimX 配置；参考 Makefile 含 A 的历史参数不能作为模拟器已开启 A 的依据，见 [配置差异](chapters/02-riscv-target-and-mc/03-intrinsic-builtin-isel.md)。

### 三套互不污染的 Vortex 构建目录（默认 / A-enabled / Debug Trace）

全书第 3～9 章会用到三种不同特性的 SimX 配置，**严禁覆盖默认 `build64`**，应各自使用独立目录：

| 构建目录 | 配置差异 | 对应章节 | 切换方式 |
|---|---|---|---|
| `vortex/build64`（主线基线） | 默认 `VX_config.toml`（`EXT_A=false`、`EXT_C=false`、`ZICOND=true`、无 trace） | L03–L09 默认全部实验 | 默认 `LD_LIBRARY_PATH` / 安装目录 `lib/` |
| `vortex/build64-atomic` | 独立配置开启 `VX_CFG_EXT_A_ENABLE = true`（支持原生 `amoadd.w`） | [L06.3](chapters/06-memory-and-sync/03-atomics-and-globals.md) / [L09.1](chapters/09-verification-and-porting/01-operator-verification-suite.md) `histogram` | 编译加 `-mattr=+a`，运行时指定 `LD_LIBRARY_PATH=$VORTEX_HOME/build64-atomic/sw/runtime` |
| `vortex/build64-debug` | 在默认配置下以 `make -C sim/simx DEBUG=3` 构建（开启 `VX_DBG_DEBUG_LEVEL=3`） | [L08.2](chapters/08-debugging-and-profiling/02-simx-trace-and-disasm.md) Trace 与反汇编联动 | 运行时指定 `LD_LIBRARY_PATH=$VORTEX_HOME/build64-debug/sw/runtime` 并将输出重定向到日志 |

```bash
# 示例：独立构建 A-enabled 或 Debug Trace 变体（均不污染主线 build64）
cd /home/kaikai/vortex-word/vortex
BUILD_DIR="$PWD/build64-debug" ./build.sh --configure-only
make -C build64-debug/sim/simx DEBUG=3 -j4
make -C build64-debug/sw/runtime -j4
```

## 3. 验收范围与实际编译选项

LLVM 工具的 Release 构建类型与被测 kernel 的 -O 级别是两件事。固定 SDK 的 regression/common.mk 默认给设备代码使用 O3，validate-compiler.sh 会复用它；该脚本通过不能直接写成 O0/O2 都通过。后续按任务单独选择模式并保存真实编译命令，尤其核对最后生效的 -O、target-cpu、features、ABI 与 sysroot。

先以 SelectionDAG 为本教程代码生成路径。GlobalISel、LTO、fast-math 和完整设备库不是首个闭环的必要条件；如果命令启用了未验收路径，应诊断或在支持矩阵中明确限制。

该验证脚本还会复用参考版本的 LLD、打包器与设备静态库。即使 build.sh 构建出了新 LLD，也不能据此宣称验收已使用它。host 为 WSL x86_64 Linux，device 为 RV64 baremetal；分别记录工具路径、头文件/sysroot 与链接库，避免意外引入宿主库。

完整构建、参考 SDK 的执行和自动 HIP 启动各有对应的验收记录。设备编译链检查脚本可用于设备编译链接入排查。遇到失败时保留第一条诊断和实际编译/链接工具的路径。[ISA 覆盖矩阵](chapters/02-riscv-target-and-mc/03-intrinsic-builtin-isel.md) · [全书目录](tutorial.md)


### 一键编译所需的安装内容

第 7 章交付时，安装目录需要包含支持 Vortex HIP 的 Clang（`--offload-arch=vortex` 与 `-mcpu=vortex` 路由）、HIP 双端头文件、RV64 启动对象与设备库、设备链接及打包工具、x86_64 原生 `libhipvortex` runtime 和 SDK/SimX 后端。编译器按安装布局查找编译依赖，host 程序运行时按 rpath 找到动态库。验收同时检查默认安装和独立空目录运行。[最终验收](chapters/07-driver-and-runtime/03-streams-events-and-lifetime.md)

<a id="engineering-baseline"></a>

## 4. 环境基线

在第 2 章修改编译器或第 3 章执行设备程序前，做相应的环境核对。第 1 章前端观察可以先用已有 Clang 跑起来。便于排查的证据依次覆盖版本、完整构建、标准 RV64、参考执行和 native ABI。[第 1 章](chapters/01-hip-frontend/README.md) · [能力阶梯与环境基线](chapters/00-hardware-and-boot/01-architecture-and-ladder.md)

### 固定版本与配置

在 WSL Ubuntu-22.04 的 Bash 中记录版本。保存编译器源码 HEAD、安装工具版本、SDK 配置和本地 diff。记录填在 `/home/kaikai/vortex-word/artifacts/tutorial/t00/evidence.md`。

```bash
cd /home/kaikai/vortex-word
mkdir -p artifacts/tutorial/t00

git -C llvm-project branch --show-current
git -C llvm-project rev-parse HEAD
git -C llvm-project status --short
git -C vortex rev-parse HEAD
tools/llvm-vortex/bin/clang --version
```

按第 1 节构建 LLVM 时，用 Bash 的 `set -o pipefail` 和 `./build.sh 2>&1 | tee ../artifacts/tutorial/t00/build.log` 保存构建日志。核对版本以及 AMDGPU、RISCV、NVPTX、X86 四个 target。再按第 1 节显式构建 FileCheck 等回归工具。

### 用新 Clang 编译最小标准 RV64 函数

```bash
cd /home/kaikai/vortex-word
cat > artifacts/tutorial/t00/add.c <<'EOF'
int add(int a, int b) {
  return a + b;
}
EOF

build/llvm/bin/clang --target=riscv64-unknown-elf \
  -march=rv64imfd -mabi=lp64d -O2 -S \
  artifacts/tutorial/t00/add.c -o artifacts/tutorial/t00/add.s

build/llvm/bin/clang --target=riscv64-unknown-elf \
  -march=rv64imfd -mabi=lp64d -O2 -S -emit-llvm \
  artifacts/tutorial/t00/add.c -o artifacts/tutorial/t00/add.ll
```

验收：生成 RISC-V 汇编及 IR，能解释参数/返回值和 IR 的 target triple/DataLayout。这里没有链接 libc、没有启动代码，也没有 Vortex 指令；它仅验证标准 RISC-V 编译路径。此处显式不声明 A/C；这与 SDK 参考 Makefile 的含 A 参数有区别，见 [配置说明](chapters/02-riscv-target-and-mc/03-intrinsic-builtin-isel.md)。不要把这个 `.s` 或 `.o` 直接交给 SimX 当完整 kernel。

### 复跑参考工具链的执行基线

```bash
cd /home/kaikai/vortex-word
set -o pipefail
bash scripts/run-smoke.sh 2>&1 | tee artifacts/tutorial/t00/reference-smoke.log
```

验收：native demo、native sgemm、OpenCL vecadd、现有 chipStar 路径的 HIP vecadd/sgemm 五项通过。逐项日志位于 `/home/kaikai/vortex-word/logs/latest-smoke`。这一步仍用参考工具链，不证明 LLVM 23 已支持 Vortex/HIP。

如果参考基线失败，先修复配置或依赖，再开始后端任务；不要把失败写成“新 pass 有问题”。SimX 是在 host 上运行的 C++ 指令/时序模型；它的墙钟运行时间与模型周期都不能直接等同于 FPGA 实测性能。

### 阅读 SDK 并写出 ABI 链路

所有路径位于 `/home/kaikai/vortex-word/vortex` 下：

| 顺序 | 文件 | 要回答的问题 |
|---|---|---|
| 1 | `tests/regression/demo/kernel.cpp`、`common.h` | kernel 输入是什么？二维线程坐标如何映射到数组？ |
| 2 | `tests/regression/demo/main.cpp` | buffer 设备地址、module、kernel handle 和参数区如何准备？ |
| 3 | `sw/kernel/include/vx_spawn2.h`、`vx_intrinsics.h` | kernel/uniform annotation 是什么？threadIdx 与 blockIdx 如何取得？ |
| 4 | `sw/runtime/include/vortex2.h` | vx_launch_info_t 的 args_host/args_size、grid/block 和 kernel 字段是什么？ |
| 5 | `sw/kernel/src/vx_start.S` | __vx_cta_entry 怎样建立状态并调用 kernel？ |
| 6 | `sw/kernel/scripts/vxbin.py` | 如何发现 __vx_kentry_*？为什么 kernel_main 暴露成 main？ |
| 7 | `tests/regression/common.mk` | target、ABI、startup、runtime、链接地址和打包命令是什么？ |

再阅读参考编译器的 [RISCVVortexKEntry.cpp](https://github.com/vortexgpgpu/llvm/blob/f44a6bb2af4c62847585305bbdc760fbe0e3645f/llvm/lib/Target/RISCV/RISCVVortexKEntry.cpp)：区分 Clang 已能生成 annotation 与 Vortex pass 实际消费 annotation 的责任。

在 evidence.md 中交付以下内容：

1. 一条你自己画出的链路：host buffer → 设备地址 → 参数 blob → launch → CSR → a0 → kernel → 结果读回。
2. demo 参数字段类型、偏移、总大小；解释三个 uint32_t 后为什么不能立刻放第一个 uint64_t。
3. 用源码位置说明程序启动入口、kernel body、入口 alias 各是什么。
4. 解释 `used`/`retain`、kernel annotation、uniform annotation 分别解决什么问题。
5. 指出 threadIdx 与 block 维度的 uniformity 有何差别；说明为什么 lane 内分歧会改变后端工作量。
6. 列出 `validate-compiler.sh` 中被测编译器负责什么、哪些组件仍复用参考版本。
7. 用三句话区分现有 chipStar HIP 路径与你将实现的原生 HIP 路径。

参考布局供核对：`num_tasks@0`、`task_size@4`、`dim_x@8`、`src0_addr@16`、`src1_addr@24`、`dst_addr@32`，总计 40 字节。需要解释原因，不能只抄这个数字。

### 基线通过条件

- LLVM 23 构建记录包含版本和四个 target。编译 `add.c` 得到来自新工具的 RV64 汇编和 IR。
- 参考五项 smoke 有逐项命令与结果。遇到失败时从所用工具、配置和依赖排查。
- 证据中写明参数布局、启动入口和 kernel 入口、七个源码问题的回答，以及各工具和库的实际来源。

完成环境基线核对后，按阶段推进编译器和 runtime。历史环境验证保留原日期。[全书目录](tutorial.md)
