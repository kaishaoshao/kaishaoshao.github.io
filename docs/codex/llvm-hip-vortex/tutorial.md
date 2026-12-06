# 《LLVM 后端实战：在 RISC-V Target 上为 Vortex GPGPU 构建原生 HIP 栈》

基于 **LLVM 23.1.4 的 `RISCV` 后端**（`riscv64-unknown-elf` + `-mcpu=vortex` + `+xvortex`），为 Vortex GPGPU 构建原生 HIP 编译器与运行时栈。全书按编译器子系统组织为 **四篇、10 章、32 节**，并配套覆盖全阶段的 [`examples/`](examples/) 代码库（头文件、`lit` 测试模板、`libhipvortex` 骨架、排错/Trace 脚本与 七组算子压测套），每章直接对齐本机 LLVM 23.1.4 与 Vortex 硬件源码。

<a id="public-cli"></a>

## 最终使用方式

第 7 章的验收命令。输入只有一份普通 `vecadd.hip`：

```bash
# 单源 HIP 快捷入口（Driver 自动规范化为 OffloadArch::VORTEX 并从 x86_64 host 剥离）
clang++ -mcpu=vortex vecadd.hip -o vecadd
./vecadd

# 与 Clang 上游 HIP 约定一致的标准写法（底层走同一条 VortexHIPToolChain）
clang++ --offload-arch=vortex vecadd.hip -o vecadd
./vecadd
```

验收时只把单个 `./vecadd` 复制到空目录，清掉 `VORTEX_DRIVER` 与 `LD_LIBRARY_PATH` 执行，预期打印 `PASS` 退出 0。

> **这两条命令目前均是失败的。** 实测：`clang++ -### -mcpu=vortex` 报 `invalid target ID 'vortex'`（device job 被路由成 `amdgcn-amd-amdhsa`），`clang++ -### --offload-arch=vortex` 报 `unsupported HIP gpu architecture: vortex`。把它们接到 RV64 Vortex 正是 [第 7 章](chapters/07-driver-and-runtime/README.md) 的工作。

[完整目标源码](chapters/07-driver-and-runtime/03-streams-events-and-lifetime.md#target-hip-program) · [最终验收](chapters/07-driver-and-runtime/03-streams-events-and-lifetime.md)

<a id="reading-start"></a>

## 从哪里开始

- **第一次接触 HIP / Vortex / LLVM 后端** 务必从 [第 0 章](chapters/00-hardware-and-boot/README.md) 读起，尤其是 [L00.1](chapters/00-hardware-and-boot/01-architecture-and-ladder.md)（HIP/Vortex 路线与全书文件改动总览）和 [L00.4](chapters/00-hardware-and-boot/04-llvm-backend-primer.md)（LLVM 23 流水线、TableGen、Pass 与 `lit/FileCheck` 背景）。
- **先动手做前端与 RISCV Target 热身** 依次走完 [第 1 章](chapters/01-hip-frontend/README.md) → [第 2 章](chapters/02-riscv-target-and-mc/README.md) → [第 3 章](chapters/03-kernel-abi-and-image/README.md)，跑通 `examples/run_l01.py`、MC `lit` 与 `examples/l03/` 42/43 双镜像闭环。
- **直奔最硬核的 SIMT 后端实现** 精读 [第 4 章](chapters/04-simt-ir-and-cfg/README.md)（Uniformity + `StructurizeCFG` + 共享 IPDOM 逆序）与 [第 5 章](chapters/05-simt-isel-and-mir/README.md)（`PseudoVXSplitBeq`、`Post-RA` 捆绑 Pass、非内联 `__device__`、浮点 Zicond 与 `VerifySIMTPass`）。
- **补全内存、Warp/数学库与一键编译** 完成 [第 6 章](chapters/06-memory-and-sync/README.md)（LMEM + `vx_bar` + A 扩展 + `VX_VOTE`/`VX_SHFL` + 裸机 `libm`）与 [第 7 章](chapters/07-driver-and-runtime/README.md)（Clang Driver + 原生 `libhipvortex`）。
- **排错、剖析与全套验收** 遇到编译或模拟故障时翻开 [第 8 章](chapters/08-debugging-and-profiling/README.md)（IR/MIR 截断、SimX Trace 联动与 MPM 优化），最后用 [第 9 章](chapters/09-verification-and-porting/README.md) 的七组探针、CI 门禁和第三方移植收口。

## 全书目录

### 第一篇 背景、硬件与前端

### [第 0 章 HIP、Vortex 目标机与 LLVM 23 开发背景](chapters/00-hardware-and-boot/README.md)（L00）

- [L00.1 HIP 编程模型、Vortex 支持路线与八级能力阶梯](chapters/00-hardware-and-boot/01-architecture-and-ladder.md)
- [L00.2 Vortex 微架构全景、ISA/CSR 编码与对编译器的八大深层影响](chapters/00-hardware-and-boot/02-isa-csr-and-ipdom.md)
- [L00.3 引导链源码解剖：vx_start.S、每线程栈与 .vxbin 格式](chapters/00-hardware-and-boot/03-boot-chain-and-vxbin.md)
- [L00.4 后面开发必备的 LLVM 23 后端背景](chapters/00-hardware-and-boot/04-llvm-backend-primer.md)

### [第 1 章 Clang HIP 双端前端与 Host/Device IR 解剖](chapters/01-hip-frontend/README.md)（L01）

- [L01.1 双端编译模型、宏属性 AST 与 Sema 双向诊断](chapters/01-hip-frontend/01-dual-frontend-and-sema.md)
- [L01.2 Host 侧 CGCUDANV 解剖：Fatbin 结构体与 <<<>>> 启动 Stub](chapters/01-hip-frontend/02-host-fatbin-and-stub.md)
- [L01.3 Device 侧 IR、双端头文件与信息缺口](chapters/01-hip-frontend/03-device-ir-and-headers.md)

### 第二篇 RISCV Target、指令集与镜像闭环

### [第 2 章 LLVM RISCV Target 扩展与 MC 编解码全链路](chapters/02-riscv-target-and-mc/README.md)（L02）

- [L02.1 CPU、Subtarget、xvortex Feature 与 kernel 标记契约](chapters/02-riscv-target-and-mc/01-cpu-feature-and-kernel-attr.md)
- [L02.2 MC 编解码全链路：CUSTOM0/1 指令集与 DecoderNamespace](chapters/02-riscv-target-and-mc/02-mc-custom-isa.md)
- [L02.3 从 Intrinsic、Clang Builtin 到 SelectionDAG 指令选择](chapters/02-riscv-target-and-mc/03-intrinsic-builtin-isel.md)

### [第 3 章 Kernel ABI、自动 Wrapper Pass 与可执行镜像](chapters/03-kernel-abi-and-image/README.md)（L03）

- [L03.1 独立 ELF 执行、check_store42.S 解剖与故障定位](chapters/03-kernel-abi-and-image/01-standalone-elf.md)
- [L03.2 参数区 ABI、自动 Wrapper Pass（RISCVVortexKEntryPass）与参数描述符](chapters/03-kernel-abi-and-image/02-kentry-wrapper-and-abi.md)
- [L03.3 链接布局、多 Kernel VXSYMTAB 打包与 SDK 启动验证](chapters/03-kernel-abi-and-image/03-link-vxbin-and-sdk.md)

### 第三篇 SIMT 核心、内存同步与 Warp/数学库

### [第 4 章 SIMT 编译器核心（上）：Uniformity 与 CFG 规整](chapters/04-simt-ir-and-cfg/README.md)（L04）

- [L04.1 CTA 坐标 CSR Intrinsic 与 LLVM 23 ValueUniformity 分析](chapters/04-simt-ir-and-cfg/01-cta-and-uniformity.md)
- [L04.2 多出口合并、StructurizeCFG 与变换前后 IR 逐行解剖](chapters/04-simt-ir-and-cfg/02-structurize-cfg-walkthrough.md)
- [L04.3 分歧插入 Pass（RISCVVortexDivergencePass）：IPDOM 与共享汇合块逆序](chapters/04-simt-ir-and-cfg/03-divergence-pass.md)

### [第 5 章 SIMT 编译器核心（下）：SelectionDAG、MIR 与机器分支治理](chapters/05-simt-isel-and-mir/README.md)（L05）

- [L05.1 SelectionDAG 到 MIR：PseudoVXSplitBeq 原子绑定与 PC+4 铁律](chapters/05-simt-isel-and-mir/01-pseudo-split-branch.md)
- [L05.2 token 寄存器活跃期、Post-RA 捆绑、非内联 __device__ 调用与每线程栈帧](chapters/05-simt-isel-and-mir/02-token-ra-and-device-calls.md)
- [L05.3 机器层新增分支治理：emitSelectPseudo、Zicond 与 VerifySIMTPass](chapters/05-simt-isel-and-mir/03-machine-branch-and-zicond.md)

### [第 6 章 地址空间、LMEM 共享内存、屏障、原子、Warp 原语与数学库](chapters/06-memory-and-sync/README.md)（L06）

- [L06.1 VortexAddrSpaceMap（addrspace(3)）与 RISCVVortexLowerSharedMemPass](chapters/06-memory-and-sync/01-shared-mem-and-addrspace.md)
- [L06.2 块内屏障 vx_bar（0xCD0/0xCD2）的三层语义与防重排建模](chapters/06-memory-and-sync/02-barrier-and-memory-order.md)
- [L06.3 A 扩展 atomicrmw 降级、内存序与 __device__ 全局符号](chapters/06-memory-and-sync/03-atomics-and-globals.md)
- [L06.4 Warp 级原语（VX_VOTE / VX_SHFL）与设备数学库（libm / compiler-rt / TFU）](chapters/06-memory-and-sync/04-warp-primitives-and-math.md)

### 第四篇 一体化编译、排错剖析与压测交付

### [第 7 章 Clang Offload Driver、Fatbin 嵌入与原生 libhipvortex Runtime](chapters/07-driver-and-runtime/README.md)（L07）

- [L07.1 Clang 23 Driver 路由：OffloadArch::VORTEX 与 VortexHIPToolChain](chapters/07-driver-and-runtime/01-clang-driver-and-offload.md)
- [L07.2 原生 libhipvortex Runtime 完整核心实现：内存表、Fatbin 与参数序列化](chapters/07-driver-and-runtime/02-native-hip-runtime-core.md)
- [L07.3 队列、Stream/Event 依赖、保活契约与一键编译目标验收](chapters/07-driver-and-runtime/03-streams-events-and-lifetime.md)

### [第 8 章 编译器排错、SimX Trace 联动与 Vortex 性能剖析](chapters/08-debugging-and-profiling/README.md)（L08）

- [L08.1 LLVM/Clang 编译器排错实战：print-changed、opt-bisect、MIR 截断与 llvm-reduce](chapters/08-debugging-and-profiling/01-llvm-ir-mir-debugging.md)
- [L08.2 Vortex SimX Debug Trace 与反汇编联动排错：IPDOM 失衡、屏障死锁与栈溢出](chapters/08-debugging-and-profiling/02-simx-trace-and-disasm.md)
- [L08.3 Vortex MPM 性能剖析与后端优化：IPC、分歧率、寄存器溢出与 LMEM 布局](chapters/08-debugging-and-profiling/03-perf-profiling-and-opt.md)

### [第 9 章 全阶梯算子验证、CI 回归门禁与真实 HIP 应用移植](chapters/09-verification-and-porting/README.md)（L09）

- [L09.1 全阶梯算子压测套件：七组编译器 Bug 探针源码与正负例验收](chapters/09-verification-and-porting/01-operator-verification-suite.md)
- [L09.2 全链路度量、取证与 CI 自动化回归门禁](chapters/09-verification-and-porting/02-metrics-evidence-and-regression.md)
- [L09.3 移植真实 HIP 应用（Gap 扫描 → 最小复现 → 数值对拍）与交付清单](chapters/09-verification-and-porting/03-porting-sdk-and-release.md)

## 序章 原生编译链会接通哪些层

```mermaid
flowchart TD
    Source["vecadd.hip"] --> Driver["Clang 23 Driver (-mcpu=vortex / --offload-arch=vortex)"]
    Driver --> Device["RV64 RISCV Target (+xvortex): KEntry + SIMT + LMEM + Warp"]
    Device --> Vxbin["link64.ld + vx_start.S + vxbin.py (VXSYMTAB)"]
    Vxbin --> Host["x86_64 Host (-fcuda-include-gpubinary -> .hip_fatbin)"]
    Driver --> Host
    Host --> App["独立 x86_64 可执行文件 (链接 libhipvortex)"]
    App --> SimX["libhipvortex -> vortex2.h -> SimX (Trace + MPM)"]
```

## 卡住时先检查哪个产物

| 现象 | 先看什么 | 对应小课 |
|---|---|---|
| 不清楚 LLVM 23 改哪个文件或 `.td` 怎么生成 | 流水线、5 类 `.td` 与 `lit/FileCheck` 速查 | [L00.4](chapters/00-hardware-and-boot/04-llvm-backend-primer.md) |
| Host 注册符号或 `void** args` 对不上 | `CGCUDANV.cpp` 产出的真实 `host.ll` | [L01.2](chapters/01-hip-frontend/02-host-fatbin-and-stub.md) |
| `generic-rv64` 误带标记或 `-mcpu=vortex` 报无效 | `hasFeature("xvortex")` 门控与 CPU 定义 | [L02.1](chapters/02-riscv-target-and-mc/01-cpu-feature-and-kernel-attr.md) |
| 汇编器不认 `vx_*` 或关 feature 仍能编 | `DecoderNamespace` 与 `HasVendorXVortex` | [L02.2](chapters/02-riscv-target-and-mc/02-mc-custom-isa.md) |
| `kernels: []` 或参数偏移错 | `llvm.used`、`RISCVVortexKEntryPass` 与 `VXSYMTAB` | [L03.2](chapters/03-kernel-abi-and-image/02-kentry-wrapper-and-abi.md) |
| 共享 IPDOM 嵌套崩溃或 `IPDOM stack is empty` | `DominatorTree` 深度逆序 `vx_join` | [L04.3](chapters/04-simt-ir-and-cfg/03-divergence-pass.md) |
| `vx_split` 与 `beq` 间插了指令或 `$tok == $cond` | `@earlyclobber` 与 `Post-RA` 捆绑 Pass | [L05.1](chapters/05-simt-isel-and-mir/01-pseudo-split-branch.md) / [L05.2](chapters/05-simt-isel-and-mir/02-token-ra-and-device-calls.md) |
| `-O2` 浮点 `select` 产生裸分支或 `-O0` 与 `-O2` 不同 | `lowerSELECT` Zicond 路径与 `VerifySIMTPass` | [L05.3](chapters/05-simt-isel-and-mir/03-machine-branch-and-zicond.md) |
| reduction 跨 warp 错或 O2 下读被提前 | `addrspace(3)` LMEM 与 `vx_bar (0xCD0/0xCD2)` | [L06.2](chapters/06-memory-and-sync/02-barrier-and-memory-order.md) |
| `__any(2)` 错判、`memset`/`expf` 未定义或 `sqrtf` 走库调用 | `pred != 0`、`-disable-loop-idiom-all`、`-fno-math-errno` | [L06.4](chapters/06-memory-and-sync/04-warp-primitives-and-math.md) |
| `clang++ -mcpu=vortex` 仍落入 `amdgcn` | `Driver.cpp` 三处插入点与 `VortexHIPToolChain` | [L07.1](chapters/07-driver-and-runtime/01-clang-driver-and-offload.md) |
| `-O0` 对 `-O2` 错、Pass 崩溃或 SimX 超时卡死 | `-opt-bisect-limit`、MIR 截断与 `trace_correlate.py` | [L08.1](chapters/08-debugging-and-profiling/01-llvm-ir-mir-debugging.md) / [L08.2](chapters/08-debugging-and-profiling/02-simx-trace-and-disasm.md) |
| 算子跑通但 IPC 低或分歧/stall 偏高 | `VORTEX_PROFILING=1` MPM 报告与 5 项优化 | [L08.3](chapters/08-debugging-and-profiling/03-perf-profiling-and-opt.md) |

## 附录

- [构建准备](build.md)：LLVM 23 与 Vortex SDK/SimX 的构建、环境基线。
- [主题首页](README.md)：十章一览与已核对的事实。

[返回主题首页](README.md)
