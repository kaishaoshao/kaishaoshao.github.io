# L00.1 HIP 编程模型、Vortex 支持路线与八级能力阶梯

在写第一行 LLVM 代码之前，先回答三个顶层问题：**HIP 到底是什么**、**Vortex 怎么支持 HIP（为什么要走 LLVM `RISCV` 后端）**，以及**怎么量化“支持完成了没有”**。

## 一、快速理解 HIP：单源异构编程模型

HIP（Heterogeneous-compute Interface for Portability）是 AMD 推出、与 CUDA 高度同构的 C++ GPU 编程模型。它的核心特点是**单源（Single-Source）**：CPU 宿主代码（Host）和 GPU 设备代码（Device）写在**同一个 `.hip` 文件**里：

```cpp
// 1. __global__：运行在 GPU 上、由 Host 通过 <<<grid, block>>> 启动的入口核函数
__global__ void vecadd(const float* a, const float* b, float* c, int n) {
  // 2. 内置三维线程坐标：每个 GPU 线程拿到不同的 global index
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  // 3. Host 侧 runtime API：申请显存、拷贝数据、启动 kernel、同步并读回
  hipMalloc(&da, bytes);
  hipMemcpy(da, a, bytes, hipMemcpyHostToDevice);
  vecadd<<<(n + 7) / 8, 8>>>(da, db, dc, n);
  hipDeviceSynchronize();
  hipMemcpy(c, dc, bytes, hipMemcpyDeviceToHost);
}
```

一个完整 HIP 程序对底层工具链提出**四类要求**，少任何一类都跑不了真实算子：
1. **语言前端**：识别 `__global__`/`__device__`/`__host__`/`__shared__` 与 `<<<grid, block, sharedMem, stream>>>`，拦住非法跨端调用；
2. **设备编译器后端**：把核函数编译成目标 GPU 的机器码，包含线程坐标、SIMT 分歧控制流、共享内存地址空间、同步屏障、原子操作与参数解包入口；
3. **异构编译驱动（Offload Driver）**：一条命令同时编译 x86_64 host 与 GPU device，把设备镜像打包嵌进最终可执行文件；
4. **宿主运行时（HIP Runtime）**：提供 `hipMalloc`/`hipMemcpy`/`hipLaunchKernel`/stream/event 与设备属性查询，把请求翻译给底层硬件驱动（本书为 Vortex `libvortex` / SimX）。

## 二、Vortex 支持 HIP 的两条路线对比

Vortex 官方仓库（`/home/kaikai/vortex-word/vortex`）已有参考 HIP 示例，但走的是间接栈；本书走的是**原生 LLVM RISC-V 后端栈**：

| 维度 | Vortex 原有参考路径（chipStar 栈） | 本书原生路径（LLVM 23 RISCV 后端） |
|---|---|---|
| 编译链路 | `.hip` → Clang → SPIR-V → chipStar → PoCL（OpenCL 编译链）→ LLVM 20 → RV64 | `.hip` → Clang 23（`--offload-arch=vortex` / `-mcpu=vortex`）→ **LLVM 23 `RISCV` 后端** → RV64 `.vxbin` |
| 优点 | 借助 OpenCL 生态快速跑通样例 | 零中间 SPIR-V/PoCL 转译损耗；完全掌控 SIMT/ABI/优化；架构干净，直接复用上游 LLVM 23 |
| 为什么选 `RISCV` 后端 | — | Vortex 本质是 RV64IMFD + Zicsr + Zifencei + Zicond + `CUSTOM0/1` SIMT 扩展；放在 `llvm/lib/Target/RISCV/` 内可复用 90% 的标量代码生成、寄存器分配、`lp64d` ABI、MC/LLD/objdump |
| 核心挑战 | 依赖链极长、跨层排障困难 | 必须亲手打通 **标量 RISC-V 后端与 SIMT 语义之间的 5 处摩擦带**：分歧控制流与 `PC+4` 铁律、机器层新增分支、`addrspace(3)` LMEM、自动 kernel wrapper ABI、Clang Offload Driver 路由 |

```text
单源 .hip ──┬─→ x86_64 host 编译（CGCUDANV fatbin 注册 + hipLaunchKernel stub）
            └─→ riscv64-unknown-elf (-mcpu=vortex, +xvortex)
                 ├─ Clang CodeGen：打 vortex-hip-kernel 标记、addrspace(3) 映射
                 ├─ IR 层：RISCVVortexKEntryPass、UniformityInfo、StructurizeCFG、
                 │         RISCVVortexDivergencePass、RISCVVortexLowerSharedMemPass
                 ├─ ISel / MIR 层：CSRRS / VX_* 选择、PseudoVXSplitBeq 绑定、
                 │                 Zicond 防机器分支、RISCVVortexVerifySIMTPass
                 └─ 链接打包：link64.ld + vx_start.S.2.o + vxbin.py → 嵌入 host ELF
```

## 三、八级能力阶梯（项目进度唯一判据）

| 级 | 能力 | 代表压测 | 压的是哪层编译器机制 | 通过判据 |
|---|---|---|---|---|
| 0 | 产物可加载 | 空 kernel | ELF 入口、`link64.ld`、`VXSYMTAB` | 镜像起得来、退出码正常 |
| 1 | 单线程写内存 | `store42` | RV64 代码生成、参数区 `a0` 解包 | 读回 42；负例 43 退出 1 |
| 2 | 一维/二维 map | `vecadd` / 坐标枚举 | CTA CSR intrinsic、多参数 32B ABI | N 个元素与坐标全对 |
| 3 | 边界与任意控制流 | stencil / 五控制流集 | `ValueUniformity`、`StructurizeCFG`、IPDOM `vx_split`/`vx_join`、`PseudoVXSplitBeq` | N=37 混合 lane 尾部哨兵不变，O0/O2 一致 |
| 4 | 块内协作 | `reduction` | `addrspace(3)` → LMEM、`vx_bar` 三层语义 | 跨 warp 一致，O2 不重排 |
| 5 | 数据复用 | `tiled SGEMM` | LMEM 容量计算、多轮双屏障、边缘 tile | 完整/边缘 tile 均在容差内正确 |
| 6 | 竞争、Warp 与数学库 | `histogram` / `scan` / `vote` / `shfl` | A 扩展 `amoadd.w`、内存序、`VX_VOTE`/`VX_SHFL`、裸机 `libm` | 100 轮竞争守恒、非整块 scan / vote / shfl 正确 |
| 7 | 系统集成与调试剖析 | 多 kernel 流水线 + Trace/MPM + 移植 | Driver 路由、自动 wrapper、原生 `libhipvortex`、SimX trace 与 MPM 剖析 | 空目录独立 `./vecadd` 打印 `PASS` 退出 0 |

### 全书源码改动总览（按子系统映射）

为了避免“边改边迷路”，下面把整本教程（第 1～9 章）会触及的所有源码位置集中在一张总图里（本表只做导航，**文件清单以各章正文为准**）：

| 章节 | 修改 / 新增的核心文件 | 解决的问题 |
|---|---|---|
| Ch01 | `examples/include/hip/hip_runtime.h`、`vortex_hip_device_runtime.h` | 双端头文件隔离、Sema / Fatbin / Device IR 观测 |
| Ch02 | `RISCVFeatures.td`、`RISCVProcessors.td`、`RISCVInstrInfoXVortex.td`、`RISCVDisassembler.cpp`、`IntrinsicsRISCVXVortex.td`、`BuiltinsRISCV.td`、`clang/.../Targets/RISCV.cpp` | `-mcpu=vortex`、`+xvortex`、`vortex-hip-kernel`、MC 编解码与 ISel |
| Ch03 | `RISCVVortexKEntryPass.cpp`、`RISCV.h`、`RISCVTargetMachine.cpp`、`CMakeLists.txt` | 自动 `__vx_kentry_*` 参数解包包装与 `.vortex_kargs` 描述符 |
| Ch04 | `RISCVTargetTransformInfo.h/.cpp`、`RISCVVortexDivergencePass.cpp` | CTA CSR、`ValueUniformity`、`StructurizeCFG` 与 IR 级 `vx_split`/`vx_join` |
| Ch05 | `RISCVInstrInfoXVortex.td`、`RISCVVortexSIMTBundlePass.cpp`、`RISCVExpandPseudoInsts.cpp`、`RISCVISelLowering.cpp`、`RISCVVortexVerifySIMTPass.cpp` | `PC+4` 绑定、`Post-RA` 捆绑、`Zicond` 防机器分支与发射前强校验 |
| Ch06 | `RISCVVortexLowerSharedMemPass.cpp`、`RISCVInstrInfoXVortex.td`、`IntrinsicsRISCVXVortex.td` | `addrspace(3)` LMEM、`vx_bar`、A 扩展原子、Warp `vote`/`shfl` 与裸机 `libm` |
| Ch07 | `clang/lib/Driver/Driver.cpp`、`ToolChains/HIPUtility.cpp`、`examples/l07/` (`libhipvortex`) | `--offload-arch=vortex` / `-mcpu=vortex` 单命令编译与原生运行时 |
| Ch08 | `examples/l08/debug_pipeline.sh`、`trace_correlate.py` | LLVM IR/MIR 截断排错、SimX trace 反汇编联动、MPM 性能剖析与优化 |
| Ch09 | `examples/l09/*.hip`、`run_suite.py` | 全阶梯七组（8 个探针源）算子回归、CI 门禁与真实 HIP 应用移植 |

## 四、“支持一条指令”的四层判据与统一矩阵口径

| 层 | 通了的标志 | 证据形态 |
|---|---|---|
| 1. 设备能执行 | SimX/RTL 译码命中并实现语义 | `sim/simx/decode.cpp`、`wctl_unit.cpp` + 最小镜像执行 |
| 2. SDK 有包装 | `vx_intrinsics.h` 有对应编码封装 | 源码行号 |
| 3. 汇编器认识 | `llvm-mc` 可编、`llvm-objdump` 可反编 | 正例字节 + 往返 + `-mattr=-xvortex` 负例 |
| 4. 编译器能生成 | 从 Clang builtin / LLVM IR 走到 ISel / Pass | IR + 汇编 `FileCheck` 对照 |

**严格状态口径**（全书统一，禁用“基本支持”）：范围内用三态 `支持`（四层齐全）/ `部分`（注明缺哪层）/ `未做`（尚未实现）；范围外单标 `不支持`（如 RV32、RVV、设备 `printf`、异常/RTTI）。`.insn` 仅可作脚手架，不算任何一层。

## 五、环境基线（详细构建步骤见 [build.md](../../build.md)）

| 项 | 本书基线 |
|---|---|
| LLVM 源码 | 23.1.4，分支 `dev/vortex`（基线 `7a941dfb`），Release + assertions ON |
| 构建目标 | `AMDGPU;RISCV;NVPTX;X86` |
| 代码生成路径 | SelectionDAG（非 GlobalISel） |
| 默认设备 ISA | `rv64imfd_zicsr_zifencei_zicond_xvortex1p0`，ABI `lp64d`（**A/C 默认关闭**） |
| 硬件模拟配置 | `vortex/VX_config.toml`：1 core、4 warps/core、4 lanes/warp、`maxThreadsPerBlock = 16` |

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 把参考 chipStar/SPIR-V 路径跑通的 HIP vecadd 算成本书新后端通过 | 两条完全不同的工具链，证据必须严格隔离 |
| 把参考 `common.mk` 的 `-march=rv64imafd` 当成默认 SimX 已开 A | `VX_config.toml` 中 `VX_CFG_EXT_A_ENABLE = false`，demo 跑通不等于 A 可用 |
| 忽略 `sha256sum` 与 `clang++ --version` 修订号 | 改了代码没重编或加载了旧镜像，得出假通过结论 |

## 这一节的产出

- 明确 HIP 的四层工具链诉求、Vortex 两条支持路线的区别，以及当前在八级阶梯中的位置（已验证 0～1 级，2～7 级为本书拟实现路线）。

---

[上一节 · 全书目录](../../tutorial.md) · [本章目录](README.md) · [下一节 · L00.2](02-isa-csr-and-ipdom.md)
