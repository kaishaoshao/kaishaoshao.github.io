# 《LLVM 后端实战：从零构建 Vortex GPGPU 的 Native HIP 编译器与执行栈》

基于 LLVM 23.1.4 的 RISC-V 后端，为 Vortex GPGPU 接入原生 HIP。全书四篇、12 章、38 节。

<a id="public-cli"></a>

## 最终使用方式

下面是第 9 章和 T08 的验收命令。输入只有一份普通的 `vecadd.hip`，其中 `main` 负责主机逻辑，`__global__` 和 `<<<>>>` 定义并启动设备计算。需安装本项目的 Clang、HIP/Vortex runtime 和默认 SimX 配置。

```bash
clang++ -mcpu=vortex vecadd.hip -o vecadd
./vecadd
```

在这条 HIP 命令中，`-mcpu=vortex` 选择 RV64 Vortex 设备。Clang 生成 x86_64 的 host 代码和 RV64 的 device 代码，自动生成 kernel wrapper，链接并打包设备镜像，把镜像和参数表嵌入 host 可执行文件并链接 runtime。运行 `./vecadd` 时，`main` 在 WSL 的 CPU 上执行，runtime 从可执行文件取得镜像并在 SimX 启动 kernel。

验收时把生成的 `vecadd` 单独复制到空目录，执行 `./vecadd`，预期打印 `PASS` 并退出 0。目录只需要这个可执行文件。设备 startup、SDK 调用、参数结构和打包都由已安装的工具链处理。第 5 章的手写 `host_store42.cpp` 与 `kernel_wrapper.cpp` 用来学习这些接口。

[完整目标源码](chapters/05-hip-runtime/06-hip-end-to-end.md#target-hip-program) · [最终验收](chapters/05-hip-runtime/06-hip-end-to-end.md)

<a id="reading-start"></a>

## 从哪里开始

- **第一次做** 从第 1 章看 `__global__` 和 `<<<>>>` 怎样进入 AST，再检查普通设备 IR。到第 2 章才开始写 Clang 的 kernel 标记，到第 3 章添加第一条 Vortex 指令。准备 LLVM 和 SimX 的步骤随阶段查阅。[第 1 章](chapters/01-hip-frontend/README.md) · [环境与构建](build.md)
- **已经用 SDK 读回 42** 沿用第 5 章的 host、wrapper 和提交方式。用重编练习核对加载的镜像身份，然后从第 6 章开始做线程索引写回。[重编检查](chapters/03-store42/05-rebuild-and-check.md) · [第一项多线程练习](chapters/04-simt-vecadd/01-thread-coordinates.md)
- **准备接公共编译命令** 先让 runtime 显式装载已知的 `store42` 镜像，并核对参数。接上自动 wrapper、host 注册和设备嵌入后，用一份 `.hip` 生成可运行程序，再用带尾部的 vecadd 验证结果。[第 8 章](chapters/05-hip-runtime/README.md) · [第 9 章](chapters/05-hip-runtime/chapter-09-offload.md)

目前有前端观察、直接 ELF 和 SDK 启动的运行证据。2026-11-23 检查本机 Clang 时，`.hip` 与 `-mcpu=vortex` 的组合仍进入 AMDGPU 编译路径。上面的正式命令和第 6～12 章的验收属于实现目标。阅读时保存每章的测试记录和交付产物，工程任务按 L01～L06 定位。[进度和实验记录](plan.md#03-已核对的教学实验与证据边界) · [记录模板](tasks.md#evidence-template)

## 全书目录

[序章](#序章-原生编译链会接通哪些层) · [进阶篇](#第四篇-按需扩展-gpu-能力) · [附录](#附录与后续专题)

## 第一篇 从 HIP 语法到 Vortex 目标代码

从同一个 `store42` 开始。第一步读 AST 和 IR，第二步给 IR 加 kernel 标记，第三步用 Vortex CPU 生成可链接的 `store42.o`。

<a id="第-1-课clang-hip-前端机制与语法探索l01"></a>

### [第 1 章 读懂 HIP 前端](chapters/01-hip-frontend/README.md)（L01）

- <a id="12-编写第一个-hip-探测程序"></a>[L01.1 宏展开与属性 AST](chapters/01-hip-frontend/01-attributes.md)
- <a id="13-剖析-clang-astkernel-属性与--解析"></a>[L01.2 调用侧限制与启动表达式](chapters/01-hip-frontend/02-sema-launch.md)
- <a id="14-生成设备标量-ir-与关键断层分析"></a>[L01.3 设备 IR 与后续接口](chapters/01-hip-frontend/03-device-ir.md)

<a id="第-2-课后端基建处理器模型自定义指令与-kernel-标记l02"></a><a id="第-2-章-接通-vortex-编译入口l02"></a>

### [第 2 章 让 Clang 保留 kernel 身份](chapters/02-vortex-codegen/README.md)（L02）

- <a id="21-架构三层解耦原则cpufeature-与-kernel-标记"></a>[L02.1 设计逻辑 kernel 标记](chapters/02-vortex-codegen/01-kernel-marker-design.md)
- <a id="24-在-clang-codegen-中标记-vortex-hip-kernel"></a>[L02.2 发射并核对标记](chapters/02-vortex-codegen/02-emit-kernel-marker.md)

### [第 3 章 配置 Vortex CPU 并定义 TMC](chapters/02-vortex-codegen/chapter-03-cpu-and-tmc.md)（L02）

- <a id="22-注册-xvortex-扩展与--mcpuvortex-处理器模型"></a>[L02.3 接通 CPU、feature 和 ABI 选择](chapters/02-vortex-codegen/03-cpu-and-features.md)
- <a id="23-手算与编码首条自定义指令-vx_tmc-的-mc-编解码支持"></a>[L02.4 实现第一条专用指令 TMC](chapters/02-vortex-codegen/04-tmc-mc.md)
- <a id="25-编译首个设备目标文件-store42o"></a>[L02.5 生成第一个设备对象](chapters/02-vortex-codegen/05-device-object.md)

## 第二篇 从设备对象到多线程执行

先让 `store42.o` 经独立 ELF 启动，再从 SDK 的 host 端传入参数并读回。沿用这条执行链，实现 32 个元素的整块 vecadd 和 37 个元素的尾部 vecadd。

<a id="第-3-课执行闭环在-simx-硬件模拟器上跑通-store42l03"></a><a id="31-极简闭环架构全景与数据流"></a><a id="第-3-章-在-simx-上执行-store42l03"></a>

### [第 4 章 链接并直接运行设备 ELF](chapters/03-store42/README.md)（L03）

- [L03.0 直接用 SimX 运行 ELF](chapters/03-store42/00-direct-elf.md)
- [4.2 从设备对象链接独立 ELF](chapters/03-store42/00-link-standalone.md)
- [4.3 用入口地址和退出码排查故障](chapters/03-store42/00-diagnose-standalone.md)

### [第 5 章 通过 SDK 传参与启动 kernel](chapters/03-store42/chapter-05-sdk-launch.md)（L03）

- [L03.1 验证输出 buffer 和设备地址](chapters/03-store42/01-device-buffer.md)
- <a id="32-硬件启动与多形参解包native-wrapper-设计原理"></a>[L03.2 用 wrapper 解包一个指针](chapters/03-store42/02-argument-wrapper.md)
- <a id="33-符号契约深究vxbinpy-与-__vx_kentry_-导出机制"></a><a id="34-裸机固件链接正确复用预编译启动汇编与静态库"></a><a id="37-实战踩坑手记与故障排除faq"></a>[L03.3 链接启动代码并检查镜像](chapters/03-store42/03-link-and-package.md)
- <a id="35-host-侧控制基于-vortex-20-异步队列的驱动实现"></a><a id="36-simx-实测从硬件显存读回-42"></a>[L03.4 用 SDK 提交首个 launch](chapters/03-store42/04-sdk-launch.md)
- [L03.5 重编并证明结果来自新镜像](chapters/03-store42/05-rebuild-and-check.md)

<a id="第-4-课走向真正-simt多线程与分支分歧控制l04-进阶预备"></a><a id="第-4-章-多线程-vecadd-与分支分歧l04"></a>

### [第 6 章 线程坐标与整块 vecadd](chapters/04-simt-vecadd/README.md)（L04）

- <a id="41-从单线程到多线程网格维度与-csr-线程索引"></a>[L04.1 读取 CTA 坐标并写回索引](chapters/04-simt-vecadd/01-thread-coordinates.md)
- [L04.2 做无尾部判断的 vecadd](chapters/04-simt-vecadd/02-vecadd.md)

### [第 7 章 尾部判断、分歧与汇合](chapters/04-simt-vecadd/chapter-07-divergence.md)（L04）

- <a id="42-当多线程遭遇-if-gid--n分支分歧与活跃掩码"></a><a id="43-为什么需要-vx_split--vx_join-与分歧分析-pass"></a>[L04.3 引入混合 lane 的尾部判断](chapters/04-simt-vecadd/03-divergence.md)
- <a id="44-l04-的里程碑带边界检查的并行加法-vecadd"></a>[L04.4 检查汇合与优化回归](chapters/04-simt-vecadd/04-reconvergence.md)

## 第三篇 原生 HIP 与源码移植

把显式 SDK 启动交给 HIP runtime，再由 Clang 自动生成并嵌入设备镜像。第 9 章验收一条命令编译的程序，第 10 章用相同工具移植 SDK 的 vecadd。

<a id="第-5-课内存层次与通信原语l05-进阶展望"></a><a id="第-5-章-自动编译并启动普通-hipl05"></a>

### [第 8 章 实现 HIP runtime 的基本接口](chapters/05-hip-runtime/README.md)（L05）

- [L05.1 验证最小内存 API](chapters/05-hip-runtime/01-memory-api.md)
- [L05.2 验证显式模块启动和资源持有](chapters/05-hip-runtime/02-module-launch.md)

### [第 9 章 自动编译并启动普通 HIP](chapters/05-hip-runtime/chapter-09-offload.md)（L05）

- [L05.3 自动生成 wrapper 与参数描述](chapters/05-hip-runtime/03-generate-wrapper.md)
- [L05.4 接通 host stub、配置和注册](chapters/05-hip-runtime/04-host-stub.md)
- [L05.5 衔接设备链接、嵌入与 host 链接](chapters/05-hip-runtime/05-offload-link.md)
- [L05.6 验收普通 HIP 的端到端执行](chapters/05-hip-runtime/06-hip-end-to-end.md)

<a id="第-6-课复杂算子与已有程序移植l06-进阶展望"></a><a id="第-6-章-移植一个已有-hip-程序l06"></a>

### [第 10 章 移植一个已有 HIP 程序](chapters/06-porting/README.md)（L06）

- [L06.1 盘点已有源码依赖](chapters/06-porting/01-inventory.md)
- [L06.2 尝试用原生链路编译](chapters/06-porting/02-first-build.md)
- [L06.3 给一个真实缺口补测试和实现](chapters/06-porting/03-close-a-gap.md)
- [L06.4 对照 CPU 运行原程序](chapters/06-porting/04-cpu-reference.md)
- [L06.5 从干净产物复现并交付](chapters/06-porting/05-reproduce.md)

## 第四篇 按需扩展 GPU 能力

遇到块内协作、原子和异步需求时，按目标程序选择本篇练习。用 reduction、分块矩阵乘、竞争计数或跨流依赖分别验收能力。

### [第 11 章 共享内存与块内同步](chapters/07-shared-memory/README.md)

- [11.1 为每个 block 布置共享内存](chapters/07-shared-memory/01-local-memory-layout.md)
- [11.2 从 BAR 指令接到块内屏障](chapters/07-shared-memory/02-block-barrier.md)
- [11.3 用 reduction 和 tiled SGEMM 验收](chapters/07-shared-memory/03-cooperative-kernels.md)

### [第 12 章 原子、异步执行与交付](chapters/08-atomics-and-async/README.md)

- [12.1 在匹配的 A 配置中实现 atomicAdd](chapters/08-atomics-and-async/01-atomic-add.md)
- [12.2 接通 stream 和队列内顺序](chapters/08-atomics-and-async/02-stream-order.md)
- [12.3 用事件连接两个 stream](chapters/08-atomics-and-async/03-event-lifetime.md)
- [12.4 发布可复现的原型](chapters/08-atomics-and-async/04-release-reproduction.md)

<a id="序章项目背景与分层架构理念"></a><a id="11-什么是-native-hip与-chipstarpocl-的本质区别"></a>

## 序章 原生编译链会接通哪些层

Vortex SDK 的参考 HIP 示例通过 chipStar、SPIR-V 和 PoCL 执行。沿书中的实现路线，Clang 生成 RV64 设备 IR，复用 RISC-V 的标量代码生成，再加入 Vortex 的 SIMT 能力。另一条 host 编译路径生成启动和注册代码，通过 runtime 将设备镜像交给 Vortex SDK。[参考路径源码入口](plan.md#31-现有-hip-测试通过不代表原生-hip-编译链存在)

```mermaid
flowchart TD
    Source["vecadd.hip"] --> Host["x86_64 host 目标文件"]
    Source --> Device["RV64 kernel 与 wrapper"]
    Device --> Image["设备镜像与参数描述"]
    Host --> App["x86_64 可执行文件"]
    Image --> App
    App --> Launch["HIP runtime 加载镜像并提交给 SimX"]
```

`-mcpu=vortex` 选择设备 CPU 及默认 feature，`xvortex` 控制扩展指令和相关转换，逻辑 kernel 标记为下游生成启动入口提供依据。第 2 章做逻辑标记，第 3 章做 CPU 与扩展指令。需要时再查阅对应的指令集和参数约定。[架构方案](architecture.md)

## 卡住时先检查哪个产物

| 现象 | 先看什么 | 对应小课 |
|---|---|---|
| AST 有 kernel，设备 IR 缺少项目的 kernel 标记 | 设备编译上下文、`CUDAGlobalAttr` 和同文件 helper 的负例 | [L02.2](chapters/02-vortex-codegen/02-emit-kernel-marker.md) |
| ELF 生成成功，SimX 退出失败 | `e_entry`、`_start`、装载段和设备退出码 | [4.3](chapters/03-store42/00-diagnose-standalone.md) |
| 直接 ELF 能跑，SDK 启动读回异常 | `program_pc`、`kernel_pc`、`a0` 指向的参数区以及真正的输出设备地址 | [L03.2](chapters/03-store42/02-argument-wrapper.md) |
| 整块 vecadd 正确，尾部哨兵改变 | 最后一个 warp 的谓词与 mask、实际汇合点及分支后的写回 | [L04.3](chapters/04-simt-vecadd/03-divergence.md) |
| 一条编译命令选择了错误的设备 | `-###` 打印的 host 和 device triple、`-mcpu` 的归属 | [L05.5](chapters/05-hip-runtime/05-offload-link.md) |
| 原目录能运行，单独复制可执行文件后失败 | 内嵌镜像、参数表和安装后 runtime 的库搜索 | [L05.6](chapters/05-hip-runtime/06-hip-end-to-end.md) |

## 附录与后续专题

- [T00 工程基线](build.md#engineering-baseline)和[构建说明](build.md)用于准备或重建工具。
- [架构与指令集](architecture.md#vortex-isa)和[编译器与 SimX 接口](compiler-sim-contract.md)用于查阅 CPU、CSR、SIMT 和启动 ABI。
- [工程验收与证据](plan.md#implementation-review)、[66 项任务账本](tasks.md)和[记录模板](tasks.md#evidence-template)用于跟踪已覆盖的行为。
- [后续专题](plan.md#64-首个移植结果之后的专题)继续涵盖跨文件设备链接、更多设备库和模拟器性能分析。

[返回主题首页](README.md)
