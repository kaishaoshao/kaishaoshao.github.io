# 第 4 章：JIT 运行时与动态特化（阶段 S3）

> **状态**：`[已验证]`（已在 `compiler-1` `coral-rvv-sim` RTL 上通过 `L04/test_jit_rtl.py` 4/4、`L04/test_normal_triton_rtl.py` 4/4 与宿主边界单测 `examples/ch04/test_driver_dispatch_host.py`）。
>
> **可运行性**：本章直接复用 2.5 的唯一静态 RV32 ELF 与 `Core0RtlTransport`，在真实 Coral 单核 RTL（`coral-rvv-sim`）上完成标准 `kernel[grid](...)` JIT 闭环，无需额外的 Linux/QEMU 启动脚本。
>
> **本章定位**：正式后端单核 JIT 实施主线：完成 `driver.py`、`runtime_elf.py`、`runtime_abi.py`、`rtl_transport.py` 与 ABI v2/v3 动态缓存，直接通过标准 Triton JIT 入口驱动真实单核 RTL 并读回结果与硬件 `core_cycles`。

先完成第 3 章的 C++ lowering 和静态 ELF。按 4.1–4.3 保存完整源码后，4.4 直接运行正式后端，在 Coral 单核 RTL 上核对同一 kernel 对象的结果、缓存与硬件周期。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`third_party/coral/backend/{driver.py, compiler.py, runtime_elf.py, runtime_abi.py, rtl_transport.py}`；
> - **仅供对照/独立验证的 `examples/ch04/`**：完整可运行的 Python 参照驱动与 `rtl_transport.py`（其中 `run.py` 是提前验证 ABI/缓存的受限原型，无需照抄到 C++ 编译主线）。

## 初学者导读：我们不是生成静态 ELF 吗？为什么还需要 JIT 运行时？

这是一个非常核心的概念问题——**设备端代码本身确实是静态编译出来的裸机 ELF**，但 Triton 在 Python 侧的调用方式是动态的。第 4 章解决的是：**当用户写下 `kernel[grid](...)` 时，宿主 Python 怎么自动完成“编译、缓存、校验装载、传参执行和读回结果”**。

| 层次 | 静态还是动态 | 具体行为 |
| --- | --- | --- |
| **单个 kernel 二进制** | **静态编译** | `kernel.o + start.o + entry.o` 链接成一个静态 `kernel.elf`，固定放进 8 KiB ITCM / 32 KiB DTCM |
| **编译时机** | **JIT（首次调用时触发）** | 装饰 `@triton.jit def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):` 时还不知道 `X` 是 `f32` 还是 `i32`、`BLOCK` 是 `16` 还是 `64`；直到真正调用 `vector_add[(2,)](x, y, z, 20, BLOCK=16)` 才拿签名 + `constexpr` 触发一次静态 ELF 编译 |
| **每次 Launch** | **动态运行时调度** | 同一个已编译的静态 ELF，下次换**新数据、新 `N=37`、新 `grid=(3,1,1)`** 调用时不再重编，而是：① 查缓存复用 ELF、② 把数据写进 DTCM、③ 按 ABI 填好参数帧、④ 启动执行并读回结果 |

所以 **JIT ≠ 把设备端改成解释器或动态链接**。对比第 2–3 章（需要手写测试脚本手动调 `triton.compile()` 和 `run_abi_v2_elf()`），第 4 章只是把这些胶水逻辑收编进 Triton 标准驱动接口：

- **4.1**：`CoralDriver` / `CoralLauncher` 接管 `kernel[grid](...)`；`runtime_elf.py` 校验 ELF 段范围、不重叠、入口对齐与 `.bss` 清零后交给 `Core0RtlTransport`。
- **4.2**：`DeviceBuffer` 管理 DTCM I/O 池生命周期（申请/读写/隔离非法句柄），并把 ABI 帧从 v2（68 B：3 指针 + 4 标量）扩到 v3（128 B：8 指针 + 12 标量）。
- **4.3**：按 `(kernel, dtype, constexpr, 对齐/整除)` 缓存已编译好的静态 ELF，避免重复编译。
- **4.4**：直接用标准 `kernel[grid](...)` 语法完成单核 G3 验收。

> **什么时候可以不要第 4 章？** 如果只做**离线嵌入式部署**（提前确定所有算子、`dtype` 和 `BLOCK`），确实只需 `triton.compile()` 吐出 `.elf` 交给固件运行；但只要后续要接 **Triton 标准测试、PyTorch `torch.compile` 或 FlagGems**，上层框架都会默认走 `kernel[grid](...)` 与 `driver` 接口。

## 哪些 Python 文件是必须的？终态如何收敛成 3 个文件？

> **给初学者的定心丸**：不要被当前 `backend/` 下的 7–8 个 `.py` 文件吓到——对照隔壁的 `third_party/nvidia/backend/`，**Triton 本身只强制要求 `compiler.py` 和 `driver.py`（外加一个设备传输层）**，其余文件大多是为了“没有真芯片 OS + 按章渐进演示 ABI v2→v3”拆出来的过渡胶水层。

| 文件 | 终态去留 | 说明与替代方案 |
| :--- | :--- | :--- |
| `compiler.py` | **必留** | Triton 后端必选接口（`TTIR → LLIR → ELF` 与缓存） |
| `driver.py` | **必留** | Triton 后端必选接口（`kernel[grid](...)` 与设备/buffer 管理） |
| `rtl_transport.py` | **替换（不可凭空删）** | 等价于 NVIDIA 的 `libcuda.so` + PCIe 驱动；仿真期对接 `coral-rvv-sim`，上真硬件后换成薄 C/C++ 驱动（对应 `driver.c`） |
| `entry_codegen.py` | **可彻底删除** | 用 Python 拼 `entry.c` 是早期过渡做法；接通 Ch08.5 `CoralKernelEntryPass.cpp` 后直接在 LLVM IR 里生成 `kernel_entry(ptr %args)`，同时省掉一次 `clang` 调用 |
| `block_launch.py` | **可删除** | Ch03 临时预检草稿，被 `driver.py` / `runtime_abi.py` 接管后即可移除 |
| `abi.py` / `runtime_abi.py` / `runtime_elf.py` | **可合并瘦身** | 仅因教学保留 v2/v3 双版本并拆成多文件；生产版定稿单一 ABI 后直接并入 `driver.py`（ELF 校验可下沉到 C 运行时） |

**收敛后的终态结构（对齐 NVIDIA）**：

```text
third_party/coral/backend/
├── __init__.py
├── compiler.py       # TTIR -> LLIR -> ELF（kernel_entry 由 C++ Pass 直接生成）
├── driver.py         # 含单一 ABI 打包、DeviceBuffer 与参数校验
└── rtl_transport.py  # 对接 coral-rvv-sim（换真芯片只需替换这一个文件）
```

> 因此在第 4 章跑通验收后，不必反复纠结这些 Python 胶水文件——把主要精力投入到 **Ch05–Ch08 的 C++ 编译主线**即可；等单核闭环完成后再按需做一次去脚手架收敛。

## 本章小节目录

- [4.1 节：接通 Coral driver 与 launcher 的真实分派](01-driver-dispatch.md) `[已验证]`：实现 `CoralDriver`、`CoralLauncher`、`runtime_elf.py` 与 `Core0RtlTransport`。
- [4.2 节：管理设备 buffer 生命周期与 v3 变长参数表](02-buffer-lifecycle-v3-abi.md) `[已验证]`：引入 v3 帧与 buffer 生命周期，隔离多核/跨会话状态。
- [4.3 节：实现可复现的 JIT 特化和缓存](03-jit-cache.md) `[已验证]`：复用 2.5 唯一裸机 ELF，升级 `compiler.py` 支持 ABI v2/v3 与完整缓存身份。
- [4.4 节：用标准 JIT 验收单核基础能力](04-jit-acceptance.md) `[已验证]`：用 `kernel[grid](...)` 在 Coral 单核 RTL 上实跑并通过协议 2 适配器完成 G3 门禁。
- [4.5 节：前期代码整理与去脚手架任务](05-backend-cleanup.md) `[已验证]`：移出测试专用 `block_launch.py`、清理残留 `.pyc`，明确 `backend/` 边界与二期 3 文件收敛路线。

## 导航

- 上一章：[第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/README.md)
- 下一章：[第 5 章：接入结构化 IR（TTS、SCF、Linalg 与 MemRef）](../ch05-structured-tts/README.md)
- 返回目录：[全书总目录](../../README.md)
