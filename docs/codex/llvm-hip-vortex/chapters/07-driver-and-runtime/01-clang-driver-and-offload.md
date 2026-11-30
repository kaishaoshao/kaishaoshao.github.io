# L07.1 Clang 23 Driver 路由：OffloadArch::VORTEX 与 VortexHIPToolChain

这一节解决单源异构编译的入口总控：当你敲下

```bash
clang++ -mcpu=vortex vecadd.hip -o vecadd        # 单源 HIP 快捷入口
clang++ --offload-arch=vortex vecadd.hip -o vecadd # 标准 HIP offload 写法
```

Clang 23 Driver 内部如何把一份 `.hip` 拆成**先编 RV64 设备并打包成 `.vxbin`，再通过 `-fcuda-include-gpubinary` 喂给 x86_64 host 编译，最后链接 `-lhipvortex`** 的四段自动流水线。

## 一、精确诊断当前失败原因（基于本机 Clang 23.1.4 `Driver.cpp`）

核对 `clang/lib/Driver/Driver.cpp` 第 920–1010 行（`inferOffloadToolchains`）：
1. 函数只扫描 `OPT_offload_arch_EQ`，完全忽略 `-mcpu=vortex`，导致 `Archs` 为空，第 991 行默认填入 `amdgcn-amd-amdhsa`，随后 AMDGPU 报 `invalid target ID 'vortex'`；
2. 即使传 `--offload-arch=vortex`，第 948 行的 `if (Kind == Action::OFK_HIP && !IsAMDOffloadArch(ID))` 也会直接报错退出。

## 二、四处精确改码（基于 Clang 23.1.4，拟实现）

### 修改文件 1：`clang/include/clang/Basic/OffloadArch.h` 与 `clang/lib/Basic/OffloadArch.cpp`

```cpp
// clang/include/clang/Basic/OffloadArch.h
enum class OffloadArch {
  // ... 保留已有 SM_* / GFX* ...
  VORTEX,
  LAST,
};
inline bool IsVortexOffloadArch(OffloadArch ID) {
  return ID == OffloadArch::VORTEX;
}

// clang/lib/Basic/OffloadArch.cpp
// 1. StringToOffloadArch(StringRef S): 增加 .Case("vortex", OffloadArch::VORTEX)
// 2. OffloadArchToString(OffloadArch A): 增加 case OffloadArch::VORTEX: return "vortex";
```

### 修改文件 2：`clang/lib/Driver/Driver.cpp`（三处插入点）

```cpp
// 插入点 A：OffloadArchToTriple(...)
if (IsVortexOffloadArch(ID))
  return llvm::Triple("riscv64-unknown-elf");

// 插入点 B：inferOffloadToolchains(Compilation &C, Action::OffloadKind Kind)
bool ConsumedVortexMcpu = false;
if (Kind == Action::OFK_HIP) {
  for (Arg *A : C.getInputArgs().filtered(options::OPT_mcpu_EQ)) {
    if (StringRef(A->getValue()) == "vortex") {
      Archs.insert("vortex");
      A->claim();
      ConsumedVortexMcpu = true;
    }
  }
}
// 放行 IsVortexOffloadArch：
if (Kind == Action::OFK_HIP && !IsAMDOffloadArch(ID) && !IsVortexOffloadArch(ID)) {
  C.getDriver().Diag(clang::diag::err_drv_offload_bad_gpu_arch) << "HIP" << Arch;
  return {};
}
// 在函数末尾与 OPT_offload_arch_EQ 一起剥离，防止 x86_64 host 收到 -mcpu=vortex！
if (ConsumedVortexMcpu)
  C.getArgs().eraseArg(options::OPT_mcpu_EQ);

// 插入点 C：Driver::getOffloadToolChain(...)（约第 7058 行 switch (Target.getArch())）
case llvm::Triple::riscv64:
  if (Kind == Action::OFK_HIP)
    TC = std::make_unique<toolchains::VortexHIPToolChain>(*this, Target, *HostTC, Args);
  break;
```

### 修改文件 3：新建 `clang/lib/Driver/ToolChains/VortexHIP.h` 与 `.cpp`

将 `VortexHIP.cpp` 加入 `clang/lib/Driver/CMakeLists.txt`。它只负责三件事：

```cpp
// clang/lib/Driver/ToolChains/VortexHIP.cpp（核心职责骨架）
class VortexHIPToolChain final : public Generic_ELF {
  const ToolChain &HostTC;
public:
  VortexHIPToolChain(const Driver &D, const llvm::Triple &Triple,
                     const ToolChain &HostTC, const llvm::opt::ArgList &Args)
      : Generic_ELF(D, Triple, Args), HostTC(HostTC) {}

  // 1. 设备侧编译参数：自动补全 RV64 + vortex + xvortex + lp64d + medany
  void addClangTargetOptions(const llvm::opt::ArgList &DriverArgs,
                             llvm::opt::ArgStringList &CC1Args,
                             Action::OffloadKind DeviceOffloadKind) const override {
    if (DeviceOffloadKind != Action::OFK_HIP)
      return;
    CC1Args.push_back("-target-cpu");
    CC1Args.push_back("vortex");
    CC1Args.push_back("-target-abi");
    CC1Args.push_back("lp64d");
    CC1Args.push_back("-mcmodel=medany");
    // 防裸机陷阱（见 L06.4）：禁用 LoopIdiom 把循环改写为 memset/memcpy，并禁止 math errno
    CC1Args.push_back("-mllvm");
    CC1Args.push_back("-disable-loop-idiom-all");
    // 注入安装目录下的 <install>/include/vortex-hip 设备头文件搜索路径
  }

  // 2. 设备侧链接 + 打包：构造两条子命令
  //    a) ld.lld -m elf64lriscv -T link64.ld --defsym=STARTUP_ADDR=0x180000000 --gc-sections
  //       vx_start.S.2.o <device.o> -lvortex2 -lm -lc libclang_rt.builtins-riscv64.a -o <tmp.elf>
  //    b) python3 pack_vxfatbin.py --elf <tmp.elf> -o <tmp.vxfatbin>
  //       （自动 dump 并剥离 .vortex_kargs 后调用 vxbin.py，拼装成 VXFATBIN 容器，见 examples/l07/pack_vxfatbin.py）
  //    c) 随后 Clang OffloadAction 自动把 <tmp.vxfatbin> 通过
  //       `-fcuda-include-gpubinary <tmp.vxfatbin>` 传给 Host 侧 clang -cc1！
  Tool *buildLinker() const override;

  // 3. 宿主链接阶段追加 -lhipvortex 与安装目录 -Wl,-rpath,<install>/lib
  void AddHIPRuntimeLibArgs(const llvm::opt::ArgList &Args,
                            llvm::opt::ArgStringList &CmdArgs) const;
};
```

**为什么这套设计如此干净？**
借助 [L01.2](../01-hip-frontend/02-host-fatbin-and-stub.md) 剖析的 `-fcuda-include-gpubinary`：设备作业先产出打包好的单文件镜像，再作为输入喂给 host `-cc1`，`CGCUDANV.cpp` 自动把它嵌进 host `.o` 的 `.hip_fatbin` 段并生成 `__hip_module_ctor` 注册代码——**完全不需要魔改 host 链接器或手写 `objcopy` 段拼接！**

## 三、本节完整补丁清单、增量构建与 `lit / FileCheck` 驱动测试

| 序号 | 文件路径 | 修改要点 |
|---|---|---|
| 1 | `clang/include/clang/Basic/OffloadArch.h` / `clang/lib/Basic/OffloadArch.cpp` | 注册 `OffloadArch::VORTEX` 与 `IsVortexOffloadArch` |
| 2 | `clang/lib/Driver/Driver.cpp` | `OffloadArchToTriple`、`inferOffloadToolchains`（兼容并剥离 `-mcpu=vortex`）、`getOffloadToolChain` |
| 3 | `clang/lib/Driver/ToolChains/VortexHIP.h` / `.cpp` | 新建 `VortexHIPToolChain`（设备参数、链接+`vxbin.py` 打包、`-lhipvortex` + `-rpath`） |
| 4 | `clang/lib/Driver/CMakeLists.txt` | 加入 `ToolChains/VortexHIP.cpp` |
| 5 | `clang/test/Driver/hip-vortex-offload.hip` | `-###` 驱动回归（同时验 `-mcpu=vortex` 与 `--offload-arch=vortex`） |

```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 --target clang FileCheck
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/clang/test/Driver/hip-vortex-offload.hip
```

新建 `clang/test/Driver/hip-vortex-offload.hip`：

```cpp
// RUN: %clang -### -x hip -mcpu=vortex --target=x86_64-unknown-linux-gnu -nogpuinc -nogpulib %s 2>&1 \
// RUN:   | FileCheck %s
// RUN: %clang -### -x hip --offload-arch=vortex --target=x86_64-unknown-linux-gnu -nogpuinc -nogpulib %s 2>&1 \
// RUN:   | FileCheck %s

// CHECK-DAG: "-cc1" "-triple" "riscv64-unknown-elf"{{.*}}"-fcuda-is-device"{{.*}}"-target-cpu" "vortex"
// CHECK-DAG: "-cc1" "-triple" "x86_64-unknown-linux-gnu"{{.*}}"-fcuda-include-gpubinary"
// CHECK-NOT: "-triple" "x86_64-unknown-linux-gnu"{{.*}}"-target-cpu" "vortex"
```

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 忘记在 `inferOffloadToolchains` 剥离 `-mcpu=vortex` | x86_64 host 收到 `-target-cpu vortex` 直接报未知 CPU |
| 在 `VortexHIPToolChain` 里硬编码 `/home/kaikai/vortex-word` 绝对路径 | 换目录或安装部署后彻底失效，应基于 `D.InstalledDir` 相对寻址 |
| 没先验收 `libhipvortex` 就先调试全自动 Driver | 报错时分不清是 Driver 打包错还是 runtime 加载错 |

## 这一节的产出

- `OffloadArch`、`Driver.cpp`、`VortexHIPToolChain` 完整改码方案与 `hip-vortex-offload.hip` 驱动回归测试。

---

[上一节 · L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md) · [本章目录](README.md) · [下一节 · L07.2](02-native-hip-runtime-core.md)
