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

先创建完整头文件 `clang/lib/Driver/ToolChains/VortexHIP.h`（对照 Clang 23 `HIPSPV.h`，**必须重写 `getAuxTriple()` 返回宿主 Triple**，否则设备 `-cc1` 缺少 `-aux-triple x86_64-unknown-linux-gnu` 会导致双端 ABI 布局不一致）：

```cpp
// clang/lib/Driver/ToolChains/VortexHIP.h（基于 Clang 23.1.4，拟实现）
#ifndef LLVM_CLANG_LIB_DRIVER_TOOLCHAINS_VORTEXHIP_H
#define LLVM_CLANG_LIB_DRIVER_TOOLCHAINS_VORTEXHIP_H

#include "Gnu.h"
#include "clang/Driver/Tool.h"
#include "clang/Driver/ToolChain.h"

namespace clang {
namespace driver {
namespace tools {
namespace VortexHIP {

class LLVM_LIBRARY_VISIBILITY Linker final : public Tool {
public:
  Linker(const ToolChain &TC) : Tool("VortexHIP::Linker", "vortex-hip-link", TC) {}
  bool hasIntegratedCPP() const override { return false; }

  void ConstructJob(Compilation &C, const JobAction &JA,
                    const InputInfo &Output, const InputInfoList &Inputs,
                    const llvm::opt::ArgList &Args,
                    const char *LinkingOutput) const override;
};

} // namespace VortexHIP
} // namespace tools

namespace toolchains {

class LLVM_LIBRARY_VISIBILITY VortexHIPToolChain final : public Generic_ELF {
  const ToolChain &HostTC;
public:
  VortexHIPToolChain(const Driver &D, const llvm::Triple &Triple,
                     const ToolChain &HostTC, const llvm::opt::ArgList &Args)
      : Generic_ELF(D, Triple, Args), HostTC(HostTC) {}

  const llvm::Triple *getAuxTriple() const override { return &HostTC.getTriple(); }

  void addClangTargetOptions(const llvm::opt::ArgList &DriverArgs,
                             llvm::opt::ArgStringList &CC1Args,
                             Action::OffloadKind DeviceOffloadKind) const override;
  void AddHIPIncludeArgs(const llvm::opt::ArgList &DriverArgs,
                         llvm::opt::ArgStringList &CC1Args) const override;

protected:
  Tool *buildLinker() const override;
};

} // namespace toolchains
} // namespace driver
} // namespace clang

#endif
```

再实现 `clang/lib/Driver/ToolChains/VortexHIP.cpp`（并加入 `clang/lib/Driver/CMakeLists.txt`），完整实现设备编译选项注入、双步链接打包器 `VortexHIP::Linker::ConstructJob`（`ld.lld` → `pack_vxfatbin.py`）与头文件注入：

```cpp
// clang/lib/Driver/ToolChains/VortexHIP.cpp（基于 Clang 23.1.4，拟实现）
#include "VortexHIP.h"
#include "CommonArgs.h"
#include "clang/Driver/Compilation.h"
#include "clang/Driver/Driver.h"
#include "clang/Driver/InputInfo.h"
#include "clang/Driver/Options.h"
#include "llvm/Support/Path.h"

using namespace clang::driver;
using namespace clang::driver::tools;
using namespace clang::driver::toolchains;
using namespace llvm::opt;

namespace {
// 基于 Clang 可执行文件所在目录 <prefix>/bin 推导出安装根 <prefix>，零硬编码路径！
static std::string getVortexPrefix(const Driver &D) {
  llvm::SmallString<128> Prefix(D.InstalledDir);
  llvm::sys::path::remove_filename(Prefix); // <prefix>/bin -> <prefix>
  return std::string(Prefix);
}
} // namespace

void VortexHIP::Linker::ConstructJob(Compilation &C, const JobAction &JA,
                                     const InputInfo &Output,
                                     const InputInfoList &Inputs,
                                     const ArgList &Args,
                                     const char *LinkingOutput) const {
  (void)LinkingOutput;
  const Driver &D = getToolChain().getDriver();
  std::string Prefix = getVortexPrefix(D);
  std::string ShareDir = Prefix + "/share/vortex";

  // 1) 临时设备 ELF 路径（随后送入 pack_vxfatbin.py 转成最终 Output .vxfatbin）
  const char *TmpElf =
      C.addTempFile(C.getArgs().MakeArgString(D.GetTemporaryPath("vortex-kernel", "elf")));

  // 作业 A：ld.lld 裸机静态链接设备 ELF
  ArgStringList LldArgs;
  LldArgs.push_back("-m");
  LldArgs.push_back("elf64lriscv");
  LldArgs.push_back("-Bstatic");
  LldArgs.push_back("--gc-sections");
  LldArgs.push_back("-T");
  LldArgs.push_back(Args.MakeArgString(ShareDir + "/link64.ld"));
  LldArgs.push_back("--defsym=STARTUP_ADDR=0x180000000");
  LldArgs.push_back(Args.MakeArgString(ShareDir + "/vx_start.S.2.o"));
  for (const InputInfo &II : Inputs)
    if (II.isFilename())
      LldArgs.push_back(II.getFilename());
  LldArgs.push_back(Args.MakeArgString(ShareDir + "/libvortex2.a"));
  LldArgs.push_back(Args.MakeArgString(ShareDir + "/libm_vortex.a"));
  LldArgs.push_back(Args.MakeArgString(ShareDir + "/libc.a"));
  LldArgs.push_back(Args.MakeArgString(ShareDir + "/libclang_rt.builtins-riscv64.a"));
  LldArgs.push_back("-o");
  LldArgs.push_back(TmpElf);

  const char *LldExec = Args.MakeArgString(getToolChain().GetProgramPath("ld.lld"));
  C.addCommand(std::make_unique<Command>(JA, *this, ResponseFileSupport::None(),
                                         LldExec, LldArgs, Inputs,
                                         InputInfo(types::TY_Image, TmpElf, TmpElf)));

  // 作业 B：pack_vxfatbin.py 抽出并剥离 .vortex_kargs -> 调 vxbin.py -> 拼装 VXFATBIN
  ArgStringList PackArgs;
  PackArgs.push_back(Args.MakeArgString(ShareDir + "/pack_vxfatbin.py"));
  PackArgs.push_back("--elf");
  PackArgs.push_back(TmpElf);
  PackArgs.push_back("--vxbin-py");
  PackArgs.push_back(Args.MakeArgString(ShareDir + "/vxbin.py"));
  PackArgs.push_back("--objcopy");
  PackArgs.push_back(Args.MakeArgString(getToolChain().GetProgramPath("llvm-objcopy")));
  PackArgs.push_back("-o");
  PackArgs.push_back(Output.getFilename());

  const char *PyExec = Args.MakeArgString(getToolChain().GetProgramPath("python3"));
  C.addCommand(std::make_unique<Command>(JA, *this, ResponseFileSupport::None(),
                                         PyExec, PackArgs,
                                         InputInfoList{InputInfo(types::TY_Image, TmpElf, TmpElf)},
                                         Output));
}

void VortexHIPToolChain::addClangTargetOptions(
    const ArgList &DriverArgs, ArgStringList &CC1Args,
    Action::OffloadKind DeviceOffloadKind) const {
  if (DeviceOffloadKind != Action::OFK_HIP)
    return;
  CC1Args.push_back("-target-cpu");
  CC1Args.push_back("vortex");
  CC1Args.push_back("-target-abi");
  CC1Args.push_back("lp64d");
  CC1Args.push_back("-mcmodel=medany");
  CC1Args.push_back("-fno-math-errno");
  // 防裸机陷阱（见 L06.4）：禁用 LoopIdiom 把循环改写为 memset/memcpy
  CC1Args.push_back("-mllvm");
  CC1Args.push_back("-disable-loop-idiom-all");
}

void VortexHIPToolChain::AddHIPIncludeArgs(const ArgList &DriverArgs,
                                           ArgStringList &CC1Args) const {
  if (DriverArgs.hasArg(options::OPT_nogpuinc))
    return;
  std::string IncDir = getVortexPrefix(getDriver()) + "/include/vortex-hip";
  CC1Args.push_back("-internal-isystem");
  CC1Args.push_back(DriverArgs.MakeArgString(IncDir));
}

Tool *VortexHIPToolChain::buildLinker() const {
  return new tools::VortexHIP::Linker(*this);
}
```

### 修改文件 4：`clang/lib/Driver/ToolChains/Linux.cpp`（核对自 Clang 23.1.4 第 875–915 行！）

> **Clang 23.1.4 真实接口避坑**：Clang 23 的 Linux 宿主链接库注入点已统一为 **`Linux::addOffloadRTLibs`**（第 882 行，原默认硬编码链接 ROCm `libamdhip64.so`），宿主头文件注入点为 **`Linux::AddHIPIncludeArgs`**（第 877 行）。如果不在这里判断当前 HIP offload 目标是否为 Vortex，宿主侧会继续去找 ROCm 的 `hip_runtime.h` 和 `libamdhip64.so`！

```cpp
// clang/lib/Driver/ToolChains/Linux.cpp
static bool isVortexHIPOffload(const ArgList &Args) {
  for (const Arg *A : Args.filtered(options::OPT_offload_arch_EQ, options::OPT_mcpu_EQ))
    if (StringRef(A->getValue()) == "vortex")
      return true;
  return false;
}

void Linux::AddHIPIncludeArgs(const ArgList &DriverArgs, ArgStringList &CC1Args) const {
  if (isVortexHIPOffload(DriverArgs)) {
    if (!DriverArgs.hasArg(options::OPT_nogpuinc)) {
      llvm::SmallString<128> Inc(getDriver().InstalledDir);
      llvm::sys::path::remove_filename(Inc);
      llvm::sys::path::append(Inc, "include", "vortex-hip");
      CC1Args.push_back("-internal-isystem");
      CC1Args.push_back(DriverArgs.MakeArgString(Inc));
    }
    return;
  }
  RocmInstallation->AddHIPIncludeArgs(DriverArgs, CC1Args);
}

// 在 Linux::addOffloadRTLibs(unsigned ActiveKinds, const ArgList &Args, ArgStringList &CmdArgs) 中：
if ((ActiveKinds & Action::OFK_HIP) && isVortexHIPOffload(Args)) {
  llvm::SmallString<128> LibDir(getDriver().InstalledDir);
  llvm::sys::path::remove_filename(LibDir);
  llvm::sys::path::append(LibDir, "lib");
  CmdArgs.append({"-rpath", Args.MakeArgString(LibDir)});
  CmdArgs.push_back(Args.MakeArgString(StringRef("-L") + LibDir));
  CmdArgs.push_back("-lhipvortex");
  return; // 不再链接 ROCm libamdhip64.so！
}
```

**为什么这套设计如此干净？**
借助 [L01.2](../01-hip-frontend/02-host-fatbin-and-stub.md) 剖析的 `-fcuda-include-gpubinary`：作业 A+B 产出单个 `VXFATBIN` 文件后，Clang `OffloadAction` 自动把它喂给 host `-cc1`，`CGCUDANV.cpp` 把它嵌进 host `.o` 的 `.hip_fatbin` 段并生成 `__hip_module_ctor` 注册代码，最后 `Linux::addOffloadRTLibs` 自动加上 `-rpath <prefix>/lib -lhipvortex`——**完全不需要魔改 host 链接器或手写 `objcopy` 段拼接！**

## 三、本节完整补丁清单、增量构建与 `lit / FileCheck` 驱动测试

| 序号 | 文件路径 | 修改要点 |
|---|---|---|
| 1 | `clang/include/clang/Basic/OffloadArch.h` / `clang/lib/Basic/OffloadArch.cpp` | 注册 `OffloadArch::VORTEX` 与 `IsVortexOffloadArch` |
| 2 | `clang/lib/Driver/Driver.cpp` | `OffloadArchToTriple`、`inferOffloadToolchains`（兼容并剥离 `-mcpu=vortex`）、`getOffloadToolChain` |
| 3 | `clang/lib/Driver/ToolChains/VortexHIP.h` / `.cpp` | 新建 `VortexHIPToolChain` 与 `VortexHIP::Linker::ConstructJob`（`ld.lld` + `pack_vxfatbin.py`） |
| 4 | `clang/lib/Driver/ToolChains/Linux.cpp` | `Linux::AddHIPIncludeArgs` 与 `Linux::addOffloadRTLibs` 切换到 `<prefix>/include/vortex-hip` 与 `-rpath` + `-lhipvortex` |
| 5 | `clang/lib/Driver/CMakeLists.txt` | 加入 `ToolChains/VortexHIP.cpp` |
| 6 | `clang/test/Driver/hip-vortex-offload.hip` | `-###` 驱动回归（同时验 `-mcpu=vortex` 与 `--offload-arch=vortex`） |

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
