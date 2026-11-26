# L02.1 CPU、Subtarget、xvortex Feature 与 kernel 标记契约

这一节解决三个基础后端契约：① 在 LLVM `RISCV` Target 注册 `xvortex` 扩展与 `-mcpu=vortex`；② 在 Clang CodeGen 发射受 `xvortex` 门控的 `vortex-hip-kernel` 标记；③ 补上 RV32 位宽冲突与去掉 `xvortex` 时的编译期诊断。

## 一、TableGen 底层机制：`RISCVExtension` 如何生成 C++ 代码

在 LLVM 23 的 RISC-V 后端中，新增一个 Vendor 扩展绝不是手写一堆 `if (CPU == "vortex")`，而是通过 `RISCVFeatures.td` 与 `RISCVProcessors.td` 让 `llvm-tblgen` 自动生成四处代码（落入构建目录 `build/llvm/lib/Target/RISCV/RISCVGenSubtargetInfo.inc`）：
1. `RISCV::FeatureVendorXVortex` 枚举位；
2. `RISCVSubtarget::hasVendorXVortex()` 查询方法（所有 Pass、ISel、TTI 统一查它，**严禁字符串比较 CPU 名**）；
3. `RISCVISAInfo` 中的扩展名 `xvortex` 与版本号 `1.0`（自动进入 `-march` 解析和 `.riscv.attributes` 的 `xvortex1p0`）；
4. 汇编器谓词 `HasVendorXVortex`（在 `RISCVGenAsmMatcher.inc` 里自动拦截 `-mattr=-xvortex` 的非法指令）。

### 修改文件 1：`llvm/lib/Target/RISCV/RISCVFeatures.td`（已合入 `2cbb216a2`）

```tablegen
//===----------------------------------------------------------------------===//
// Vortex Extensions
//===----------------------------------------------------------------------===//
def FeatureVendorXVortex
    : RISCVExtension<1, 0, "Vortex SIMT extension">;
def HasVendorXVortex
    : Predicate<"Subtarget->hasVendorXVortex()">,
      AssemblerPredicate<(all_of FeatureVendorXVortex),
                         "'XVortex' (Vortex SIMT extensions)">;
```

### 修改文件 2：`llvm/lib/Target/RISCV/RISCVProcessors.td`（已合入 `2cbb216a2`）

```tablegen
// 调度模型选保守的 RocketModel（CompleteModel = false，未建模自定义指令不报错）
// 特性列表严格对齐默认 VX_config.toml：A 与 C 默认关闭！
def VORTEX : RISCVProcessorModel<"vortex",
                                 RocketModel,
                                 [Feature64Bit,
                                  FeatureStdExtI,
                                  FeatureStdExtM,
                                  FeatureStdExtF,
                                  FeatureStdExtD,
                                  FeatureStdExtZicsr,
                                  FeatureStdExtZifencei,
                                  FeatureStdExtZicond,
                                  FeatureVendorXVortex]>;
```

## 二、逻辑 kernel 身份标记与门控收窄

### 修改文件 3：`clang/lib/CodeGen/Targets/RISCV.cpp`

插入点：`RISCVTargetCodeGenInfo::setTargetAttributes`（约第 1108 行）。

当前 `dev/vortex` 提交 `d558c7fd0` 只检查了 `CUDAIsDevice && FD->hasAttr<CUDAGlobalAttr>()`，导致 2026-11-23 实测时 `generic-rv64` 也被打上了 `vortex-hip-kernel`。核对 LLVM 23.1.4 的 `clang/lib/Basic/Targets/RISCV.cpp`（第 397 行），`RISCVTargetInfo::hasFeature(StringRef)` 直接转发给 `ISAInfo->hasExtension(Feature)`，因此**精确修复只需收窄一行门控**（拟实现修复）：

```cpp
// clang/lib/CodeGen/Targets/RISCV.cpp (RISCVTargetCodeGenInfo::setTargetAttributes)
if (CGM.getLangOpts().CUDAIsDevice && FD->hasAttr<CUDAGlobalAttr>()) {
  if (CGM.getTarget().hasFeature("xvortex")) {
    Fn->addFnAttr("vortex-hip-kernel");
    Fn->addFnAttr(llvm::Attribute::NoInline);
  } else if (CGM.getTarget().getTargetOpts().CPU == "vortex") {
    // 用户显式指定 -mcpu=vortex 但又用 -march 关掉了 xvortex -> 立即报错，不能静默生成
    CGM.Error(FD->getLocation(),
              "'-mcpu=vortex' requires the 'xvortex' extension for HIP kernels");
  }
}
```

同时，在 `clang/lib/Driver/ToolChains/Arch/RISCV.cpp` 的 `getRISCVTargetFeatures` 中补上位宽诊断（拟实现），防止 `--target=riscv32-unknown-elf -mcpu=vortex` 静默切位宽：

```cpp
// clang/lib/Driver/ToolChains/Arch/RISCV.cpp
if (CPU == "vortex" && Triple.isRISCV32()) {
  D.Diag(diag::err_drv_invalid_arch_name)
      << "-mcpu=vortex (initial Vortex HIP backend supports RV64 only)";
}
```

## 三、选项矩阵与正式 `lit / FileCheck` 回归

| 输入组合 | 期望行为 | 核对手段 |
|---|---|---|
| `--target=riscv64-unknown-elf -mcpu=vortex` | 默认 `rv64imfd_zicsr_zifencei_zicond_xvortex1p0` + `lp64d`（关 A/C） | `-###` + `llvm-readelf -A` |
| `-mcpu=vortex` + `-march` 去掉 `xvortex` 编 kernel | 编译期报错（上面 else-if 诊断） | 负例 `not %clang_cc1` |
| `--target=riscv32-unknown-elf -mcpu=vortex` | 报 RV32 位宽冲突 | Driver 负例 |
| `generic-rv64` 编 `__global__` | **不带** `vortex-hip-kernel` | `GENERIC-NOT` |
| 单源 `.hip` + `--offload-arch=vortex` / `-mcpu=vortex` | 走 `VortexHIPToolChain`（第 7 章） | 当前失败，第 7 章打通 |

增量编译并运行两份 `lit` 测试：

```bash
# 1. 增量编译（仅重编受影响的 TableGen 目标、Clang 与 llc）
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 \
  --target clang llc llvm-mc FileCheck

# 2. 用 llvm-lit 精准跑本节两份回归，无需全量跑测试套
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/llvm/test/CodeGen/RISCV/vortex-cpu.ll \
  /home/kaikai/vortex-word/llvm-project/clang/test/CodeGenHIP/vortex-kernel-attr.hip
```

### 本节完整补丁清单（照着改就能编过）

| 序号 | 文件路径 | 修改位置与职责 | 是否需改 `CMakeLists.txt` |
|---|---|---|---|
| 1 | `llvm/lib/Target/RISCV/RISCVFeatures.td` | 新增 `FeatureVendorXVortex` + `HasVendorXVortex` | 否（已被 `RISCV.td` include） |
| 2 | `llvm/lib/Target/RISCV/RISCVProcessors.td` | 新增 `def VORTEX : RISCVProcessorModel<"vortex", RocketModel, [...]>` | 否 |
| 3 | `clang/lib/CodeGen/Targets/RISCV.cpp` | `RISCVTargetCodeGenInfo::setTargetAttributes` 收窄 `hasFeature("xvortex")` 门控 | 否 |
| 4 | `clang/lib/Driver/ToolChains/Arch/RISCV.cpp` | `getRISCVTargetFeatures` 补 RV32 位宽冲突诊断 | 否 |
| 5 | `llvm/test/CodeGen/RISCV/vortex-cpu.ll` | 验证 `.attribute 5` 与默认扩展集合 | 否（`lit` 自动发现） |
| 6 | `clang/test/CodeGenHIP/vortex-kernel-attr.hip` | 验证 `vortex` 带标记、`generic-rv64` 不带标记 | 否 |

> **如何一眼确认 TableGen 生成成功**：编译完成后执行 `rg 'FeatureVendorXVortex|hasVendorXVortex' /home/kaikai/vortex-word/build/llvm/lib/Target/RISCV/RISCVGenSubtargetInfo.inc`，应立刻看到 `FeatureVendorXVortex` 枚举与内联 getter。

```llvm
; llvm/test/CodeGen/RISCV/vortex-cpu.ll
; RUN: llc -mtriple=riscv64 -mcpu=vortex -filetype=asm %s -o - | FileCheck %s
; CHECK: .attribute 5, "rv64i2p1_m2p0_f2p2_d2p2_zicsr2p0_zifencei2p0_zicond1p0_xvortex1p0"
define i32 @add(i32 %a, i32 %b) {
  %r = add i32 %a, %b
  ret i32 %r
}
```

```cpp
// clang/test/CodeGenHIP/vortex-kernel-attr.hip
// RUN: %clang_cc1 -triple riscv64-unknown-elf -target-cpu vortex \
// RUN:   -target-feature +m -target-feature +f -target-feature +d \
// RUN:   -target-feature +xvortex -target-abi lp64d \
// RUN:   -x hip -fcuda-is-device -emit-llvm -O2 %s -o - | FileCheck %s --check-prefix=VORTEX
// RUN: %clang_cc1 -triple riscv64-unknown-elf -target-cpu generic-rv64 \
// RUN:   -target-feature +m -target-feature +f -target-feature +d \
// RUN:   -target-abi lp64d -x hip -fcuda-is-device -emit-llvm -O2 %s -o - \
// RUN:   | FileCheck %s --check-prefix=GENERIC

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
__device__ int twice(int v) { return v * 2; }
__global__ void store42(int* out) { *out = 42; }

// VORTEX: define dso_local void @_Z7store42Pi(ptr {{.*}}) #[[KATTR:[0-9]+]]
// VORTEX: attributes #[[KATTR]] = { {{.*}}noinline{{.*}}"vortex-hip-kernel"{{.*}} }
// GENERIC-NOT: "vortex-hip-kernel"
```

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 在后端 Pass 里写 `Subtarget.getCPU() == "vortex"` | 换了派生 CPU 或显式 `-march` 立刻失效；必须查 `hasVendorXVortex()` |
| 忘记加 `noinline` | `-O2` 下 kernel 被内联或擦除，下游找不到入口 |
| 混淆 `vortex-hip-kernel`（IR 逻辑标记）与 `__vx_kentry_*`（二进制打包入口） | 打了 IR 标记并不等于镜像可加载，两者转换在第 3 章 `RISCVVortexKEntryPass` 完成 |

## 这一节的产出

- `RISCVFeatures.td`、`RISCVProcessors.td`、`clang/lib/CodeGen/Targets/RISCV.cpp` 与两份 `lit` 测试。

---

[上一节 · L01.3](../01-hip-frontend/03-device-ir-and-headers.md) · [本章目录](README.md) · [下一节 · L02.2](02-mc-custom-isa.md)
