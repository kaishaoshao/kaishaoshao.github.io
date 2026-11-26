# L09.3 移植真实 HIP 应用（Gap 扫描 → 最小复现 → 数值对拍）与交付清单

自己写的用例总会无意识绕开短板；用 Vortex SDK 里别人写的 HIP 程序（如 `tests/hip/vecadd`）或第三方小型 CUDA/HIP 算子走一遍你的原生工具链，才是最真实的验收。这一节给出可照着做的**六步移植实战流程**与**最终交付支持矩阵模板**。

## 一、自动化 Gap 扫描：在编译前 30 秒摸清全部风险

拿到一个第三方 HIP 源码目录 `$APP_DIR` 后，**不要盲目直接编译**，先用两条 `rg` 命令把三类高风险依赖一次性扫出来：

```bash
# 1. 扫描调用了哪些 HIP Runtime API（核对 libhipvortex 已实现清单）
rg -o '\bhip[A-Z][A-Za-z0-9_]*\b' "$APP_DIR" | sort -u

# 2. 扫描容易踩雷的设备侧假设（warpSize=32/64、大 block、printf、原子、数学库、纹理/动态并行）
rg -n 'warpSize|32|64|256|512|1024|__shfl|__ballot|__any|__all|atomic|printf|__constant__|__device__|sinf|cosf|expf|logf|sqrtf|rsqrtf|__syncthreads_count|hipMemcpyToSymbol|hipHostMalloc' "$APP_DIR"
```

把扫描结果按风险递增分为三类建表：
1. **接口存在性**（如 `hipGetDeviceProperties`、`hipGetErrorString`、`hipMemset`）→ 缺失会直接编译/链接失败；
2. **硬件能力数值假设**（`maxThreadsPerBlock=16`、`warpSize=4`、LMEM 字节数）→ 若程序硬编码 `block = 256` 或 `warpSize = 32`，或 runtime 返回假默认值，会静默算错 grid 或越界！
3. **隐含语义假设**（预编译标量 `libm` 在分歧分支内调用、无 Zacas 的同址 `atomicCAS`、多文件 RDC 链接、设备 `printf`）。

## 二、移植六步法：盘依赖 → 试编 → 缩复现 → 分层修 → 对拍 → 干净交付

### 第 1 步：三步试编（遇到 `.cpp` 后缀显式加 `-x hip`）

```bash
clang++ -### -x hip -mcpu=vortex main.cpp -o main 2>&1 | rg 'triple|target-cpu|march|disable-loop-idiom'
clang++ -x hip -mcpu=vortex -c main.cpp -o main.o
clang++ -x hip -mcpu=vortex main.cpp -o main 2> build.err || echo "exit=$?"
```

### 第 2 步：把遇到的第一个缺口缩成 10 行最小复现

例如应用一上来调用了 `hipGetDevice` + `hipGetDeviceProperties`（注意 `hipGetDevice` 是**单参数** `int*`）：

```cpp
#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
  hipDeviceProp_t prop{};
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return 1;
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return 2;
  std::printf("maxThreadsPerBlock=%d warpSize=%d sharedMemPerBlock=%zu\n",
              prop.maxThreadsPerBlock, prop.warpSize, prop.sharedMemPerBlock);
  return (prop.maxThreadsPerBlock == 16 && prop.warpSize == 4) ? 0 : 3;
}
```

### 第 3 步：分层归因，只修对应层（严禁写“假通过”空桩）

| 报错特征 | 归因层级 | 正确修法 |
|---|---|---|
| `use of undeclared identifier '__shfl_down'` / `hipMemset` | 头文件 / Runtime | 补入 `vortex_hip_device_runtime.h` 或 `libhipvortex` 并加单测 |
| `LLVM ERROR: Cannot select` / `Vortex SIMT violation` | LLVM 后端 | 按 [L08.1](../08-debugging-and-profiling/01-llvm-ir-mir-debugging.md) 截 `.ll`/`.mir` 修 Pass 并补 `lit` 回归 |
| `undefined reference to 'memset'` / `'expf'` | 设备链接 / 编译选项 | 检查 `-mllvm -disable-loop-idiom-all`、`libm.a`、`libclang_rt.builtins-riscv64.a` |
| 编译通过但 SimX 超时 / 算错 | 运行时 / 硬件约束 | 按 [L08.2](../08-debugging-and-profiling/02-simx-trace-and-disasm.md) 用 `trace_correlate.py` 定位 PC 与 `tmask` |

> **底线**：先保存“修复前失败日志”，再修对应层；**宁可返回 `hipErrorNotSupported` 或链接报错，也绝不写返回假值 `256`/`32` 的空桩函数，也不截断 `hipDeviceProp_t` 结构体！**

### 第 4 步：CPU 参考实现与数值容差对拍

对浮点算子（SGEMM、Softmax、数学函数）统一采用 **绝对误差 + 相对误差双阈值**：

```cpp
bool approx_equal(float got, float ref, float atol = 1e-4f, float rtol = 1e-4f) {
  if (std::isnan(got) || std::isinf(got)) return false;
  float diff = std::fabs(got - ref);
  return diff <= atol + rtol * std::fabs(ref);
}
```

必须同时覆盖至少三组规模：**单元素/极小规模（`n=1` 或 `3`）**、**整块规模（`n=32`）**、**混合 lane 非整块规模（`n=37` 或 `17`）**，并在 `-O0` 与 `-O2` 分别验证。

### 第 5 步：干净空目录独立复现

把最终编出的**单个可执行文件**复制到全新空目录，清掉 `VORTEX_DRIVER` 与 `LD_LIBRARY_PATH` 运行，并留存六项身份：`clang++ --version`、LLVM commit、Vortex commit、二进制 `sha256sum`、`llvm-readelf -A`、`-O` 级别。

## 三、最终交付支持矩阵（填写模板，非当前现状）

> **注意**：下表是全部章节开发完成后交付报告的**填写模板**；当前项目的真实进度（仅完成 0～1 级，L04～L09 尚属拟实现路线）以[主题首页](../../README.md) 与 [L02.3 ISA 覆盖矩阵](../02-riscv-target-and-mc/03-intrinsic-builtin-isel.md) 为准，不得直接把模板当已通过。

| 能力 | 填写格式（范围内三态 / 范围外不支持） | 必须附带的证据 |
|---|---|---|
| 一维/二维 map（`vecadd`） | 支持 / 部分 / 未做 | `run.log`、CPU 对照、镜像 SHA-256 |
| 边界与任意控制流（L09.1 五用例） | 支持 / 部分 / 未做 | N=37 混合 lane、O0/O2 `cmp`、`VerifySIMTPass` |
| 块内协作（`reduction`） | 支持 / 部分 / 未做 | 16/17/31/250/256/1000/1024 校验 + 缺屏障负例 |
| 数据复用（`T=4` 分块 SGEMM） | 支持 / 部分 / 未做 | 完整/边缘 tile + `atol/rtol` 容差说明 |
| 整数 `atomicAdd` | 部分 / 支持（注明 A-enabled 独立配置） | `readelf -A` + 100 轮竞争计数 + 非原子负例 |
| Warp Vote (`__all`/`__any`/`__ballot`) & Shfl (`__shfl_down`) | 支持 / 部分 / 未做 | `xvortex-warp.ll` + `pred=2` 与 4-lane 求和运行日志 |
| 设备数学库（`sqrtf` / `libm` `expf`/`sinf`） | 支持 / 部分 / 未做 | `fsqrt.s` 反汇编 + 与 CPU 参考容差比对 |
| 一键编译（`-mcpu=vortex` / `--offload-arch=vortex`） | 支持 / 部分 / 未做 | 空目录清除环境变量运行记录 |
| stream / event 跨流依赖 | 支持 / 部分 / 未做 | 具备区分力的去掉 wait 负例 |
| 跨文件设备链接（RDC） | **未做** | 初版单翻译单元限制 |
| 设备 `printf` / 异常 / RTTI / RV32 / RVV | **不支持** | 范围外，编译期拒绝 |

## 常见反例

| 反例 | 后果 |
|---|---|
| 为让样例编过而写空实现 `hipGetDeviceProperties` 返回 256/32 | 静默算出错误 grid，越界踩内存 |
| 只留“修复后通过”不留“修复前失败” | 无法证明改动确实命中根因 |
| 把参考 chipStar 路径的通过日志混进原生 LLVM 23 交付报告 | 证据污染，无法结算 |
| 对浮点输出用 `==` 硬判或用过大容差 `0.1f` 糊弄 | 要么因 FMA 舍入假失败，要么掩盖真实算法错误 |

## 这一节的产出

- 一套自动化 Gap 扫描命令与六步真实应用移植清单。
- 一份四段式交付报告模板（环境身份 / 可粘贴命令 / CPU 对照与退出码 / 支持矩阵与已知限制）。

---

[上一节 · L09.2](02-metrics-evidence-and-regression.md) · [本章目录](README.md) · [下一节 · 全书目录](../../tutorial.md)
