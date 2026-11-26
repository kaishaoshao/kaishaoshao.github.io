# L08.3 移植 Vortex SDK 真实 HIP 程序与交付支持矩阵

自己写的用例总会无意识绕开短板；用 Vortex SDK 里别人写的 HIP 程序（如 `tests/hip/vecadd`）走一遍你的原生工具链，才是最真实的验收。

## 一、移植六步法：盘依赖 → 缩复现 → 归因 → 只修对应层

1. **盘点三类依赖（风险递增）**：
   - 接口存在性（如 `hipGetDeviceProperties`、`hipGetErrorString`）→ 缺失会直接编译/链接失败；
   - 能力数值（`maxThreadsPerBlock=16`、`warpSize=4`、LMEM 字节数）→ 返回假默认值（256/32）会静默算错 grid；
   - 隐含假设（1D 索引、单设备、浮点容差、构建脚本硬编码 `-DMAX_BLOCK=256`）。
2. **三步试编（遇到 `.cpp` 后缀显式加 `-x hip`）**：
   ```bash
   clang++ -### -x hip -mcpu=vortex main.cpp -o main 2>&1 | rg 'triple|target-cpu|march'
   clang++ -x hip -mcpu=vortex -c main.cpp -o main.o
   clang++ -x hip -mcpu=vortex main.cpp -o main 2> build.err || echo "exit=$?"
   ```
3. **先把第一个缺口缩成 10 行最小复现**（例如单独测 `hipGetDevice(&dev)` + `hipGetDeviceProperties(&prop, dev)`，注意 `hipGetDevice` 是单参数！）：
   ```cpp
   #include <hip/hip_runtime.h>
   #include <cstdio>
   int main() {
     hipDeviceProp_t prop{};
     int dev = 0;
     if (hipGetDevice(&dev) != hipSuccess) return 1;
     if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return 2;
     std::printf("maxThreadsPerBlock=%d warpSize=%d\n",
                 prop.maxThreadsPerBlock, prop.warpSize);
     return (prop.maxThreadsPerBlock == 16 && prop.warpSize == 4) ? 0 : 3;
   }
   ```
4. **先保存“修复前失败”，再修对应层，不魔改原程序算法**（宁可链接报错，也绝不写返回假值 256/32 的空桩函数，也不截断 `hipDeviceProp_t` 结构体）。
5. **多规模 + O0/O2 回归**（`-n 1 / 32 / 37`，浮点按约定容差对拍 CPU 参考）。
6. **干净空目录复现**（清掉 `VORTEX_DRIVER` 与 `LD_LIBRARY_PATH`，记录六项身份：编译器 `--version`、源码 commit、SDK commit、`sha256sum`、`readelf -A`、`-O` 级别）。

## 二、最终交付支持矩阵（填写模板，非当前现状）

> **注意**：下表是全部章节开发完成后交付报告的**填写模板**；当前项目的真实进度（仅完成 0～1 级，L04～L08 尚属拟实现路线）以[主题首页](../../README.md) 与 [L02.3 ISA 覆盖矩阵](../02-riscv-target-and-mc/03-intrinsic-builtin-isel.md) 为准，不得直接把模板当已通过。

| 能力 | 填写格式（范围内三态 / 范围外不支持） | 必须附带的证据 |
|---|---|---|
| 一维/二维 map（`vecadd`） | 支持 / 部分 / 未做 | `run.log`、CPU 对照、镜像 SHA-256 |
| 边界与任意控制流（L08.1 五用例） | 支持 / 部分 / 未做 | N=37 混合 lane、O0/O2 `cmp`、`VerifySIMTPass` |
| 块内协作（`reduction`） | 支持 / 部分 / 未做 | 16/17/31/250/256/1000/1024 校验 |
| 数据复用（`T=4` 分块 SGEMM） | 支持 / 部分 / 未做 | 完整/边缘 tile + 容差说明 |
| 整数 `atomicAdd` | 部分 / 支持（注明 A-enabled 独立配置） | `readelf -A` + 100 轮竞争计数 + 内存序测试 |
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

## 这一节的产出

- 一份四段式交付报告（环境身份 / 可粘贴命令 / CPU 对照与退出码 / 支持矩阵与已知限制）。

---

[上一节 · L08.2](02-metrics-evidence-and-regression.md) · [本章目录](README.md) · [下一节 · 全书目录](../../tutorial.md)
