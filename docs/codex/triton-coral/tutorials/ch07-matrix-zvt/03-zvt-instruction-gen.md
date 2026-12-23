# 7.3 节：按固定 SDK 生成可执行的 Zvt 指令

## 1. 这节课做什么
- **功能目标**：按固定 SDK 生成可执行的 Zvt 指令。
- **支持语法**：`Zvt 专用矩阵指令生成 (minit, mload, mmul 等)`
- **涉及方言**：Coral Zvt 指令集
- **所属章节**：第 7 章（CLI 门禁参数：`--stage S8`，详见全书目录阶段号对照表）
- **实现注意**：核对 mstatus 使能及矩阵配置状态。矩阵活跃区间内要保护 mtype/altfmt，注意 vsetvli 的影响。

## 2. 核心代码实现
已有 INT8→INT32 microkernel 在 `coralnpu` 的 `experiments/multicore/device/zvt.c`。入口验证 v2 参数帧，用三个 binding 读取 A/B/C 地址。先设置 `mstatus` 中的 `0x60000000`，再用 `msetmtype`、`msettn`、`vtzero` 配置并清零 tile。接着四次 `vle8.v` 取数和 `vtmms.tvv` 累加，最后以 `vtmv.v.t`、`vse32.v` 写回各行并执行 `vtdiscard`。[含完整汇编与寄存器约束的源码](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/device/zvt.c)

[matmul.c](../../examples/ch07/matmul.c) 把已打包的 A/B 和部分输出 C 放进设备叶函数使用的 v2 帧。外层 kernel 仍接收第 4 章的 v3 帧。构建时把固定 `zvt.c` 的入口改名为 `coral_zvt_tile_entry`，两个入口便可同时链接。

```c
extern void coral_zvt_tile_entry(volatile NcKernelArgs *tile);

static int zvt_tile(const int8_t *a, const int8_t *b, int32_t *c) {
  volatile uint32_t done = 0;
  NcKernelArgs tile;
  // Only these fields are read by the pinned leaf microkernel.
  tile.abi = 2;
  tile.size = sizeof(tile);
  tile.bindings[0] = (uint32_t)(uintptr_t)a;
  tile.bindings[1] = (uint32_t)(uintptr_t)b;
  tile.bindings[2] = (uint32_t)(uintptr_t)c;
  tile.done = (uint32_t)(uintptr_t)&done;
  coral_zvt_tile_entry(&tile);
  return done != 1;
}
```

## 3. 解释说明与注释
现有微内核的 16×16×4 分块使用有符号 INT8，结果逐项验证为 INT32。加载、配置、累加和取行放在同一 asm 块内，避免中间的 `vsetvli` 重置矩阵状态。已有 LLVM 补丁提供指令编码及工具链支持。后续 Triton 的 dot lowering 要从真实 TTIR 决定如何调用或生成该内核。[固定 LLVM 补丁](https://github.com/Learn-Compiler/coralnpu-compiler/blob/5c68026/llvm-project-0001-add-zvt-support.patch)

### 链接标准 MemRef 调用 ABI

在 Linux 主机与 RV32 设备代码间分别编译 [matmul.c](../../examples/ch07/matmul.c) 的对应分支。把 [MatrixDescriptor.h](../../examples/ch07/MatrixDescriptor.h) 与设备源码放在一起。上节生成带 `llvm.emit_c_interface` 的私有声明，`convert-func-to-llvm=index-bitwidth=32` 生成对 `_mlir_ciface_coral_zvt_accumulate_i8` 的调用。

设备 wrapper 接收三份 rank-2 描述符指针。取 aligned pointer 和以元素计的 offset，再按每 4 个 K 元素装包。每次微内核写一个 partial tile，wrapper 累加到输入 C 的已有值。微内核失败时触发 trap，外层入口不应写成功完成字。构建时把 wrapper 和固定版本的 `zvt.c` 一同传入链接，禁止未解析符号。

### 接入 Coral 后端：`start.S`、`compiler.py` 与 Zvt 静态链接

承接 [6.1 节](../ch06-vector-rvv/01-vlen-vectorization.md) 预留的后端钩子，启用 Zvt 矩阵微内核只需同步更新三处：

1. **`third_party/coral/backend/runtime/start.S`**：在 6.1 的 `FS (0x6000) | VS (0x0600)` 基础上同步打开 Zvt 矩阵扩展使能位 `0x60000000`（`zvt.c` 内部也会做幂等设置）：
   ```asm
     /* [7.3 升级 6.1] 开启 FS(0x6000) + VS(0x0600) + Zvt(0x60000000)。 */
     li t0, 0x60006600
     csrs mstatus, t0
     fscsr zero
   ```
2. **`third_party/coral/backend/compiler.py`**：
   - 将 [examples/ch07/matmul.c](../../examples/ch07/matmul.c)、[MatrixDescriptor.h](../../examples/ch07/MatrixDescriptor.h) 与芯片仓库固定版本的 `zvt.c` 放入 `backend/runtime/`；
   - 将 `matmul.c`（**默认不定义 `kernel_entry()`**，避免与 `entry.c` 冲突；仅 `examples/ch07/run.py` 独立测试夹具传入 `-DCORAL_STANDALONE_FIXTURE`）登记到 `_RUNTIME_EXTRA_SRCS`，将 `MatrixDescriptor.h` 登记到 `_RUNTIME_EXTRA_HEADERS`。编译 `zvt.o` 时必须显式传入 **`-Dkernel_entry=coral_zvt_tile_entry`**（否则会与 `entry.c` 的 `kernel_entry` 冲突！）以及 **`-Xclang -target-feature -Xclang +zvtbase -Xclang -target-feature -Xclang +zvt8e -Xclang -target-feature -Xclang +zvti8i32mm`**（对齐 `examples/ch07/run.py`），并将 `zvt.o` 登记到 `_RUNTIME_EXTRA_OBJECTS`。这样 7.2 生成的 `_mlir_ciface_coral_zvt_accumulate_i8` 就会在静态链接时自动解析，无需修改外部调用接口。
   - **MVP 边界提示**：[LowerCoralTile.cpp](../../examples/ch07/LowerCoralTile.cpp) 目前要求操作数由 `memref.alloc`/`alloca` 定义且为精确 `{16,32}×{32,16}→{16,16}`（INT8）或 `{16,16}`（FP16）identity 布局；来自函数参数或 `memref.subview` 的输入会回退到通用循环降级，`17×19×35` 尾块打包目前位于 `matmul.c` 夹具路径内；`zvt.c` 仅覆盖 signed INT8 `16×16×4`（不含 `flags.bzl` 中的 BF16 `Zvt` 路径）。

## 4. 测试与验证代码

[本章的 run.py](../../examples/ch07/run.py) 从固定芯片提交提取已有微内核，在本次临时目录编译成 `coral_zvt_tile_entry`。新写的 [v3 矩阵 wrapper](../../examples/ch07/matmul.c) 通过这份叶函数生成真实 `matmul-zvt.elf`，同时验证链接、Zvt 操作码和静态栈预算。执行命令见 [7.4](04-single-core-matrix.md#3-运行参考代码与设备验收)。
在本地 `coralnpu` 仓库已有 Zvt 固件中查指令，并以现有仿真入口验证设备执行。

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
cd "$workspace/coralnpu"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
"$sdk/bin/llvm-objdump" -d experiments/multicore/tools/die/logs/firmware/zvt.elf \
  | grep -E 'msetmtype|vtmms\.tvv|vtmv\.v\.t'
python3 experiments/multicore/tools/ncoral.py pipeline --zvt --test --jobs 2
```

历史记录中两组有符号 INT8 回归均逐项检查 1024 个输出，共四个核且每核 4 次矩阵派发，checksum 为 177。[执行验证](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/docs/dma_events_zvt_validation.json)

下一节在 core0 上验收矩阵对齐块、尾块与 RVV/Zvt 状态切换：[7.4 节：验收 core0 矩阵、尾块与指令状态](04-single-core-matrix.md)。

## 完整的设备端矩阵包装

把下列文件加入 `backend/runtime/`。描述符来自 5.5 的 index32 MemRef 降级；包装把连续 tile 整理成设备叶函数所需的形态。锁定芯片仓里的 Zvt 微内核通过 7.4 runner 引用。

### `MatrixDescriptor.h`

完整头文件内容已在 [7.2 节 `MatrixDescriptor.h`](02-tile-representation.md#matrixdescriptorh) 给出，对应源文件 [examples/ch07/MatrixDescriptor.h](../../examples/ch07/MatrixDescriptor.h)（此处不再重复粘贴）。

### `matmul.c`

```c
#include <stdint.h>
#include "task_abi.h"
#include "MatrixDescriptor.h"

enum { TM = 16, TN = 16, TK = 4 };
typedef int (*Tile)(const int8_t *, const int8_t *, int32_t *);

static int multiply_program(const int8_t *a, const int8_t *b, uint32_t *c,
                            uint32_t m, uint32_t n, uint32_t k, uint32_t sa,
                            uint32_t sb, uint32_t sc, uint32_t px, uint32_t py,
                            Tile tile) {
  uint32_t r0 = px * TM, c0 = py * TN;
  if (r0 >= m || c0 >= n)
    return 0;
  uint32_t acc[TM * TN];
  int32_t partial[TM * TN];
  int8_t ap[TK * TM], bp[TK * TN];
  for (unsigned i = 0; i < TM * TN; ++i)
    acc[i] = 0;
  uint32_t valid_m = m - r0 < TM ? m - r0 : TM;
  uint32_t valid_n = n - c0 < TN ? n - c0 : TN;
  for (uint32_t t0 = 0; t0 < k; t0 += TK) {
    for (unsigned t = 0; t < TK; ++t) {
      // Hardware reads four K-major rows. Padding is introduced before the tile.
      for (unsigned r = 0; r < TM; ++r)
        ap[t * TM + r] = r < valid_m && t0 + t < k ? a[(r0 + r) * sa + t0 + t] : 0;
      for (unsigned col = 0; col < TN; ++col)
        bp[t * TN + col] = col < valid_n && t0 + t < k ? b[(t0 + t) * sb + c0 + col] : 0;
    }
    if (tile(ap, bp, partial))
      return 1;
    for (unsigned i = 0; i < TM * TN; ++i)
      acc[i] += (uint32_t)partial[i];
  }
  // Never write the padding of C, including the last physical row.
  for (unsigned r = 0; r < valid_m; ++r)
    for (unsigned col = 0; col < valid_n; ++col)
      c[(r0 + r) * sc + c0 + col] = acc[r * TN + col];
  return 0;
}

#ifdef CORAL_HOST_TEST
static int reference_tile(const int8_t *a, const int8_t *b, int32_t *out) {
  for (unsigned r = 0; r < TM; ++r) {
    for (unsigned col = 0; col < TN; ++col) {
      int32_t sum = 0;
      for (unsigned k = 0; k < TK; ++k)
        sum += (int32_t)a[k * TM + r] * (int32_t)b[k * TN + col];
      out[r * TN + col] = sum;
    }
  }
  return 0;
}

int host_program(const int8_t *a, const int8_t *b, uint32_t *c,
                 uint32_t m, uint32_t n, uint32_t k, uint32_t sa, uint32_t sb,
                 uint32_t sc, uint32_t px, uint32_t py) {
  return multiply_program(a, b, c, m, n, k, sa, sb, sc, px, py, reference_tile);
}
#else
extern void coral_zvt_tile_entry(volatile NcKernelArgs *tile);

static int zvt_tile(const int8_t *a, const int8_t *b, int32_t *c) {
  volatile uint32_t done = 0;
  NcKernelArgs tile;
  // Only these fields are read by the pinned leaf microkernel.
  tile.abi = 2;
  tile.size = sizeof(tile);
  tile.bindings[0] = (uint32_t)(uintptr_t)a;
  tile.bindings[1] = (uint32_t)(uintptr_t)b;
  tile.bindings[2] = (uint32_t)(uintptr_t)c;
  tile.done = (uint32_t)(uintptr_t)&done;
  coral_zvt_tile_entry(&tile);
  return done != 1;
}


void _mlir_ciface_coral_zvt_accumulate_i8(const MatrixDescriptor *a_desc,
                                        const MatrixDescriptor *b_desc,
                                        const MatrixDescriptor *c_desc) {
  const int8_t *a = (const int8_t *)a_desc->aligned + a_desc->offset;
  const int8_t *b = (const int8_t *)b_desc->aligned + b_desc->offset;
  uint32_t *c = (uint32_t *)c_desc->aligned + c_desc->offset;
  int8_t ap[TK * TM], bp[TK * TN];
  int32_t partial[TM * TN];
  for (unsigned k0 = 0; k0 < 32; k0 += TK) {
    for (unsigned k = 0; k < TK; ++k) {
      for (unsigned r = 0; r < TM; ++r)
        ap[k * TM + r] = a[r * 32 + k0 + k];
      for (unsigned col = 0; col < TN; ++col)
        bp[k * TN + col] = b[(k0 + k) * TN + col];
    }
    if (zvt_tile(ap, bp, partial))
      __builtin_trap();
    for (unsigned i = 0; i < TM * TN; ++i)
      c[i] += (uint32_t)partial[i];
  }
}

#ifdef CORAL_STANDALONE_FIXTURE
/* 仅在独立测试夹具（examples/ch07/run.py）下定义 kernel_entry；
 * 放进 triton-coral 的 _RUNTIME_EXTRA_SRCS 时不要定义该宏，
 * 以免与 entry.c 冲突（_mlir_ciface_coral_zvt_accumulate_i8 始终导出）。 */
void kernel_entry(const void *frame) {
  const NcKernelArgsV3 *args = frame;
  if (args->abi != 3 || args->size != sizeof(*args) ||
      args->binding_count != 3 || args->scalar_count != 6)
    return;
  const uint32_t *s = args->scalars;
  if (multiply_program((const int8_t *)(uintptr_t)args->bindings[0],
                       (const int8_t *)(uintptr_t)args->bindings[1],
                       (uint32_t *)(uintptr_t)args->bindings[2],
                       s[0], s[1], s[2], s[3], s[4], s[5],
                       args->program_id[0], args->program_id[1], zvt_tile))
    return;
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
#endif
#endif
```

---


## 锁定 `llvm-zvt` 实测：完整 Zvt 汇编微内核与 `libtriton.so` 降级（`compiler-1 @ 68e6bb7ba2`）

> 零基础同学请先阅读 [7.0 节：从零理解 Zvt 矩阵扩展（最基础入门）](00-zvt-basics.md) 了解 `mt0`、K-major 打包与 `mstatus` 三级开关。

- **真实扩展标志**（`llvm-zvt` 已验证）：
  ```text
  -march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm
  ```
- **已落地源码**（与远程 `compiler-1` `tutorial-verify @ 68e6bb7ba2` 逐字节同步）：
  - [coral_zvt.S](../../examples/ch07/coral_zvt.S)：`coral_zvt_tile_i8_16x16x4`（`vtmms.tvv`）与 `coral_zvt_tile_f32_16x16x4`（`vtfmm.tvv`），不导出 `kernel_entry`。
  - [coral_zvt_host.c](../../examples/ch07/coral_zvt_host.c)：K-major `4×16` 打包包装（含 `-DCORAL_ZVT_HOST_REF` 纯 C 主机校验，实测 `i8(16×32×16)` 与 `f32(16×16×16)` **`diff=0`**）。
  - [LowerCoralTile.cpp](../../examples/ch07/LowerCoralTile.cpp)：新增 `createLinalgToCoralTilePass()` 与 `createCoralTileToDeviceCallPass()` 并已绑定到 `triton._C.libtriton.coral.passes`。
  - [test_zvt_codegen_e2e.py](../../examples/ch07/test_zvt_codegen_e2e.py)：**3/3 PASS**——链接出真实 **`10,600 B` RV32+Zvt ELF**，反汇编验证全部 7 条核心 Zvt 指令编码（`8262f057 msetmtype t0, t1`、`84037057 msettn zero, t1`、`43e06057 vtzero mt0`、`f28800f7 vtmms.tvv mt0, v8, v16`、`f2881077 vtfmm.tvv mt0, v8, v16`、`43f3e257 vtmv.v.t v4, t2`、`43c06057 vtdiscard`），并验证 `libtriton.so` 将 `coral.tile_mma` 降级为 `call @coral_zvt_accumulate_i8`。

## 导航

- 上一节：[7.2 节：实现 `coral` 目标计算方言与可验证的 `coral.tile_mma`](02-tile-representation.md)
- 下一节：[7.4 节：验收 core0 矩阵、尾块与指令状态](04-single-core-matrix.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

## 已串联进默认编译器管线（`CORAL_ENABLE_ZVT=1`，`a340cda660`）

Zvt Pass 与运行时已正式接入 `triton_coral.cc` 与 `backend/compiler.py`（默认保持关闭，确保不解码 Zvt 的 `coral-rvv-sim` 回归 100% 绿灯）：

1. **`triton_coral.cc`**：`add_coral_structured_pipeline(..., enable_zvt=False)` 在 `addCoralBufferize(pm)` 之后、`addCoralStandardLLVM(pm)` 之前串入 `createLinalgToCoralTilePass()` → `createCoralTileToDeviceCallPass()`。
2. **`backend/compiler.py`**：新增 `CoralOptions.enable_zvt` / `CORAL_ENABLE_ZVT=1`：
   - `make_llir()`：在 `structured` 路径传 `enable_zvt=True`，在 `direct` 路径前置执行 `add_coral_linalg_to_tile` → `add_coral_tile_to_device_call`；
   - `make_elf()`：切换至 `_CORAL_ZVT_FLAGS`（`-march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm`），自动编译并链接 `coral_zvt.S` 与 `coral_zvt_host.c`；
   - `hash()`：纳入 `CORAL_ENABLE_ZVT` 与 `_ZVT_RUNTIME_SRCS`，确保切换开关立即失效缓存。
3. **诚实说明（仍待补的一步）**：
   - `L07/test_zvt_codegen_e2e.py` 已升级为 **5/5 PASS**（新增 `linalg.matmul(16x32xi8, 32x16xi8) → coral.tile_mma → call @coral_zvt_accumulate_i8` 与 `CoralBackend CORAL_ENABLE_ZVT=1` 端到端出 `6,160 B` ELF）；
   - 当前 `addCoralStandardLLVM` 尚未开启 `useBarePtrCallConv = true`，因此真实 `linalg.matmul` 调用 `coral_zvt_accumulate_i8(const int8_t*, const int8_t*, int32_t*)` 前仍需补 bare-ptr 桥接；且在线 RTL 执行需构建带 `--vme`/`-DZVT_ON` 的 `smoke_die_vme` 仿真器。
