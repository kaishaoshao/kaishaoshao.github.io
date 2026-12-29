# 10.1 节：定义存储区域、权限、owner 及容量

## 1. 这节课做什么
- **功能目标**：定义存储区域、权限、owner 及容量。
- **支持语法**：`HBF, 3D DRAM, SRAM, DTCM 存储建模`
- **涉及方言**：coral_mem 资源模型
- **所属章节**：第 10 章（CLI 门禁参数：`--stage S7`）
- **实现注意**：HBF 对计算平面只读，3D DRAM 承担存储，DTCM 归对应核。地址窗口与物理容量分别记录。

先通过 [ch08 单核语法验收](../ch08-single-core-coverage/02-single-core-acceptance.md)。ch10 的执行只使用 core0。后续四核路径见 [12.1](../ch12-multicore-memory/01-multicore-recovery.md)。

## 2. 核心代码实现
已有 RTL 在 `coralnpu@f9ab975c`。地址许可由 `Storage.scala::StorageMap` 和 `TieredMemoryFabric` 实现，CPU 配置常量与设备入口在 `firmware/platform.h`。下面是当前实现使用的系统地址窗口。[存储 RTL](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/Storage.scala) · [固件地址定义](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/platform.h)

| 区域 | 地址 | 已有行为 |
| --- | --- | --- |
| 共享 SRAM | `[0x20000000, 0x20004000)` | CPU、核簇和 DMA 共享，末 16B 保留给日志。 |
| 核 `i` ITCM/DTCM | `0x40000000 + i * 0x100000` 下的 `+0x00000` 与 `+0x10000` | 8 KiB ITCM、32 KiB DTCM，owner 是核 `i`。 |
| 3D DRAM | `[0x60000000, 0x70000000)` | 256 MiB 读写地址窗口，承担数据存储。 |
| HBF | `[0x80000000, 0xc0000000)` | 1 GiB 地址窗口，计算平面只读，DMA 目的端会拒绝。 |

> **与第 2–4 章核内地址视图的对照**：
> - 在 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 与 [4.1 节](../ch04-jit-runtime/01-driver-dispatch.md) 中，单核代码内部看到的私有地址是 **核内局部地址**（ITCM `0x00000000`、DTCM ABI 帧 `0x00010000`、数据段 `0x00010100`），共享区为 `0x20000000`。
> - 从本章起，设备适配器和 DMA 引擎使用 **系统总线窗口地址**（例如 core0 DTCM 总线窗口 `0x40010000` 对应核内 `0x00010000`）；计算核 ELF 本身仍沿用第 2–8 章的核内局部链接脚本，不需要重改 `link.ld`！

## 3. 解释说明与注释

[plan.py](../../examples/ch10/plan.py) 将这些边界变成可执行的 preflight。DTCM 在控制/DMA 侧使用 core0 的总线窗口，设备指针使用核内局部地址。资源判断先扣除参数和栈，再检查访问区间、owner、方向和 4B 对齐。
这两个外存窗口由 RTL 分流。Verilator 使用 `storage_model.h` 的稀疏功能模型响应访问。地址窗口、物理容量和测量带宽是三个独立参数。本分支的 3D DRAM 只存储，算术在 Coral RVV/Zvt 核执行。Triton 的 region/owner 表示需要按这个契约建模。[原型设计与边界](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/docs/hbf_3ddram.md)

在 [plan.py](../../examples/ch10/plan.py) 中，调用方先为每个源/目标创建 `Span`，再执行以下检查。`high` 是窗口的排他上界，用 `high-size` 直接检验最后一个可用起点。

```python
@dataclass(frozen=True)
class Span:
    region: str
    address: int
    size: int
    owner: int | None = None

    def check(self, write=False):
        if self.region == "dtcm" and self.owner != 0:
            raise ValueError("NC_OWNER")
        low, high = WINDOWS[self.region]
        if self.size <= 0 or not low <= self.address <= high - self.size:
            raise ValueError("NC_REGION_RANGE")
        if write and self.region == "hbf":
            raise ValueError("NC_READ_ONLY")
        if (self.address | self.size) & 3:
            raise ValueError("NC_DMA_ALIGNMENT")
```

### 编译期表示：`coral_mem` 方言如何把存储契约写进 IR

为了让编译器在生成 DMA 计划之前就能静态捕获非法区域/方向/owner 错误，[examples/ch10/CoralMem.td](../../examples/ch10/CoralMem.td) 定义了显式数据搬运操作 `coral_mem.copy`（依赖 `coral_rt.event` 事件类型，可在第 11 章直接复用于多核控制面）：

```tablegen
def CoralMem_CopyOp : Op<CoralMem_Dialect, "copy"> {
  let arguments = (ins I32:$source, I32:$target, I32Attr:$bytes,
                       StrAttr:$from_region, StrAttr:$to_region,
                       OptionalAttr<I32Attr>:$owner,
                       Variadic<CoralRT_Event>:$dependencies);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}
```

`CoralMem_CopyOp::verify()`（见 [CoralMem.cpp](../../examples/ch10/CoralMem.cpp)）在 MLIR 验证阶段就强制执行与上面 `Span.check()` 完全一致的 4 条硬件铁律：
1. `bytes > 0` 且 `bytes % 4 == 0`（4 字节 DMA 对齐）；
2. `to_region != "hbf"`（HBF 对计算平面只读）；
3. 源/目标涉及 `"dtcm"` 时必须提供合法 `owner`（本章限定 `owner == 0`）；
4. 仅允许合法区域名（`hbf`、`dram`、`sram`、`dtcm`），提前拦截拼写或越权搬运。

### 完整源码：`CoralMem.td`、`CoralMem.h`、`CoralMem.cpp` 与 `boot_checks.h`

```tablegen
// examples/ch10/CoralMem.td
#ifndef CORAL_MEM_TD
#define CORAL_MEM_TD
include "CoralRT.td"

def CoralMem_Dialect : Dialect {
  let name = "coral_mem";
  let cppNamespace = "::mlir::coral::mem";
  let dependentDialects = ["::mlir::coral::rt::CoralRTDialect"];
}

def CoralMem_CopyOp : Op<CoralMem_Dialect, "copy"> {
  let arguments = (ins I32:$source, I32:$target, I32Attr:$bytes,
                       StrAttr:$from_region, StrAttr:$to_region,
                       OptionalAttr<I32Attr>:$owner, Variadic<CoralRT_Event>:$dependencies);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}
#endif
```

```cpp
// examples/ch10/CoralMem.h
#ifndef CORAL_MEM_H
#define CORAL_MEM_H
#include "CoralRT.h"
#include "CoralMemDialect.h.inc"
#define GET_OP_CLASSES
#include "CoralMemOps.h.inc"
#endif
```

```cpp
// examples/ch10/CoralMem.cpp
#include "CoralMem.h"
#include "mlir/IR/Matchers.h"

#include "CoralMemDialect.cpp.inc"
#define GET_OP_CLASSES
#include "CoralMemOps.cpp.inc"

using namespace mlir;
using namespace mlir::coral::mem;

void CoralMemDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "CoralMemOps.cpp.inc"
      >();
}

LogicalResult CopyOp::verify() {
  StringRef from = getFromRegion(), to = getToRegion();
  if (!((from == "hbf" && to == "dram") ||
        (from == "dram" && to == "dtcm") ||
        (from == "dtcm" && to == "dram")))
    return emitOpError("requires an HBF-to-DRAM or DRAM/DTCM route");
  int64_t bytes = getBytesAttr().getInt();
  if (bytes <= 0 || bytes % 4)
    return emitOpError("requires a nonzero four-byte-aligned span");
  bool privateSide = from == "dtcm" || to == "dtcm";
  auto owner = getOwner();
  if (privateSide != owner.has_value() || (owner && *owner > 3))
    return emitOpError("requires a valid owner exactly when using DTCM");
  auto deps = getDependencies();
  if (deps.size() > 2 || (deps.size() == 2 && deps[0] == deps[1]))
    return emitOpError("requires at most two distinct predecessor events");
  for (Value address : {getSource(), getTarget()}) {
    IntegerAttr constant;
    if (matchPattern(address, m_Constant(&constant)) && constant.getInt() % 4)
      return emitOpError("requires four-byte-aligned addresses");
  }
  return success();
}
```

```c
// examples/ch10/boot_checks.h
/* Included after the plan, kernel image and independent expected output. */
void control_main(void) {
  const uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  const uint32_t output = 0x60020000u;
  const uint32_t guard = 0x5aa55aa5u;
  if (read32(SYSTEM_BASE + SYS_ID) != 0x434f5241u)
    die_finish(DIE_BAD_CONFIG);
  write32(csr, 3);
  for (unsigned i = 0; i < sizeof(kernel_segments) / sizeof(kernel_segments[0]); ++i) {
    const Segment *segment = &kernel_segments[i];
    for (unsigned j = 0; j < segment->words; ++j) {
      uint32_t addr = coral_address(0, segment->addr + 4u*j);
      write32(addr, segment->data[j]);
      if (read32(addr) != segment->data[j])
        die_finish(DIE_BAD_RESULT);
    }
  }
  write32(output - 4u, guard);
  write32(output + 4u * COUNT, guard);
  for (unsigned i = 0; i < COUNT; ++i)
    write32(output + 4u*i, 0xdeadbeefu);
  uint32_t before = read32(SYSTEM_BASE + SYS_LAUNCHES);
  uint32_t error = run_generated_plan(ENTRY);
  if (error)
    die_finish(error);
  if (read32(SYSTEM_BASE + SYS_LAUNCHES) - before != GRID ||
      read32(output - 4u) != guard || read32(output + 4u * COUNT) != guard)
    die_finish(DIE_BAD_RESULT);
  for (unsigned i = 0; i < COUNT; ++i)
    if (read32(output + 4u*i) != expected_output[i])
      die_finish(DIE_BAD_RESULT);
  die_finish(DIE_PASS);
}
```

## 4. 测试与验证代码
使用固定 SDK 构建并运行现有模型。下列命令复跑该仓库的功能验证。

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
cd "$workspace/coralnpu"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
export PATH="$sdk/bin:$PATH"
python3 experiments/multicore/tools/ncoral.py storage --build --test \
  --clang "$sdk/bin/clang" --lld "$sdk/bin/ld.lld" --jobs 12
```

2026-11-20 使用匹配历史 SHA256 的仿真器复跑 `smoke_storage_fabric`，25 项通过。2026-11-17 的整机报告还记录了 10 项 HBF/DRAM top 和 9 项旧 SRAM top 兼容用例通过。[版本化报告](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/docs/hbf_3ddram_validation.json)

## 5. 在你的 `triton-coral` 仓库中注册 `CoralMem` 方言与区域模型

进入第二阶段（片外多级存储）时，`examples/ch10/`（如 [CoralMem.td](../../examples/ch10/CoralMem.td)） 已经给出了完整可编译的 `coral_mem` 方言源码，复制到 `triton-coral` 的映射路径如下：

| 教程参考文件 | `triton-coral` 目标路径 | 作用 |
| --- | --- | --- |
| `examples/ch10/CoralMem.td` / `CoralMem.h` | `third_party/coral/include/Dialect/CoralMem/` | 定义 `coral_mem.copy`（显式源/目标区域、owner、字节长度与输入/输出 `coral_rt.event` 依赖） |
| `examples/ch10/CoralMem.cpp` | `third_party/coral/lib/Dialect/CoralMem/` | 方言注册与 `verify()` 静态合法性校验（拒绝写 HBF、拒绝非 4B 对齐） |
| `examples/ch10/EmitTieredDmaPlan.cpp` | `third_party/coral/lib/Conversion/TieredDma/`（实验建议路径，尚未合入主线） | 把逻辑 tile 计划发射为 `coral_mem.copy` + `coral_rt.event` IR |
| `examples/ch10/plan.py` / `model.py` | `third_party/coral/backend/multicore/` | 宿主 preflight 区间校验器与差分故障模型 |

### 一键宿主验证（无需 Verilator 与 `triton-coral` 编译状态）

直接运行 [examples/ch10/check_dma_model.py](../../examples/ch10/check_dma_model.py)，验证 257 元素（17 tile × 4 步 = 68 任务、4B 尾块）、二维 strided `row_spans`、中途故障 `NC_DMA_ERROR`、旧句柄 `NC_STALE` 与复位恢复：

```bash
python3 -B docs/codex/triton-coral/examples/ch10/check_dma_model.py
```

实测预期输出：

```text
PASS ch10 DMA model: 68 tasks (257 elems, 4B tail), 2D strided row_spans, partial-fault NC_DMA_ERROR, NC_STALE & reset recovery
```

下一节根据 mask 与 stride 推导合法 tile 和 DMA 段：[10.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](02-tile-dma-range.md)。

### `CoralMem.td` TableGen 与静态库编译约束

```cmake
set(LLVM_TARGET_DEFINITIONS CoralMem.td)
mlir_tablegen(CoralMemDialect.h.inc -gen-dialect-decls -dialect=coral_mem)
mlir_tablegen(CoralMemDialect.cpp.inc -gen-dialect-defs -dialect=coral_mem)
mlir_tablegen(CoralMemOps.h.inc -gen-op-decls -dialect=coral_mem)
mlir_tablegen(CoralMemOps.cpp.inc -gen-op-defs -dialect=coral_mem)
add_public_tablegen_target(CoralMemIncGen)

# 静态库接入 LLVM 24 libtriton.so 时必加 -fno-rtti -fno-exceptions
target_compile_options(CoralMemDialect PRIVATE -fno-rtti -fno-exceptions)
```

### 完整头文件 `boot_checks.h`

对应 [examples/ch10/boot_checks.h](../../examples/ch10/boot_checks.h)（控制核启动段校验与哨兵保护）：

```c
/* Included after the plan, kernel image and independent expected output. */
void control_main(void) {
  const uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  const uint32_t output = 0x60020000u;
  const uint32_t guard = 0x5aa55aa5u;
  if (read32(SYSTEM_BASE + SYS_ID) != 0x434f5241u)
    die_finish(DIE_BAD_CONFIG);
  write32(csr, 3);
  for (unsigned i = 0; i < sizeof(kernel_segments) / sizeof(kernel_segments[0]); ++i) {
    const Segment *segment = &kernel_segments[i];
    for (unsigned j = 0; j < segment->words; ++j) {
      uint32_t addr = coral_address(0, segment->addr + 4u*j);
      write32(addr, segment->data[j]);
      if (read32(addr) != segment->data[j])
        die_finish(DIE_BAD_RESULT);
    }
  }
  write32(output - 4u, guard);
  write32(output + 4u * COUNT, guard);
  for (unsigned i = 0; i < COUNT; ++i)
    write32(output + 4u*i, 0xdeadbeefu);
  uint32_t before = read32(SYSTEM_BASE + SYS_LAUNCHES);
  uint32_t error = run_generated_plan(ENTRY);
  if (error)
    die_finish(error);
  if (read32(SYSTEM_BASE + SYS_LAUNCHES) - before != GRID ||
      read32(output - 4u) != guard || read32(output + 4u * COUNT) != guard)
    die_finish(DIE_BAD_RESULT);
  for (unsigned i = 0; i < COUNT; ++i)
    if (read32(output + 4u*i) != expected_output[i])
      die_finish(DIE_BAD_RESULT);
  die_finish(DIE_PASS);
}
```

---

## 导航

- 下一节：[10.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](02-tile-dma-range.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
