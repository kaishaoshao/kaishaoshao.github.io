# 6.2 节：实现 sum/max、并列 argmax 与整数扫描

## 1. 这节课做什么

`S5-02` 从真实 Triton 源码识别 `tt.reduce` 的 combine region 和 `tt.scan` 的 axis。先接连续一维 i32。输入是逻辑 block 的有效区间，长度由运行时 `N` 决定。

## 2. 实现规则与源码

[collectives.c](../../examples/ch06/collectives.c) 提供能单独交叉编译的 RVV 内核。把已有的 shape、stride、mask 合法化放在调用它之前。正式 lowering 可以把同样的算法表达成 Vector IR，再降到 RISC-V intrinsic。

| 操作 | 本课实现 |
| --- | --- |
| sum | 初值为 0。每轮按实际 `vl` 取数，`vredsum.vs` 的 lane 0 作为下一轮种子。 |
| signed max | 初值为 `INT32_MIN`，使用 `vredmax.vs`。比较保持有符号语义。 |
| argmax | 找到最大值后，从输入首元素寻找第一次匹配。覆盖并列最大值以及唯一输入等于 `INT32_MIN`。 |
| inclusive scan | 每段用 `vslideup` 和加法计算前缀，叠加上一段末值，再用本段最后一个有效 lane 更新 carry。 |

累加使用 i32 位模式；每轮的输入指针、输出指针和余量同步更新。G5 首批用例只处理连续有效区。一般 mask 带空洞时仍要保留逐 lane 谓词，并明确 masked load 的 `other` 如何参与归约。

### 主线 MLIR 降级路由：何时走标准 Vector IR，何时走 RVV 叶函数？

从第 5 章的结构化主线出发，`tt.reduce` 与 `tt.scan` 并不是直接跳过 MLIR 跳进 C 代码，而是按算子语义分两条清晰路径收敛到同一套 RVV 指令：

| Triton 算子 | 推荐主线 MLIR 路径 | 最终 RVV 指令 / 备选叶函数 |
| --- | --- | --- |
| `tl.sum` / `tl.max` / `tl.min`（标准二元结合归约） | `tt.reduce` → `linalg.reduce` → [6.1 节 `RVVVectorizePipeline.cpp`](../../examples/ch06/RVVVectorizePipeline.cpp)（`vector.multi_reduction` → `llvm.vector.reduce.{add,smax,fmax}`） | LLVM RVV 后端直接生成 `vredsum.vs` / `vredmax.vs` / `vfredmax.vs`；也可在固定连续 `i32` 场景下路由到 `collectives.c` 校验基线 |
| `tl.argmax` / `tl.argmin`（双返回：值 + 最左索引并列规则） | `tt.reduce` 含 `(val, idx)` 双路状态，标准 `llvm.vector.reduce` 无法直接表达“并列取最左索引” | 优先走 RVV 两遍叶函数（`vredmax.vs` 求极值 + `vmseq.vx` + `vfirst.m` 定位最左匹配），或降成带条件更新的 `scf.for` |
| `tl.cumsum` / `tl.cumprod`（前缀扫描） | MLIR `vector` 方言无通用 `vector.scan` 直出 RVV `vslideup` | 在 `TritonToLinalg` / `LowerCollectives` 中校验轴与连续性后，发射对 RVV 叶函数（Hillis-Steele `vslideup.vx` + 跨段 `vslidedown.vx` carry 传递）的调用 |

下面给出配套的 `collectives.c` 归约和扫描实现。将完整文件作为 RV32 设备叶函数交叉编译时，需要 ch04 的 `task_abi.h`。正式转换需要先从 `tt.reduce/tt.scan` 验证 combine、axis 和有效长度，才能用对应的设备入口。

```c
static int32_t reduce(const int32_t *x, uint32_t n, int maximum) {
  int32_t acc = maximum ? INT32_MIN : 0;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    // Re-seed lane zero from the previous chunk. Only actual VL lanes read memory.
    vint32m1_t reduced = maximum
        ? __riscv_vredmax_vs_i32m1_i32m1(data, seed, vl)
        : __riscv_vredsum_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

static void scan(const uint32_t *x, uint32_t *y, uint32_t n) {
  uint32_t carry = 0;
  for (size_t vl; n != 0; x += vl, y += vl, n -= vl) {
    vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t value = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);
    for (size_t shift = 1; shift < vl; shift *= 2) {
      // The low lanes retain zeros from the destination operand of slideup.
      vuint32m1_t shifted = __riscv_vslideup_vx_u32m1(zero, value, shift, vl);
      value = __riscv_vadd_vv_u32m1(value, shifted, vl);
    }
    value = __riscv_vadd_vx_u32m1(value, carry, vl);
    __riscv_vse32_v_u32m1(y, value, vl);
    vuint32m1_t last = __riscv_vslidedown_vx_u32m1(value, vl - 1, vl);
    carry = __riscv_vmv_x_s_u32m1_u32(last);
  }
}
```

其中 `vl` 是当前真实取数长度。归约取 lane 0 作为下一个分段的初值，scan 则取最后一个有效 lane 作为 carry。需要说明三点参考原型边界：

1. `collectives.c` 是直接用 Clang 交叉编译的独立 C/RVV 参考实现，用于核对不同 VLEN 下的指令与数值，并非由 `tt.reduce`/`tt.scan` 正式降级生成。
2. 本例覆盖连续无空洞区间（调用前要求 `n >= 1` 的 argmax 输入非空）；带空洞的逐 lane 掩码归约须按 [6.1 节](01-vlen-vectorization.md) 在 Vector/RVV lowering 中保留 `v0` 掩码与 `other` 语义。
3. `collectives.c` 中 `argmax` 的第二遍最左匹配为了直观写成了标量循环（`while (i < n && x[i] != maximum) ++i;`）；正式 RVV lowering 可进一步替换为 `vmseq.vx` 配合 `vfirst.m`。

将 [collectives.c](../../examples/ch06/collectives.c) 复制到 `third_party/coral/backend/runtime/` 并在 [6.1 节](01-vlen-vectorization.md#2-升级-third_partycoralbackendcompilerpyrvv-编译参数与叶函数静态链接钩子) 的 `_RUNTIME_EXTRA_SRCS` 中启用 `"collectives.c"`，即可让 `make_elf()` 自动把它编译并静态链接进设备 ELF。下一节的 runner 用两个 VLEN 跑同一份 ELF。

## 3. 验证

直接运行 [6.3 的命令](03-rvv-instructions.md#2-编译运行并检查指令)：

```bash
qemu_rvv="${qemu_rvv:-qemu-riscv32}"
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/ch06/run.py" \
  --sdk "$CORAL_LLVM_ROOT" --out "$CORAL_TEST_OUT/ch06" --qemu "$qemu_rvv"
```

若已安装支持 RVV 1.0 的 QEMU 7.2+，预期输出 `PASS ch06: 22 RV32/QEMU checks, VLEN 128 and 256`；若仅使用本机 Coral 单核 RTL（`coral-rvv-sim`，原生支持 RVV 1.0 `VLEN=128`），优先运行 [6.3 节的 `check_rvv_codegen.py`](03-rvv-instructions.md#c-无需-rvv-qemu-的独立编码与-c-编译自检推荐) 验证 RVV 1.0 编码与 `RVVVectorizePipeline.cpp` 编译。覆盖 `N=1/3/37/1000` 的 sum/max、两个 argmax 边界和 37 个前缀结果。`rvv.dis` 保存归约和扫描指令，`ttir/` 供核对 combine 与 axis。

## 完整的单核 RVV 叶函数

这是 6.3 runner 实际编译的完整文件。把它放进设备 runtime 时，先检查输入是连续 i32、有效长度已裁剪，并记录对应 Triton combine 区域和 axis。6.3 用多种 VLEN 检查这份实现。正式 lowering 需要从真实 TTIR 检查这些前置条件，再生成匹配的设备调用。

### `collectives.c`

```c
#include <limits.h>
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

static int32_t reduce(const int32_t *x, uint32_t n, int maximum) {
  int32_t acc = maximum ? INT32_MIN : 0;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    // Re-seed lane zero from the previous chunk. Only actual VL lanes read memory.
    vint32m1_t reduced = maximum
        ? __riscv_vredmax_vs_i32m1_i32m1(data, seed, vl)
        : __riscv_vredsum_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

static void scan(const uint32_t *x, uint32_t *y, uint32_t n) {
  uint32_t carry = 0;
  for (size_t vl; n != 0; x += vl, y += vl, n -= vl) {
    vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t value = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);
    for (size_t shift = 1; shift < vl; shift *= 2) {
      // The low lanes retain zeros from the destination operand of slideup.
      vuint32m1_t shifted = __riscv_vslideup_vx_u32m1(zero, value, shift, vl);
      value = __riscv_vadd_vv_u32m1(value, shifted, vl);
    }
    value = __riscv_vadd_vx_u32m1(value, carry, vl);
    __riscv_vse32_v_u32m1(y, value, vl);
    vuint32m1_t last = __riscv_vslidedown_vx_u32m1(value, vl - 1, vl);
    carry = __riscv_vmv_x_s_u32m1_u32(last);
  }
}

void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  if (args->abi != 2 || args->size != sizeof(*args))
    return;
  const int32_t *x = (const int32_t *)(uintptr_t)args->bindings[0];
  int32_t *y = (int32_t *)(uintptr_t)args->bindings[1];
  uint32_t n = args->scalars[0];
  switch (args->scalars[1]) {
    case 0: *y = reduce(x, n, 0); break;
    case 1: *y = reduce(x, n, 1); break;
    case 2: {
      int32_t maximum = reduce(x, n, 1);
      uint32_t i = 0;
      // Leftmost tie: this pass terminates as soon as the first maximum is found.
      while (i < n && x[i] != maximum)
        ++i;
      *y = (int32_t)i;
      break;
    }
    case 3: scan((const uint32_t *)x, (uint32_t *)y, n); break;
    default: return;
  }
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
```
