# 11.2 节：建立可解释的单缓冲性能基线

## 1. 这节课做什么
- **功能目标**：建立可解释的单缓冲性能基线。
- **支持语法**：`性能剖析与分项耗时模型`
- **涉及方言**：耗时基线评估
- **任务标记**：`S9-01`（历史保留任务 ID，归属阶段 `S10`：第 11 章 多核分层与执行优化）
- **实现注意**：模型周期和宿主耗时分开。预热策略、配置和输入应可复现。

## 2. 核心代码实现
现有 `device/profile.h` 定义 32 字节性能记录，kernel 实际读取设备 CSR。算子产物与运行报告由 `tools/die/operators.py` 管理。[设备采样](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/device/profile.h) · [报告实现](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/tools/die/operators.py)

```c
static inline CoralCounterSample coral_counter_sample(void) {
  CoralCounterSample sample;
  __asm__ volatile("csrr %0, mcycle\n\tcsrr %1, minstret"
                   : "=r"(sample.cycle), "=r"(sample.instret) :: "memory");
  return sample;
}
```

## 3. 解释说明与注释
`device/add.c` 和 `device/complex.c` 在源码划定的采样区间读两次计数。共享记录先写各字段，经 fence 后发布 `PROFILE_MAGIC`。宿主报告区分每核 `minstret` 差值、全局 START/END 周期跨度、RTL 派发次数和宿主仿真耗时。多核并行时全局算子跨度不能用各核周期求和。

## 4. 测试与验证代码
用已构建的控制固件与仿真器运行一个算子。在 Zvt/存储分支切换镜像时先确认固件与仿真器配置兼容。

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
cd "$workspace/coralnpu"
python3 experiments/multicore/tools/ncoral.py op list
python3 experiments/multicore/tools/ncoral.py op run gemm --rows 7
```

已有记录覆盖 23 项 RVV RTL 用例和 5 项报告校验，ADD 从 1 到 128 元素的总退休指令由 41 增至 416。命令输出的 `profile.json` 记录数值检查、实际计数和镜像版本。这份基线对应已有 C/RVV 算子。[指标口径](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/docs/operator_profiling.md) · [验证结果](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/docs/profiling_verification.md)

## 5. 记录对照运行

[同一构建脚本](../../examples/ch11/check_firmware.py) 生成 `controller-1.elf` 与 `controller-2.elf`。两者共享 `tile-add.elf` 和同一份输入，以 `CORAL_LANES` 区分。宿主回调的 `overlap` 计数只验证资源允许重叠。设备对照时用同一仿真器和时钟，分别保存开始和结束周期及读回状态。实际重叠用两个设备执行区间的交集验证。

## 6. 进阶优化：入口层内联与 IR 级包装（ThinLTO 与 CoralKernelEntryPass）

在 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 到第 8 章期间，我们一直采用 `backend/entry_codegen.py` 动态生成 C 入口 `entry.c`，原因是这期间 ABI 经历了 v2 → v3 → v4 以及 MemRef 描述符的连续演进，直接 `#include "task_abi.h"` 配合 `_Static_assert` 的改造成本最低、排错最快。

当第 8 章单核 ABI 全部定型并建立起本节的 `mcycle` / `minstret` 与 `.text` 字节数基线后，如果遇到 **8 KiB ITCM 吃紧**（例如 Softmax / LayerNorm 差几十到一两百字节装不进 ITCM）或 **JIT 编译耗时敏感**，可以按两个台阶对入口包装层做进阶优化：

### 台阶 1：零代码改动的 ThinLTO 过渡（立得内联收益）

只需在 `backend/compiler.py` 的 `make_elf()` 中给 `kernel.ll` 和 `entry.c` 的编译命令同时加上 `-flto=thin`（并将 `ld.lld` 的 `--lto-O2` 打开）：

```python
# 仅在 make_elf() 编译 kernel.ll 与 entry.c 时启用 ThinLTO：
run(clang, *target, _aot_opt(), "-flto=thin", "-c", str(llir), "-o", str(kernel_o))
run(clang, *target, "-O2", "-flto=thin", "-ffreestanding", "-fno-stack-protector",
    "-I", str(_RUNTIME), "-c", str(entry_src), "-o", str(entry_o))
# ld.lld 会在链接期自动将 Triton kernel 内联进 kernel_entry，消掉一层 call/ret 栈帧。
```

- **收益**：无需重写 C++ Pass，继续保留 `task_abi.h` 编译期静态断言；链接期直接跨模块内联，减少栈帧压栈/出栈指令与寄存器搬运。
- **适用场景**：已经满足性能目标，只希望压缩 ITCM 体积与函数调用开销。

### 台阶 2：成熟编译器终极标准——IR 级 `CoralKernelEntryPass`（零 `entry.c`）

如果希望同时**彻底去掉临时 `entry.c` 和第二次 `clang` 进程调用**（降低 JIT 编译延迟），可在 `make_llir()` 末尾（LLVM Dialect / LLVM IR 层）新增一个 `CoralKernelEntryPass`：

1. **内部化原函数**：将原 Triton kernel（如 `@vector_add`）的 linkage 从 `External` 改为 `Internal`，并加上 `alwaysinline` 或交给 `opt -O2/-Os` 内联。
2. **直接在 IR 生成 `@kernel_entry(ptr %args)`**：
   - 校验 `%args->abi` 与 `%args->size`（按当前 ABI v2/v3/v4 常量偏移做 `getelementptr` + `load` + `icmp`）；
   - 按形参顺序从 `bindings[]` / `scalars[]` 解包（Ch05 路线则直接在 IR 中拼装 MemRef 描述符）；
   - `call` 内部 kernel；
   - 发射 `fence seq_cst`（RV32 下对应 `fence rw, rw`）并向 `*(volatile uint32_t *)args->done` 写入 `1`。
3. **验证与基线对照**：
   - 用 `llvm-size` 对比优化前后的 `.text` 字节数（确认相对 8 KiB ITCM 的余量提升）；
   - 用本节的 `mcycle` / `minstret` 计数器验证启动与返回指令数下降；
   - 增加自动化测试把 `task_abi.h` 的 `offsetof` 校验与 C++ Pass 中的字节偏移常量锁定一致，防止 ABI 漂移。

> **为什么不在第 2 章一开始就写 `CoralKernelEntryPass`？** 入口包装属于边界胶水而非核心算法：在 ABI 仍在演化时手写 IR 构造会放大维护成本；等到第 8 章 ABI 定型后，再在本节结合真实 `mcycle`/`minstret` 与 ITCM 数据做“先测量、后优化”才是标准的编译器工程节奏。

下一节引入跨核双缓冲并证明搬运与计算重叠：[11.3 节：证明跨核搬运和计算有实际重叠](03-double-buffering-overlap.md)。
