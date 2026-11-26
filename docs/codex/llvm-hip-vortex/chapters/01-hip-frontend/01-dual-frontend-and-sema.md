# L01.1 双端编译模型、宏属性 AST 与 Sema 双向诊断

单源 HIP（`.hip`）和普通 C++ 最本质的区别是：**Driver 会把同一个源文件送进前端两次**——一次以宿主 triple（x86_64，无 `-fcuda-is-device`）解析，一次以设备 triple（`riscv64-unknown-elf`，带 `-fcuda-is-device`）解析。这一节把预处理、AST 属性与 Sema 双向调用检查三层拆开核对。

## 一、三层链路：宏 → Attribute → `SemaCUDA`

HIP 限定符不是 C++ 关键字，而是头文件里的属性宏：

```text
#define __global__ __attribute__((global))  ──→ AST: CUDAGlobalAttr
#define __device__ __attribute__((device))  ──→ AST: CUDADeviceAttr
#define __host__   __attribute__((host))    ──→ AST: CUDAHostAttr
```

**`CUDA*` 前缀不代表选了 NVIDIA 设备**：Clang 在 `SemaCUDA.cpp` 与 `AST/Attrs.td` 中用同一套属性类同时服务 CUDA 与 HIP。

与 [`examples/l01/attributes.hip`](../../examples/l01/attributes.hip) 逐字一致的最小观察夹具（必须包含普通函数 `plain_host`、`__device__` 辅助函数 `twice`、`__global__` 核函数 `store42` 三类，才能验证属性的特异性）：

```cpp
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))

int plain_host(int v) {
  return v + 1;
}

__device__ int twice(int v) {
  return v * 2;
}

__global__ void store42(int* out) {
  *out = 42;
}
```

## 二、预处理与 AST 观察

```bash
# 1. 预处理：确认宏未被定义成空
"$HIP_TUTORIAL_CLANG" -x hip --offload-host-only -nogpuinc -nogpulib \
  -E -P "$VORTEX_DOCS_ROOT/examples/l01/attributes.hip" > attributes.ii
rg '__attribute__' attributes.ii

# 2. AST dump：核对三类函数的属性归属
"$HIP_TUTORIAL_CLANG" -x hip --offload-host-only -nogpuinc -nogpulib \
  -fsyntax-only -Xclang -ast-dump "$VORTEX_DOCS_ROOT/examples/l01/attributes.hip" > attributes.ast.txt
rg 'FunctionDecl|CUDADeviceAttr|CUDAGlobalAttr' attributes.ast.txt
```

预期在 `attributes.ast.txt` 中看到：
- `plain_host`：没有任何 `CUDA*Attr`（默认视作 `__host__`）；
- `twice`：仅挂 `CUDADeviceAttr`；
- `store42`：仅挂 `CUDAGlobalAttr`。

四个选项的作用与缺省坑：`-x hip` 切入 HIP 语法；`--offload-host-only` 避免当前尚未接通的 device job 触发 `amdgcn` 报错；`-nogpuinc` / `-nogpulib` 脱离对本机 ROCm 头文件/库的隐式依赖。

## 三、Sema 双向非法调用检查（`clang/lib/Sema/SemaCUDA.cpp`）

Clang 在 `Sema::IdentifyTarget(const FunctionDecl *)` 中把函数归类为 `Host`、`Device`、`HostDevice`、`Global`，再在 `CheckCUDACall` 中拦截非法跨世界调用：

| 调用方 → 被调方 | 合法性 | 检查发生在哪一侧 |
|---|---|---|
| host → host / device → device | 合法 | 各自编译上下文 |
| host → `__device__` | **拒绝** | host 侧（`--offload-host-only`） |
| `__global__`/`__device__` → `__host__` | **拒绝** | device 侧（`-cc1 -fcuda-is-device`） |
| host → `__global__`（直接调用不带 `<<<>>>`） | **拒绝** | host 侧（kernel 只能通过启动表达式调用） |

用 [`examples/l01/illegal-host-call.hip`](../../examples/l01/illegal-host-call.hip) 与 [`examples/l01/illegal-device-call.hip`](../../examples/l01/illegal-device-call.hip) 分别实测两个方向：

```bash
# 方向 1：host 调 device（应退出 1，报 call to __device__ function from __host__ function）
"$HIP_TUTORIAL_CLANG" -x hip --offload-host-only -nogpuinc -nogpulib \
  -fsyntax-only "$VORTEX_DOCS_ROOT/examples/l01/illegal-host-call.hip" 2> host.err; echo "exit=$?"

# 方向 2：device 调 host（应退出 1，报 call to __host__ function from __global__ function）
"$HIP_TUTORIAL_CLANG" -cc1 -triple riscv64-unknown-elf -target-cpu generic-rv64 \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-abi lp64d -x hip -fcuda-is-device -fsyntax-only \
  "$VORTEX_DOCS_ROOT/examples/l01/illegal-device-call.hip" 2> dev.err; echo "exit=$?"
```

**关键注意**：只跑 `--offload-host-only` 永远抓不到“device 调 host”错误！因为在 host 编译上下文里，Clang 会延迟诊断（deferred diagnostics）甚至不实例化某些仅在设备侧触发的检查。

## 四、一键复跑与自动化取证

手工跑通后，用脚本一次采集版本串、输入 SHA-256、全部 7 项检查日志和 `report.json`：

```bash
python3 "$VORTEX_DOCS_ROOT/examples/run_l01.py" \
  --clang "$HIP_TUTORIAL_CLANG" \
  --output-root "$VORTEX_WORD_ROOT/artifacts/tutorial/l01"
```

## 常见反例

| 反例 | 为什么误导 |
|---|---|
| `#define __global__` 定义成空宏 | 语法全绿，但 AST 属性静默丢失，后端永远找不到 kernel |
| 夹具里不放普通函数 `plain_host` | 无法证明标记与属性具有特异性 |
| 把链接期 `undefined reference` 当成 Sema 语义拒绝 | 语义检查没生效，错误被推迟到了链接期 |
| 只跑 `--offload-host-only` 就宣称双端语义全通 | 设备侧 AST 与诊断根本没走过 |

## 这一节的产出

- `attributes.ii`、`attributes.ast.txt`、两份双向非法调用诊断与 `run_l01.py` 产出的 `report.json`。

---

[上一节 · L00.4](../00-hardware-and-boot/04-llvm-backend-primer.md) · [本章目录](README.md) · [下一节 · L01.2](02-host-fatbin-and-stub.md)
