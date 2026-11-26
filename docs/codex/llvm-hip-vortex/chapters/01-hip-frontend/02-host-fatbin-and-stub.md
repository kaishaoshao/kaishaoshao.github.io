# L01.2 Host 侧 CGCUDANV 解剖：Fatbin 结构体与 <<<>>> 启动 Stub

很多初学者以为“一键编译 `clang++ -mcpu=vortex vecadd.hip -o vecadd`”需要自己从零发明一套 host 启动协议和镜像打包器。其实**Clang 23.1.4 的 `clang/lib/CodeGen/CGCUDANV.cpp` 已经把整套 host 侧代码生成写好了**！这一节直接拆解 Clang 为 host 侧生成的精确 AST、IR 与 C ABI，你会在第 7 章写原生 `libhipvortex` 时逐字段复用它。

## 一、`<<<>>>` 在 AST 里变成什么

先用 [`examples/l01/launch-ast.hip`](../../examples/l01/launch-ast.hip) 观察启动表达式的 AST：

```bash
"$HIP_TUTORIAL_CLANG" -x hip --offload-host-only -nogpuinc -nogpulib \
  -fsyntax-only -Xclang -ast-dump "$VORTEX_DOCS_ROOT/examples/l01/launch-ast.hip" > launch.ast.txt
rg 'CUDAKernelCallExpr|__hipPushCallConfiguration' launch.ast.txt
```

Clang 把 `store42<<<1, 1>>>(out);` 解析成一个 `CUDAKernelCallExpr` 节点：
- **Config 子表达式**：隐式生成对 `__hipPushCallConfiguration(dim3(1), dim3(1), 0, nullptr)` 的调用；
- **Callee 子表达式**：指向 host 侧生成的 **device stub 函数** `_Z20__device_stub__store42Pi(int*)`（而不是设备上的真实核函数体！）。

## 二、`CGCUDANV.cpp` 为 Host 生成的四件套 IR 契约

核对本机 `llvm-project/clang/lib/CodeGen/CGCUDANV.cpp`（第 415–455 行、885–1010 行），当 Clang 处于 host 侧 HIP 代码生成模式时，它会自动发出四样东西——**这四样东西就是第 7 章 `libhipvortex` 必须实现的精确 C ABI**：

### 1. Host 启动桩（Device Stub）与 `hipLaunchKernel`

对于每个 `__global__ void vecadd(const float* a, const float* b, float* c, int n)`，Clang 在 host 侧把函数体完全替换为如下等价代码（`CGCUDANV.cpp` 第 417–455 行）：

```cpp
// Clang 自动为 host 生成的 stub 等价逻辑（不需要用户写！）
void __device_stub__vecadd(const float* a, const float* b, float* c, int n) {
  void* args[] = { &a, &b, &c, &n };     // 注意：数组里装的是每个参数在 host 栈上的地址！
  dim3 grid_dim, block_dim;
  size_t shared_mem;
  hipStream_t stream;
  if (!__hipPopCallConfiguration(&grid_dim, &block_dim, &shared_mem, &stream)) {
    // legacy 默认流调 hipLaunchKernel；-fgpu-default-stream=per-thread 调 hipLaunchKernel_spt
    hipLaunchKernel(reinterpret_cast<const void*>(&vecadd),
                    grid_dim, block_dim, args, shared_mem, stream);
  }
}
```

**看清两个极其关键的细节**：
1. `void** args` 里的每个元素 `args[k]` 是**第 $k$ 个实参在 host 栈上的指针**（例如对于 `const float* a`，`args[0]` 指向存放 `uint64_t dev_addr` 的栈变量 `&a`，即 `*(uint64_t*)args[0]` 才是设备地址；对于 `int n`，`*(int*)args[3]` 才是整数 `37`）；
2. `hipLaunchKernel` 的第一个参数 `const void* func` 传的是 **host 侧函数地址 `&vecadd`**，runtime 需要靠下面的注册表把它查成设备镜像里的 kernel 名（如 `"_Z6vecaddPKfS0_Pfi"`）！

### 2. `-fcuda-include-gpubinary`：零黑魔法嵌入 `.vxbin`！

核对 `CGCUDANV.cpp` 第 898–903 行：

```cpp
// clang/lib/CodeGen/CGCUDANV.cpp
if (CudaGpuBinary) {
  const unsigned HIPCodeObjectAlign = 4096;
  FatBinStr = makeConstantArray(std::string(CudaGpuBinary->getBuffer()), "",
                                ".hip_fatbin", HIPCodeObjectAlign);
}
```

**这条机制价值连城**：只要第 7 章的 `VortexHIPToolChain` 先把设备侧编成打包好的镜像文件（如 `bundle.vxbin`），再在调用 **host 侧 `clang -cc1`** 时附带参数 `-fcuda-include-gpubinary bundle.vxbin`，Clang 就会**自动把整份二进制文件以 4096 字节对齐的只读字节数组嵌进 host `.o` 的 `.hip_fatbin` 段**，完全不需要手写 `ld -b binary` 或折腾复杂的外部链接包装器！

### 3. `FatbinWrapper` 结构体（`.hipFatBinSegment` 段）

Clang 在 `.hipFatBinSegment` 段生成一个 32 字节（RV64/x86_64）的固定 C 结构体，把 `.hip_fatbin` 里的字节流包起来：

```cpp
// 与 Clang CGCUDANV.cpp 逐字段对齐的 FatbinWrapper 布局
struct __hip_fatbin_wrapper {
  uint32_t magic;      // HIPFatMagic = 0x48495046 ("HIPF")
  uint32_t version;    // 1
  const void* binary;  // 指向 .hip_fatbin 中的二进制镜像首地址
  void* unused;        // nullptr
};
```

### 4. 全局构造/析构注册链（在 `main()` 之前运行）

Clang 向 `.init_array`（`llvm.global_ctors`）插入一个模块构造函数 `__hip_module_ctor`：

```cpp
// Clang 自动生成的全局构造函数等价逻辑
static void** __hip_gpubin_handle = nullptr;

__attribute__((constructor)) static void __hip_module_ctor() {
  __hip_gpubin_handle = __hipRegisterFatBinary(&__hip_fatbin_wrapper_sym);
  __hipRegisterFunction(__hip_gpubin_handle,
                        reinterpret_cast<const void*>(&vecadd), // host 侧函数地址键
                        "_Z6vecaddPKfS0_Pfi",                   // 设备侧符号名（对应 __vx_kentry_*）
                        "_Z6vecaddPKfS0_Pfi",
                        -1, nullptr, nullptr, nullptr, nullptr, nullptr);
  atexit(__hip_module_dtor); // 进程退出时调用 __hipUnregisterFatBinary(__hip_gpubin_handle)
}
```

## 三、亲手观察 Clang 23 真实生成的 Host IR

你可以直接用当前本机的 Clang 23.1.4 传一个任意占位二进制给 `-fcuda-include-gpubinary`，亲眼看到上面四件套的真实 LLVM IR：

```bash
tmp=$(mktemp -d)
printf 'VX_DUMMY_BLOB' > "$tmp/dummy.vxbin"
cat > "$tmp/host_probe.hip" <<'EOF'
#define __global__ __attribute__((global))
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned x=1, unsigned y=1, unsigned z=1):x(x),y(y),z(z){} };
using hipStream_t = void*;
using hipError_t = int;
extern "C" {
  int __hipPushCallConfiguration(dim3, dim3, __SIZE_TYPE__ = 0, hipStream_t = nullptr);
  hipError_t __hipPopCallConfiguration(dim3*, dim3*, __SIZE_TYPE__*, hipStream_t*);
  hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, __SIZE_TYPE__, hipStream_t);
}
__global__ void store42(int* out) { *out = 42; }
void run(int* out) { store42<<<1, 1>>>(out); }
EOF

"$HIP_TUTORIAL_CLANG" -cc1 -triple x86_64-unknown-linux-gnu -x hip \
  -fcuda-include-gpubinary "$tmp/dummy.vxbin" \
  -emit-llvm -O0 "$tmp/host_probe.hip" -o "$tmp/host.ll"
rg '__hip_fatbin|__hipRegister|hipLaunchKernel|__hipPopCallConfiguration|48495046|1212764230' "$tmp/host.ll"
```

注意 `1212764230` 正是十进制的 `0x48495046`（`"HIPF"`）！这份 `host.ll` 就是第 7 章编写 `libhipvortex` 时必须 100% 对齐的唯一真源，绝不需要靠文档去猜 ABI。

## 常见反例

| 反例 | 后果 |
|---|---|
| 不看真实 `host.ll`，凭印象猜 `args` 传的是参数值本身 | 解包出栈地址而非设备地址，全盘错位 |
| 忽略 `hipLaunchKernel` vs `hipLaunchKernel_spt` 的区分 | 用户传 `-fgpu-default-stream=per-thread` 时链接失败或默认流语义错乱 |
| 忽略 `__hip_module_ctor` 早于 `main()` 执行 | 在全局构造函数里过早打开 SimX 设备或未考虑静态初始化顺序崩溃（应当只缓存 fatbin 指针，延迟到首次 `hipMalloc`/`hipLaunchKernel` 再打开设备） |

## 这一节的产出

- 一份由 Clang 23 实测生成的 `host.ll` 关键片段。
- 完整的 Host-Runtime 7 接口契约表：`__hipRegisterFatBinary`、`__hipUnregisterFatBinary`、`__hipRegisterFunction`、`__hipPushCallConfiguration`、`__hipPopCallConfiguration`、`hipLaunchKernel`、`__hip_fatbin_wrapper`。

---

[上一节 · L01.1](01-dual-frontend-and-sema.md) · [本章目录](README.md) · [下一节 · L01.3](03-device-ir-and-headers.md)
