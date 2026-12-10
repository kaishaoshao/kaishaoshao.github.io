# L01.4 Intrinsic 内存属性、Chain 与实战复现 `vtmv.v.t` 的 GVN 静默错编漏洞

## 1. 现场问题（Symptom）：一条无辜的 `IntrNoMem`，如何让 `opt -O2` 静默删掉你的矩阵结果？

打开补丁中的 `llvm/include/llvm/IR/IntrinsicsRISCVZvt.td`，看这一行定义：

```tablegen
  // vtmv.v.t and vtmv.t.v take tile index in a GPR.
  def int_riscv_zvt_vtmv_v_t
      : DefaultAttrsIntrinsic<[llvm_anyvector_ty], [llvm_anyint_ty],
                              [IntrNoMem]>;
```

看起来很合理：把 tile 寄存器搬到向量寄存器，又不访问 DDR/SRAM 主存，标个 `IntrNoMem` 不是很自然吗？

**大错特错！** 看看下面这段完全合法的测试 IR（`examples/vtmv_gvn_bug.ll`）：先读一次 tile 0（`%before`），再做一次矩阵乘累加改写 tile 0（`vtmms.tvv`），再读一次 tile 0（`%after`），求增量 `%diff = %after - %before`：

```llvm
define <vscale x 8 x i8> @gvn_hazard(i32 %tidx, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  %before = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 %tidx)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
  %after = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 %tidx)
  %diff = sub <vscale x 8 x i8> %after, %before
  ret <vscale x 8 x i8> %diff
}
```

现在用 LLVM 24 的 `opt -passes=gvn -S examples/vtmv_gvn_bug.ll` 跑一下，看实测输出：

```llvm
define <vscale x 8 x i8> @gvn_hazard(i32 %tidx, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  %before = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 %tidx)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
  ret <vscale x 8 x i8> zeroinitializer
}
```

**第二次 `vtmv.v.t` 被直接删除，返回值被静默折叠成了全 0（`zeroinitializer`）！** 而且全程没有任何报错或警告——这种 Bug 放到真实 AI 模型里能让你排查整整一周。

## 2. 底层原理（Under the Hood）：LLVM MemoryEffects 与 SelectionDAG Chain

为什么 GVN 敢这么做？看 `opt` 打印的函数属性：

```llvm
; int_riscv_zvt_vtmv_v_t
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(none) }
; int_riscv_zvt_vtmms_tvv
attributes #0 = { nocallback nofree nosync nounwind willreturn }
```

在 LLVM 中，`IntrNoMem` 等价于 **`memory(none)`（纯函数，只依赖显式入参，不读任何隐藏硬件状态）**！
- GVN 看到两次调用 `@llvm.riscv.zvt.vtmv.v.t(%tidx)` 的入参完全相同且是 `memory(none)`，就断定 `%after == %before`，完全无视中间那条改写了隐藏 tile 状态 `mt0` 的 `vtmms.tvv`；
- 同理，LICM（循环不变量外提）甚至可以把循环内的 `vtmv.v.t(%tidx)` 直接提到循环外，导致整个 GEMM 循环读到的都是初始零值！

### 补丁 18 个 Intrinsic 的属性全景审查

| Intrinsic | 当前补丁属性 | 对应 IR 语义 | 潜在风险评估 |
| --- | --- | --- | --- |
| `msettn/m/k`、`msetmtype` | `IntrNoMem, IntrHasSideEffects` | 不可消除，有 DAG Chain | 安全（`IntrHasSideEffects` 会阻止 `memory(none)` 生效，生成默认保守内存效应） |
| `vtle8/16/32/64` | `IntrReadMem, IntrHasSideEffects` | 读内存 + 写隐藏 tile + Chain | 安全（注：补丁基类写的是 `Intrinsic<...>` 而非 `DefaultAttrsIntrinsic`，少了 `nocallback/nosync` 等默认属性） |
| `vtse8/16/32/64` | `IntrWriteMem, IntrHasSideEffects` | 写内存 + 读隐藏 tile + Chain | 安全 |
| `vtzero`、`vtdiscard` | `ImmArg` + `IntrNoMem, IntrHasSideEffects` | 修改隐藏 tile + Chain | 安全 |
| `vtmv_t_v` | `IntrNoMem, IntrHasSideEffects` | 写隐藏 tile + Chain | 安全 |
| **`vtmv_v_t`** | **`IntrNoMem`（无 `IntrHasSideEffects`！）** | **`memory(none)` 纯函数** | **高危！GVN/CSE/LICM 会跨 `vtmms`/`vtle`/`vtzero` 错误复用或外提！** |
| `vtmmu/vtmms/vtfmm/vtfmm_alt` | `ImmArg<ArgIndex<0>>, IntrNoMem, IntrHasSideEffects` | 修改隐藏 tile + Chain | 安全 |

## 3. 动手实现（Implementation）：两种修复方案对比

要阻止 `opt` 对 `vtmv_v_t` 跨写操作做 CSE/LICM，同时又尽量不影响无关普通内存的优化，有两种建模粒度：

### 方案 A（最稳妥、与补丁其余指令一致）：补充 `IntrHasSideEffects`
```tablegen
def int_riscv_zvt_vtmv_v_t
    : DefaultAttrsIntrinsic<[llvm_anyvector_ty], [llvm_anyint_ty],
                            [IntrNoMem, IntrHasSideEffects]>;
```
- **效果**：IR 属性不再带 `memory(none)`，在 SelectionDAG 中自动挂入 **Chain**，与 `vtmms`/`vtle`/`vtzero` 严格保序，GVN/LICM 不再误优化。
- **代价**：未使用的 `vtmv.v.t` 也不会被 DCE 删除，且保守地与普通主存 `load`/`store` 形成别名屏障。

### 方案 B（更精细的现代 LLVM 建模）：`IntrInaccessibleMemOnly` + `IntrReadMem`
```tablegen
// 写 tile 的非主存指令（vtmms/vtzero/vtmv_t_v）：只读写“不可达内存（硬件内部状态）”
// [IntrInaccessibleMemOnly]  -> memory(inaccessiblemem: readwrite)

// 读 tile 的指令（vtmv_v_t）：只读“不可达内存”
def int_riscv_zvt_vtmv_v_t
    : DefaultAttrsIntrinsic<[llvm_anyvector_ty], [llvm_anyint_ty],
                            [IntrInaccessibleMemOnly, IntrReadMem]>;
```
- **效果**：LLVM 把硬件隐藏寄存器（tile / `mtype`）抽象为 `inaccessiblemem` 内存域：
  1. `vtmv_v_t`（`inaccessiblemem: read`）与 `vtmms`（`inaccessiblemem: readwrite`）**严格互斥**，GVN 绝不敢跨 `vtmms` 消除它；
  2. `vtmv_v_t` 与普通栈/堆访存（`argmem`/`other`）**互不干扰**，常规标量优化不受牵连；
  3. 如果连续两次 `vtmv_v_t` 之间**没有任何**写 tile 操作，GVN 仍然可以合法地消除冗余读取；若结果完全没用，DCE 仍可合法删除！

## 4. 可观测验证（Observe）：现场复现 GVN 漏洞

直接运行我们准备好的复现用例：

```bash
opt -passes=gvn -S examples/vtmv_gvn_bug.ll
```

在**未修复的原始补丁**上，你会亲眼看到 `%after` 消失、`ret <vscale x 8 x i8> zeroinitializer`。按方案 A（在 `IntrinsicsRISCVZvt.td` 为 `int_riscv_zvt_vtmv_v_t` 补上 `IntrHasSideEffects`，见 `examples/patches/01-coral-zvt-backend-enhancements.patch`）修改并重编 `opt` 后，再次运行同一命令，实测 `%before`、`vtmms.tvv`、`%after`、`sub` 全部完整保留，且新增的回归用例 `llvm/test/Transforms/GVN/RISCV/zvt-vtmv-side-effects.ll` 已通过 `llvm-lit` 验证！

## 5. 刻意破坏实验（Break-It Lab）：试试 LICM 循环外提

把 `examples/vtmv_gvn_bug.ll` 改写成一个 `for (i = 0; i < N; ++i)` 循环，循环内先 `vtmms.tvv` 再 `vtmv.v.t(%tidx)`，运行：

```bash
opt -passes='loop-mssa(licm)' -S your_loop.ll
```

观察在 `memory(none)` 下，LICM 是如何把 `vtmv.v.t` 毫不留情地提到 `loop.preheader` 里的。

## 6. 进阶思考（Deep Dive）

- 观察 `ZvtTileLoadIntrinsic` 的补丁写法：
  ```tablegen
  class ZvtTileLoadIntrinsic
      : Intrinsic<[], [llvm_anyint_ty, llvm_ptr_ty],
                  [IntrReadMem, IntrHasSideEffects], "", [], 1>;
  ```
  为什么它用的是老式 `Intrinsic<..., 1>` 而不是和其他指令一样的 `DefaultAttrsIntrinsic`？`isTarget=1` 和默认属性 `nocallback/nofree/nosync/willreturn` 对 AliasAnalysis 和函数内联有什么实际影响？

第 1 章到此完成了对补丁从 `.td` 到 `.inc` 再到 IR 语义漏洞的深度解剖。下一章，我们给 Coral 赋予正式的 Target 身份：`-mcpu=coral-rv32` 与 Clang Driver 全链路 → [第 2 章 Target 身份与 Clang Driver](../02-mcpu-and-driver/README.md)。
