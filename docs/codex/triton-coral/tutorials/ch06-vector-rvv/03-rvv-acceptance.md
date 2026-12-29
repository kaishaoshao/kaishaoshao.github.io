# 6.3 节：接入主线、端到端生成标准 RVV 与验收

## 1. 这节课做什么

把 [6.1 节](01-vlen-vectorization.md) 的 `RVVVectorizePipeline.cpp` 与 [6.2 节](02-reduce-scan.md) 的 `CoralReduceToRvvPass.cpp` / `collectives.c` 正式接进 `libtriton.so`，然后用**端到端反汇编 + Live RTL** 验收标准 RVV 1.0（`Zve32f` / `Zvl128b`）指令生成，并跑通官方 `01-vector-add.py`。

---

## 2. 接入 `triton-coral` 主线的 2 段核心代码（已落地 `dec4456d9a`）

### A. `third_party/coral/lib/Transforms/Vectorize/CMakeLists.txt`

LLVM 24 静态库**必须加 `-fno-rtti -fno-exceptions`**（否则加载 `libtriton.so` 会报 `_ZTIN4mlir7DialectE` 未定义符号）：

```cmake
add_library(TritonCoralRvvVectorize STATIC
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
)
target_compile_options(TritonCoralRvvVectorize PRIVATE -fno-rtti -fno-exceptions)
target_include_directories(TritonCoralRvvVectorize PRIVATE
  ${CMAKE_SOURCE_DIR}/third_party/coral/include
)
target_link_libraries(TritonCoralRvvVectorize PUBLIC
  MLIRVectorToLLVM MLIRVectorToSCF MLIRVectorTransforms
  MLIRLinalgTransforms MLIRLinalgDialect MLIRVectorDialect
  MLIRLLVMCommonConversion MLIRMemRefToLLVM MLIRMemRefTransforms
  MLIRArithToLLVM MLIRMathToLLVM MLIRMathToLibm
  MLIRFuncToLLVM MLIRControlFlowToLLVM MLIRSCFToControlFlow
  MLIRAffineToStandard MLIRUBToLLVM MLIRReconcileUnrealizedCasts
  MLIRSCFDialect MLIRArithDialect MLIRFuncDialect MLIRPass MLIRTransforms
)
set_target_properties(TritonCoralRvvVectorize PROPERTIES POSITION_INDEPENDENT_CODE ON)
```

### B. `third_party/coral/CMakeLists.txt` 与 `third_party/coral/triton_coral.cc`

把 `TritonCoralRvvVectorize` 加入 `LINK_LIBS`，并暴露两个 Pass 绑定：

```cpp
namespace mlir::coral {
std::unique_ptr<mlir::Pass> createCoralReduceToRvvPass(int64_t vlenBits, int64_t lmul);
void addCoralVectorToRVVLLVM(mlir::PassManager &pm, unsigned vlenBits, bool useScalable);
} // namespace mlir::coral

passes.def("add_coral_reduce_to_rvv",
           [](mlir::PassManager &pm, int64_t vlenBits, int64_t lmul) {
             pm.addNestedPass<mlir::func::FuncOp>(
                 mlir::coral::createCoralReduceToRvvPass(vlenBits, lmul));
           },
           py::arg("pm"), py::arg("vlen_bits") = 128, py::arg("lmul") = 2);
passes.def("add_coral_vector_to_rvv_llvm",
           [](mlir::PassManager &pm, unsigned vlenBits, bool useScalable) {
             mlir::coral::addCoralVectorToRVVLLVM(pm, vlenBits, useScalable);
           },
           py::arg("pm"), py::arg("vlen_bits") = 128, py::arg("use_scalable") = false);
```

---

## 3. 端到端 RVV 指令门禁与实测（`L06/test_rvv_auto_codegen_e2e.py`）

直接运行 [test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py)（零环境变量），同时校验 **Live RTL 数值精度 + `llvm-objdump -d` 真实 RVV 指令 + 0 条非法 `vfw*`**：

```bash
.venv/bin/python third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py
```

实测输出：

```text
PASS 1/4: vec_add (structured) -> vsetvli/vle32.v/vfadd.vv/vse32.v, err=0.0e+00, cycles=199, 0 illegal vfw*
PASS 2/4 [tl.sum(f32)]: opcode=vfredosum.vs, err=9.54e-07, cycles=2870, elf=6368B, 0 illegal vfw*
PASS 2/4 [tl.max(f32)]: opcode=vfredmax.vs,  err=0.00e+00, cycles=2804, elf=6236B, 0 illegal vfw*
PASS 2/4 [tl.min(f32)]: opcode=vfredmin.vs,  err=0.00e+00, cycles=2804, elf=6236B, 0 illegal vfw*
PASS 3/4 [tl.sum(i32)]: opcode=vredsum.vs,   exact=375,    cycles=2677, elf=6368B, 0 illegal vfw*
PASS 3/4 [tl.max(i32)]: opcode=vredmax.vs,   exact=100,    cycles=2609, elf=6236B, 0 illegal vfw*
PASS 3/4 [tl.min(i32)]: opcode=vredmin.vs,   exact=-100,   cycles=2608, elf=6236B, 0 illegal vfw*
PASS 4/4: libtriton.so CoralReduceToRvvPass + CoralRV32VectorToLLVMPass -> vsetivli/vle32.v/vadd.vv/vredsum.vs/vfredosum.vs (0 casts, 0 vfw*)
=== ALL 4/4 CH06 RVV AUTO-CODEGEN & LIVE RTL GATE TESTS PASSED ===
```

### `CoralReduceToRvvPass` 实测生成的标准 RVV 1.0 汇编（`red_sum_i32`）

```asm
red_sum_i32:
	vsetivli	zero, 8, e32, m2, ta, ma   # 一次处理 8 个 i32 (VLEN=128, LMUL=2)
	vmv.v.i		v8, 0                      # 向量累加器清零
.LBB0_1:                                   # 向量寄存器常驻主循环
	add		a4, a1, a0
	vle32.v		v10, (a4)
	vadd.vv		v8, v8, v10                # 纵向并行累加（零横向归约！）
	addi		a2, a2, 8
	addi		a0, a0, 32
	bge		a3, a2, .LBB0_1
.LBB0_2:                                   # 循环外唯一 1 次横向归约
	lw		a0, 0(a6)
	vmv.s.x		v10, a0
	vredsum.vs	v8, v8, v10
	vsetivli	zero, 1, e32, m1, ta, ma
	vse32.v		v8, (a6)
	ret
```

> **为什么不推荐用 `collectives.c` 处理小向量（`N=16..32`）？**  
> `BlockLowering::lowerReduceOp` 调用 `collectives.c`（`LMUL=1`，每 4 元素就做 1 次横向 `vfred*`）后，`02-fused-softmax (4×17)` 由 `4,688c → 4,856c`（`+3.6%`）、`05-layer-norm-fwd (2×16)` 由 `4,873c → 4,947c`（`+1.5%`）、`FlagGems layernorm/softmax (2×32)` 分别 `+5.8% / +5.3%`；数值精度一致。因此**高性能 RVV 归约应走 `CoralReduceToRvvPass`**（纵向累加 + 循环外 1 次归约），`collectives.c` 仅作兜底/叶函数参考。

---

## 4. 官方 `01-vector-add.py` 与辅助校验

### A. 官方 `01-vector-add.py`（标量 RV32F vs RVV 1.0）

- 零环境变量直跑（`coral-tutorial-v1 @ dec4456d9a`）：
  ```bash
  .venv/bin/python python/tutorials/01-vector-add.py
  # size=1024, BLOCK=1024, max diff = 0.0
  ```
- 独立脚本对比（[official_vector_add_rvv.py](../../examples/ch06/official_vector_add_rvv.py)）：
  ```bash
  python3 -B docs/codex/triton-coral/examples/ch06/official_vector_add_rvv.py --mode scalar
  python3 -B docs/codex/triton-coral/examples/ch06/official_vector_add_rvv.py --mode rvv
  ```
  （实测 `01-vector-add N=37` 从标量 `1,868c` 降至 `structured` RVV **`199c`（`9.39×`）**。）

### B. 辅助校验（18 指令编码与 QEMU）

- **18 指令编码 + 两份 C++ Pass `-Werror` 编译**（无需 QEMU）：
  ```bash
  python3 -B docs/codex/triton-coral/examples/ch06/check_rvv_codegen.py     --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}"
  ```
- **QEMU 7.2+（覆盖 `VLEN=128` 与 `VLEN=256`，22 项检查）**：
  ```bash
  python3 -B docs/codex/triton-coral/examples/ch06/run.py --sdk "$sdk" --out "$out" --qemu "$qemu_rvv"
  ```

---

## 5. 能力边界（明确哪些 RVV **还不能**从 Triton 自动生成）

| 状态 | 范围 |
| :--- | :--- |
| **已自动生成** | `vsetvli`/`vsetivli`、`vle32.v`/`vse32.v`、`vfadd.vv`/`vadd.vv`/`vadd.vx`/`vfmacc.vf`（及 `LoopVectorize` 产生的标准 `Zve32f` 算术）、`vfred{osum,max,min}.vs`、`vred{sum,max,min}.vs` |
| **仅叶函数已验（待接 `tt.reduce`/`tt.scan`）** | `u32` `vred{maxu,minu,and,or,xor}.vs`、并列 `argmax`/`argmin`（`vmseq.vx + vfirst.m`）、前缀扫描 `tl.cumsum`（`vslideup.vx`） |
| **暂未自动生成 / 软件库实现** | 非前缀复杂空洞 mask（`v0.t + vmerge`）、`BF16` 向量指令、饱和/窄化量化（Ch09 `vnclip`/`vsadd`）、超越函数（无 RVV 指令，走 `coral_libm.c`） |
| **硬件非法（译码期 trap）** | 宽化浮点 `vfw*` 与 `e64`（`Zve32f` 仅限 ≤32-bit 元素） |

---

## 导航

- 上一节：[6.2 节：归约、极值下标与前缀扫描](02-reduce-scan.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
