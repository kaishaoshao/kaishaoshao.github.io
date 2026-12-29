# 6.3 节：把设备指令证据与硬件支持矩阵纳入累计验收

## 1. 这节课做什么

本节把第 6 章的向量化能力纳入正式累计验收（对应 `run_stage.py --stage S5`），重点解决两个常见问题：
1. **只看输出数值正确，不足以证明后端真的跑在了 RVV 向量单元上**（因为回退成标量循环也能算出相同数字）；
2. **明确 CoralNPU 真实 RTL 到底支持哪些 RVV 1.0 指令、哪些会在译码期 trap**，避免盲目按通用 RVV 1.0 写降级。

---

## CoralNPU 真实支持 vs 非法 RVV 指令映射总表

下面这张表直接对照 CoralNPU RTL 仓库 `hdl/chisel/src/coralnpu/flags.bzl`、`rvv/RvvAlu.scala` 与 `rvv/RvvDecode.scala` 整理。`rvv_core_mini_axi_sim`（`coral-rvv-sim`）构建参数为 **`-DVLEN_128 -DZVE32F_ON --enableRvv=True --enableFloat=True --enableZfbfmin=True --enableVectorBf16=True`**：

| 指令类别 | CoralNPU 真实支持指令（`RvvAluOp` / `RvvDecode`） | 对应 Triton / MLIR 算子 | 第 6 章校验覆盖 |
| --- | --- | --- | --- |
| **配置与访存** | `vsetvli` / `vsetivli` / `vle*.v` / `vse*.v`、unit-stride / strided / indexed 访存 | `tt.load` / `tt.store` / `vector.maskedload` | `vsetvli`、`vle32.v`、`vse32.v`（已验证） |
| **整数算术与饱和** | `vadd` / `vsub` / `vrsub`、`vsadd(u)` / `vssub(u)` / `vsmul`、`vadc` / `vmadc` / `vsbc` / `vmsbc` | `arith.addi` / `subi`、饱和运算 | `vadd.vv` / `vadd.vx`（已验证） |
| **极值与位运算** | `vmin(u)` / `vmax(u)`、`vand` / `vor` / `vxor` | `arith.minsi`/`maxsi`/`andi`/`ori`/`xori` | 通过 `vred*` 覆检，逐 lane 待 Ch08/09 扩测 |
| **移位与窄化/量化** | `vsll` / `vsrl` / `vsra` / `vssrl` / `vssra`、`vnsrl` / `vnsra`、`vnclip(u)` | 移位、QDQ INT8 饱和窄化（见 [9.2 节](../ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md)） | 第 9 章进阶覆盖 |
| **掩码与比较** | `vmseq` / `vmsne` / `vmslt(u)` / `vmsle(u)` / `vmsgt(u)`、`vmerge` / `vmv` / `vmv{1,2,4,8}r` | `arith.cmpi` / `arith.select` / `tl.where` | `vmseq.vx`（已验证） |
| **排列、滑移与掩码索引** | `vslideup` / `vslidedown`、`vrgather` / `vrgatherei16`、`vcpop` / `vfirst`、`vmsbf`/`vmsof`/`vmsif`/`viota`、`vcompress` | `tl.cumsum`、`tl.argmax`/`argmin`、非零统计 | `vslideup.vx`、`vslidedown.vx`、`vfirst.m`（已验证） |
| **整数归约** | `vredsum` / `vredmax(u)` / `vredmin(u)` / `vredand` / `vredor` / `vredxor`、`vwredsum(u)` | `tl.sum` / `tl.max` / `tl.min` / 位归约 | **8 种 `vred*` 全部已验证** |
| **单精度浮点向量（`Zve32f`）** | 标准 `vfadd`/`vfsub`/`vfmul`/`vfmadd` 等、`vfredusum` / `vfredosum` / `vfredmax` / `vfredmin` | FP32 `tl.sum` / `tl.max` / `tl.min` / 逐元素 | `vfadd.vv`、`vfredosum.vs`、`vfredmax.vs`、`vfredmin.vs`（已验证） |
| **BF16 向量（`enableVectorBf16=True`）** | `vfncvtbf16` / `vfwcvtbf16` / `vfwmaccbf16` | BF16 混合精度转换与累加 | Ch07/Ch08 扩展范围 |
| **译码期非法（会 trap！）** | **`vfwadd` / `vfwsub` / `vfwmul` / `vfwmacc` / `vfwnmacc` / `vfwmsac` / `vfwnmsac`**（未实现的宽化浮点）及 64-bit `e64`（`Zve32*` 仅限 ≤32-bit 元素） | **严禁发射！** 若需更高精度请用标量或分段软件实现 | `RvvDecode.scala` `isIllegalFloat()` |

---

## 2. 编译、运行并检查指令

### A. 跑通参考 RVV 套件（同一 ELF 覆盖 VLEN=128 与 VLEN=256）

按 [统一命令](../../README.md#第-6-到-10-章参考测试) 设置环境，然后执行：

```bash
"$py" -B "$examples/ch06/run.py" --sdk "$sdk" --out "$out" --qemu "$qemu_rvv"
```

> **QEMU 版本提示**：`qemu_rvv` 需支持 RVV 1.0 与可配 `VLEN`（已验证 QEMU 7.2+；部分旧 WSL 默认的 QEMU 6.2 在 `-cpu rv32,v=true` 时不支持 RVV 1.0）。`run.py` 会自动传入 `-DCORAL_STANDALONE_FIXTURE` 启用夹具入口，并校验 `vredsum.vs`、`vredmax.vs`、`vle32.v`、`vslideup.vx`、`vse32.v`、`vmseq.vx`、`vfirst.m`。

通过时打印：
```text
PASS ch06: 22 RV32/QEMU checks, VLEN 128 and 256
```

### B. 顺手验证 6.1 节 MLIR Vector IR → RV32V 汇编（`llc` 快速自检）

把 [6.1 节](01-vlen-vectorization.md) 生成的 `masked-copy-llvm.mlir` 翻译成 LLVM IR 并用锁定 SDK 的 `llc` 观察实际生成的 RVV 指令：

```bash
"$CORAL_LLVM_BUILD/bin/mlir-translate" --mlir-to-llvmir \
  "$CORAL_TEST_OUT/masked-copy-llvm.mlir" -o "$CORAL_TEST_OUT/masked-copy.ll"

"$CORAL_LLVM_BUILD/bin/llc" -mtriple=riscv32-unknown-elf \
  -mattr=+m,+f,+zve32f,+zvl128b -target-abi=ilp32 -O2 \
  "$CORAL_TEST_OUT/masked-copy.ll" -o - | grep -E "vset|vle|vse|vmv"
```

### C. 无需 RVV QEMU 的独立编码、链接与 C++ 编译自检（推荐）

无需安装 QEMU 7.2，直接运行 [examples/ch06/check_rvv_codegen.py](../../examples/ch06/check_rvv_codegen.py)，它会一次完成四项实测：
1. 以 `rv32imf_zicsr_zve32f_zvl128b`（**不定义** `CORAL_STANDALONE_FIXTURE`）交叉编译 [collectives.c](../../examples/ch06/collectives.c)，并用 `ld.lld` 与一个定义 `kernel_entry()` 的 `entry_stub.o` 真实链接，**证明零符号冲突**；
2. 用 `llvm-objdump -d --mattr=+m,+f,+zve32f,+zvl128b` 逐条核对 **18 条必查 RVV 1.0 指令**（含全部 8 种 `vred*`、3 种 `vfred*`、`vmseq.vx`、`vfirst.m`、`vslideup.vx`、`vslidedown.vx`）；
3. 用 `-std=c++20 -Wall -Wextra -Werror` 把 **两份 C++ MLIR Pass**（[RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp) 和 [CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp)）针对锁定 LLVM 24 头文件编译成真实 `.o` 目标文件；
4. 验证 `vector<4xf32>` 加法与 `vector.reduction`（`i32` / `f32`）经统一 32-bit `index` 降级后**零 `unrealized_conversion_cast`**，且 `llc` 生成 `vfadd.vv`、`vredsum.vs`、`vfredosum.vs`。

```bash
python3 -B docs/codex/triton-coral/examples/ch06/check_rvv_codegen.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}"
```

实测输出：

```text
PASS ch06 RVV codegen (18 opcodes, entry.o link OK): vsetvli=16, vle32.v=16, vse32.v=1, vredsum.vs=1, vredmax.vs=2, vredmin.vs=2, vredmaxu.vs=1, vredminu.vs=1, vredand.vs=1, vredor.vs=1, vredxor.vs=1, vfredosum.vs=1, vfredmax.vs=1, vfredmin.vs=1, vmseq.vx=2, vfirst.m=2, vslideup.vx=1, vslidedown.vx=1; RVVVectorizePipeline.o=82360B, CoralReduceToRvvPass.o=102752B; MLIR->RV32V(vfadd.vv,vredsum.vs,vfredosum.vs)=OK
```

### D. 完整接入代码与端到端门禁（已落地 `dec4456d9a`）

1. **`third_party/coral/lib/Transforms/Vectorize/CMakeLists.txt`**（LLVM 24 静态库**必加 `-fno-rtti -fno-exceptions`**）：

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

2. **`third_party/coral/CMakeLists.txt` 与 `third_party/coral/triton_coral.cc`**：把 `TritonCoralRvvVectorize` 加入 `LINK_LIBS`，并暴露两个 Python Pass 绑定：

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

3. **一键端到端 RVV 自动生成 + 非法 `vfw*` 零容忍门禁**（[test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py)）：

```bash
.venv/bin/python third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py
```

**实测输出（零环境变量，`coral-rvv-sim` Live RTL + `llvm-objdump -d`）**：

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

> **如实记录的性能观察（`collectives.c` vs `CoralReduceToRvvPass`）**：  
> `BlockLowering::lowerReduceOp` 调用 `collectives.c`（`LMUL=1`，每 4 元素做一次横向 `vfred*`）后，`02-fused-softmax (4×17)` 由 `4,688c → 4,856c`（`+3.6%`）、`05-layer-norm-fwd (2×16)` 由 `4,873c → 4,947c`（`+1.5%`）、`FlagGems rms_norm/layernorm/softmax (2×32)` 分别 `+3.5% / +5.8% / +5.3%`；数值精度完全一致。后续将 `tt.reduce` 直接降成 `linalg.reduce` 走 **`CoralReduceToRvvPass`**（`LMUL=2` 纵向累加 + 循环外仅 1 次 `vred*/vfred*`）即可消除这部分小向量开销。

## 3. 正式设备累计门禁（G5）

正式后端接通 [RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp) 与 Coral 设备适配器后，执行完整累计回归（同时回归第 2–5 章标量/Block/JIT/结构化用例）：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S5 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g5"
```

### 通过标准

- `S5.reduce_sum.n1000`、`S5.argmax.n5`、`S5.scan.jit` 等全部用例数值与保护字 100% 通过。
- 对 `signed sum` / `max` 保存同一装载 ELF 的反汇编和真实指令轨迹：执行 PC 必须落在当前 launch 区间，且能反向映射到 `.text` 可执行段的实际 RVV 机器码（详见 [证据协议](../../README.md#真实执行适配器协议版本2)）。
- 仅出现 `vsetvli` 配置指令但无实际向量计算指令不予通过。

---

## 导航

- 上一节：[6.2 节：实现归约、向量化并列 argmax/argmin 与整数扫描](02-reduce-scan.md)
- 下一节：[6.4 节：用 RVV 跑通 Triton 官方 `01-vector-add.py`（端到端收官）](04-official-vector-add-rvv.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
