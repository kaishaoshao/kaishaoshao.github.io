# 7.4 节：Zvt 端到端验收与全自动接线总结 `[已验证]`

> **本节目标**：汇总 `CORAL_ENABLE_ZVT=1` 全自动接线（`origin/coral-tutorial-v1 @ a8ac24c6af`），展示 **`6/6` 门禁实测输出**（含 **4 种真实 Triton Python `@triton.jit` `tl.dot` 直出 RV32+Zvt ELF**），以及唯一剩余的外部仿真器边界。完整测试脚本见 [examples/ch07/test_zvt_codegen_e2e.py](../../examples/ch07/test_zvt_codegen_e2e.py)。

---

## 一、Triton `tl.dot` → RV32+Zvt ELF 全自动接线清单（`a8ac24c6af`）

1. **`backend/compiler.py`**：`coral_min_dot_size` 对 `i8`/`u8` 返回 `(16, 16, 32)`，对 `f32`/`f16`/`bf16` 返回 `(16, 16, 16)`；`CORAL_ENABLE_ZVT=1` 时自动运行 `add_coral_zvt_intrinsics(pm)` 并链接 `coral_zvt.S` + `coral_zvt_host.c`。
2. **`backend/runtime_abi.py` & `entry_codegen.py`**：补齐 `*u8`、`*f16`、`*fp16`、`*bf16` 指针类型支持（映射为 `uint8_t *` / `uint16_t *`）。
3. **`lib/Conversion/TritonCoralToLLVM/TritonCoralToLLVM.cpp`**：`isSupportedScalarType` 放行 `i16`、`f16`、`bf16`。
4. **`lib/Conversion/DotToLinalg/DotToLinalg.cpp` & `lib/Transforms/Tile/LowerCoralTile.cpp`**：支持 `i8 / u8 / f32 / f16 / bf16` 全 5 dtype，并去掉 `llvm.emit_c_interface` 以直接发出裸指针调用（避免 `StandardPipeline` 上对动态 `memref<?xf32>` 开 `useBarePtrCallConv = true` 时的 MLIR 静默跳过坑）。
5. **`lib/Transforms/Tile/Block2DDotLowering.cpp`**：`kMax2DTileElems` 扩至 `512`（容纳 `16×32` `i8` tile），`CORAL_ENABLE_ZVT=1` 时将 `tt.dot` 直接裸指针分派至 `@coral_zvt_accumulate_{i8,f32,f16,bf16}`（`vtmms.tvv` / `vtfmm.tvv` / `vtfmm.alt.tvv`）。

---

## 二、`L07` 实测验收输出（`6/6 PASS`）

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L07/test_zvt_codegen_e2e.py
```

```text
PASS 1/6: coral_zvt.S all-dtype ELF linked (6324B) — i8/u8/f32/f16/bf16 + vtmv.t.v preload!
PASS 2/6: CoralZvtIntrinsicsPass (Route B) emitted ALL 18/18 Zve32f-legal Zvt opcodes (1460B obj)!
PASS 3/6: PASS HOST REF: Zvt K-major pack i8/u8(16x32x16) & f32/f16/bf16(16x16x16) exact diff=0
PASS 4/6: libtriton.so lowered ALL 5 dtypes (i8/u8/f32/f16/bf16) bare-ptr linalg.matmul -> coral.tile_mma -> call!
PASS 5/6: CoralBackend CORAL_ENABLE_ZVT=1 compiled & linked ELF (6152B, coral_zvt_enabled=True)
PASS 6/6: REAL Triton @triton.jit tl.dot -> RV32+Zvt ELF: i8:vtmms.tvv(10916B), f32:vtfmm.tvv(10968B), f16:vtfmm.alt.tvv(10920B), bf16:vtfmm.alt.tvv(11152B)
=== ALL 6/6 FULL TRITON->ZVT AUTO-WIRING & 18-OPCODE GATES PASSED ===
```

### 本地 WSL 严格检查（无需 `compiler-1`）

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch07/check_coral_dialect.py" --sdk "$SDK" --out /tmp/coral-ch07-dialect
clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror   -isystem "$SDK/include" "$DOCS/examples/ch07/CoralZvtIntrinsicsPass.cpp"
```

---

## 三、唯一剩余的外部仿真器边界

- **编译器侧全自动接线已完成**；唯一未跑的是**在线 Zvt RTL 周期执行**：官方 `coralnpu` 分支 `feat/ncoral-dma-events-zvt` 内置 Zvt RTL（`smoke_die_vme`，需 `--vme` / `-DZVT_ON` 与 `bazel/verilator/java/sbt/scala`），而 `compiler-1` 默认 `coral-rvv-sim` 未开 `-DZVT_ON`、不解码 Zvt。

> **备注（默认无 Zvt 模拟器回退）**：`CORAL_ENABLE_ZVT=0` 时走 [Block2DDotLowering.cpp](../../examples/ch07/Block2DDotLowering.cpp) 的 **RVV `vfmacc.vf` 回退路径**（非 Zvt），可用 [test_official_matmul_rtl.py](../../examples/ch07/test_official_matmul_rtl.py) 跑官方 `03-matrix-multiplication.py`（提交 `8c28b3b095`：`66,522c / 1.71×`, `max_err=0.00`）。

## 导航

- 上一节：[7.3 节：全 dtype Zvt 降级、Route B 18 指令与汇编微内核](03-zvt-lowering.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回：[全书总目录](../../README.md)
