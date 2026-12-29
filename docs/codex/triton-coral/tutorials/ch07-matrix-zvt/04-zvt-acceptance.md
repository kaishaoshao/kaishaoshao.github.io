# 7.4 节：Zvt 端到端验收与收尾缺口 `[已验证]`

> **本节目标**：汇总 `CORAL_ENABLE_ZVT=1` 串联（`triton_coral.cc` + `backend/compiler.py` + `CMakeLists.txt`），给出 `origin/coral-tutorial-v1 @ e1fa027bf3` 上 **`5/5` 全 18 条 Zvt 指令 / 全 5 dtype 门禁实测输出** 与剩余 2 个 P2 缺口。（完整脚本见 [examples/ch07/test_zvt_codegen_e2e.py](../../examples/ch07/test_zvt_codegen_e2e.py)。）

---

## 一、`CORAL_ENABLE_ZVT=1` 串联要点

1. **`lib/Transforms/Tile/CMakeLists.txt`**：把 `CoralZvtIntrinsicsPass.cpp` 加入静态库 `TritonCoralTileLower`（`-fno-rtti -fno-exceptions`），并链接 `MLIRLLVMDialect`；
2. **`triton_coral.cc`**：暴露 `add_coral_linalg_to_tile(pm)`、`add_coral_tile_to_device_call(pm)` 与 **`add_coral_zvt_intrinsics(pm)`**；
3. **`backend/compiler.py`**：仅当 `CORAL_ENABLE_ZVT=1` 时，`make_llir()` 自动调用 `add_coral_zvt_intrinsics(pm)`，`make_elf()` 切换 `-march=..._zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm` 并编译链接 `coral_zvt.S` + `coral_zvt_host.c`。

---

## 二、`L07` 实测验收输出（`5/5 PASS`）

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L07/test_zvt_codegen_e2e.py
```

```text
PASS 1/5: coral_zvt.S all-dtype ELF linked (6324B) — i8/u8/f32/f16/bf16 + vtmv.t.v preload!
PASS 2/5: CoralZvtIntrinsicsPass (Route B) emitted ALL 18/18 Zve32f-legal Zvt opcodes (1460B obj)!
PASS 3/5: PASS HOST REF: Zvt K-major pack i8/u8(16x32x16) & f32/f16/bf16(16x16x16) exact diff=0
PASS 4/5: libtriton.so lowered ALL 5 dtypes (i8/u8/f32/f16/bf16) linalg.matmul -> coral.tile_mma -> call @coral_zvt_accumulate_*!
PASS 5/5: CoralBackend CORAL_ENABLE_ZVT=1 compiled & linked ELF (6152B, coral_zvt_enabled=True)
=== ALL 5/5 FULL 18-OPCODE / 5-DTYPE ZVT CODEGEN GATES PASSED ===
```

### 本地 WSL 严格检查（无需 `compiler-1`）

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch07/check_coral_dialect.py" --sdk "$SDK" --out /tmp/coral-ch07-dialect
clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror   -isystem "$SDK/include" "$DOCS/examples/ch07/CoralZvtIntrinsicsPass.cpp"
```

---

## 三、诚实收尾：距离“完全实现 Zvt 生成 + 跑通”还差什么？

### 已彻底完成
- **18 / 18 条 `Zve32f`-合法 Zvt 指令**全部可由 `CoralZvtIntrinsicsPass`（Route B）和 `coral_zvt.S` 真实发射并通过 `llvm-objdump` 校验；
- **全 5 种 dtype（`i8 / u8 / f32 / f16 / bf16`）**的 `linalg.matmul → coral.tile_mma → call @coral_zvt_accumulate_*` 降级与宿主 K-major 打包（`diff=0`）全部通过。

### 仍待收尾的 4 个真实边界（以及这样设计的原因）
1. **前端契约与 `DotToLinalg.cpp` 尚未同步放开全 5 dtype**：`coral_min_dot_size` 和 `DotToLinalg.cpp` 目前只放行 signed `INT8 16×16×32`；也就是说，从 `linalg.matmul` 开始的 5 dtype 已通，但直接写 Triton Python `tl.dot` 走 `u8/f32/f16/bf16` 还需放开前端契约。
2. **`coral.tile_mma` 主线尚未跳过 C 包装直接内联 Route B IR**：当前保留 `coral_zvt_host.c` + `coral_zvt.S` 是为了严守官方 `zvt.c` 时序（防止 LLVM 在 `msetmtype → msettn` 之间插入 `vsetvli`）并集中处理 K-major 打包；`CoralZvtIntrinsicsPass` 现阶段通过独立 stub 证明全部 18/18 条指令均可从 MLIR 直接发射。
3. **裸指针 ABI 桥接（`useBarePtrCallConv = true`）**：`addCoralStandardLLVM` 目前仍使用完整 MemRef 描述符调用约定，后续开启可去掉描述符包装开销。
4. **在线 Zvt RTL 仿真**：官方 `coralnpu` 分支 `feat/ncoral-dma-events-zvt` 内置 Zvt RTL（`smoke_die_vme`，需 `--vme` / `-DZVT_ON` 与 `bazel/verilator/java/sbt/scala`）；`compiler-1` 默认 `coral-rvv-sim` 未开 `-DZVT_ON`，因此本章验收止步于 **真实 Zvt ELF 机器码对齐 + 宿主参考 `diff=0`**。

> **备注（默认无 Zvt 模拟器回退）**：`CORAL_ENABLE_ZVT=0` 时走 [Block2DDotLowering.cpp](../../examples/ch07/Block2DDotLowering.cpp) 的 **RVV `vfmacc.vf` 回退路径**（非 Zvt），可用 [test_official_matmul_rtl.py](../../examples/ch07/test_official_matmul_rtl.py) 跑官方 `03-matrix-multiplication.py`（提交 `8c28b3b095`：`66,522c / 1.71×`, `max_err=0.00`）。

## 导航

- 上一节：[7.3 节：全 dtype Zvt 降级、Route B 18 指令与汇编微内核](03-zvt-lowering.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回：[全书总目录](../../README.md)
