# 7.4 节：Zvt 端到端验收与收尾缺口 `[已验证]`

> **本节目标**：把 7.1–7.3 节的所有纯 Zvt 模块串联进 `triton-coral` 编译器，用 **`CORAL_ENABLE_ZVT=1`** 跑通 `test_zvt_codegen_e2e.py` 的 **5/5 门禁**，并把剩余 2 个真实 P2 缺口透明列清。

---

## 一、`CORAL_ENABLE_ZVT=1` 串联方式（`origin/coral-tutorial-v1 @ a340cda660`）

为保持默认构建不受 Zvt 扩展标志影响，Zvt 路径通过 **`CORAL_ENABLE_ZVT=1`**（或 `CoralOptions.enable_zvt=True`）按需启用：

1. **`triton_coral.cc`**：
   - `add_coral_linalg_to_tile(pm)` / `add_coral_tile_to_device_call(pm)`；
   - `add_coral_structured_pipeline(pm, dtcm_budget_bytes=24*1024, rvv_vlen_bits=128, enable_zvt=False)` 在 `Bufferization` 后自动挂入上述两个 Pass。
2. **`backend/compiler.py`**：
   - 启用 Zvt 时，`make_elf()` 自动把 `-march` 切为 `rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm`，并把 `coral_zvt.S`、`coral_zvt_host.c` 纳入编译链接和缓存哈希。

---

## 二、真实 `L07` 端到端验收（`5/5 PASS`）

在 `compiler-1` 上运行（完整脚本见 [examples/ch07/test_zvt_codegen_e2e.py](../../examples/ch07/test_zvt_codegen_e2e.py)）：

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L07/test_zvt_codegen_e2e.py
```

实测输出：

```text
PASS 1/3: Real RV32+Zvt ELF linked cleanly (10600B) with ALL 10 Zvt/RVV opcodes verified!
   insn: 3e8: 8262f057     	msetmtype	t0, t1
   insn: 3f0: 84037057     	msettn	zero, t1
   insn: 3f4: 43e06057     	vtzero	mt0
   insn: 424: f28800f7     	vtmms.tvv	mt0, v8, v16
   insn: 4b0: f2881077     	vtfmm.tvv	mt0, v8, v16
   insn: 45c: 43f3e257     	vtmv.v.t	v4, t2
   insn: 470: 43c06057     	vtdiscard
PASS 2/3: PASS HOST REF: Zvt K-major pack i8(16x32x16) & f32(16x16x16) exact diff=0
PASS 3/3: libtriton.so lowered coral.tile_mma -> call @coral_zvt_accumulate_i8
PASS 4/5: linalg.matmul(16x32xi8, 32x16xi8) -> coral.tile_mma -> call @coral_zvt_accumulate_i8
PASS 5/5: CoralBackend CORAL_ENABLE_ZVT=1 compiled & linked ELF (6160B, coral_zvt_enabled=True)
=== ALL 5/5 REAL ZVT CODEGEN & PIPELINE TESTS PASSED ===
```

**5 个门禁分别证明了什么？**
- **1/3**：`coral_zvt.S` + `coral_zvt_host.c` 用锁定 `llvm-zvt` 真能编出 `10,600 B` ELF，且全部 Zvt/RVV 机器码（`msetmtype / msettn / vtzero / vtmms.tvv / vtfmm.tvv / vtmv.v.t / vtdiscard`）与官方 `zvt.c` 对齐；
- **2/3**：宿主侧 K-major 打包算法与标准矩阵乘对比零误差（`diff=0`）；
- **3/3 & 4/5**：`libtriton.so` 成功把 `linalg.matmul` 提升为 `coral.tile_mma`，再降级为 `call @coral_zvt_accumulate_i8`；
- **5/5**：完整 `CoralBackend` 在 `CORAL_ENABLE_ZVT=1` 下编译并链接出 `6,160 B` RV32+Zvt ELF。

### 本地 WSL 辅助校验（无需 `compiler-1`）

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch07/check_coral_dialect.py" --sdk "$SDK" --out /tmp/coral-ch07-dialect
```

---

## 三、诚实收尾：仅剩的 2 个 P2 缺口

1. **裸指针 ABI 桥接（`useBarePtrCallConv = true`）**：当前 `addCoralStandardLLVM` 仍使用完整 MemRef 描述符调用约定，尚未切到裸指针调用以彻底省去描述符包装。
2. **在线 Zvt RTL 仿真**：官方 `coralnpu` 分支 `feat/ncoral-dma-events-zvt` 内置 Zvt RTL（`smoke_die_vme`，需 `bazel/verilator/java/sbt/scala` 并启用 `--vme` / `-DZVT_ON`）；`compiler-1` 的默认 `coral-rvv-sim` 未开 `-DZVT_ON`，因此本章已验证到 **真实 Zvt ELF 机器码对齐 + 宿主参考精确**，在线 Zvt RTL 周期验收待接入支持 Zvt 解码的仿真器或真机。

> **备注（手上只有默认 `coral-rvv-sim`、无 Zvt 解码时怎么办？）**：设 `CORAL_ENABLE_ZVT=0`（默认），后端会走 [Block2DDotLowering.cpp](../../examples/ch07/Block2DDotLowering.cpp) 的 **RVV `vfmacc.vf` 回退路径**（**非 Zvt 指令**），可用 [test_official_matmul_rtl.py](../../examples/ch07/test_official_matmul_rtl.py) 在默认 `coral-rvv-sim` 上实测官方 `03-matrix-multiplication.py`（`16×16×16`, `max_err=0.00`, `.text=5888 B`，提交 `8c28b3b095` 实测较标量基线 `114,051c` 提速 **`1.71×` 至 `66,522c`**）。

## 导航

- 上一节：[7.3 节：两阶段 Zvt 降级、K-major 打包与汇编微内核](03-zvt-lowering.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回：[全书总目录](../../README.md)
