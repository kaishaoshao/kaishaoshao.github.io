# L07.1 四层 lit 回归矩阵与 936 项 RISCV MC/MCA 全量零回归 CI 门禁

## 1. 现场问题（Symptom）：为什么改完 `RISCVFeatures.td` 必须同时跑上游测试？

后端修改最容易引发“修好自己、炸掉别人”的连锁反应：
- 改 `RISCVFeatures.td` 的依赖闭包，可能影响标准 `Zve32x`/`Zve32f` 的 MC 测试；
- 改 `RISCVProcessors.td` 或 `RISCVSchedCoralZvt.td`，可能让 `llvm-tblgen` 的 `SchedModel` 完整性或 `llvm-mca` 测试报错；
- 改 `RISCVDisassembler.cpp` 的 `DecoderList32[]` 顺序，可能劫持掉其他标准或厂商指令的解码！

因此必须建立两层门禁：**Zvt 专属四层 lit 矩阵** + **LLVM 上游 RISCV 全量回归**。

## 2. 动手实现（Implementation）：14 个 LLVM + Clang Zvt 测试文件全景布局

```text
# LLVM 后端 12 项 lit 回归（均由 llvm-lit 直接执行）
llvm/test/MC/RISCV/rvv/zvt.s                            # 补丁基线 MC 编解码 + objdump 回读 + 负例
llvm/test/MC/RISCV/zvt-basic.s                          # coral-rv32 配置/移动/清零/访存正负例
llvm/test/MC/RISCV/zvt-matmul.s                         # INT8/FP16/FP32/ALT 矩阵乘正负例
llvm/test/CodeGen/RISCV/zvt-cpu.ll                      # coral-rv32 端到端 ISel（INT8 全族与 FP32 路径）
llvm/test/CodeGen/RISCV/zvt-vsetvli.mir                 # 纯 Zvt VSETVLI 插入（含 isZvtZero 与 TWiden 校验）
llvm/test/CodeGen/RISCV/zvt-alt-fmm.ll                  # PseudoVTFMM_ALT_F8 (1536) vs _F16 (1032) 拆分回归
llvm/test/CodeGen/RISCV/zvt-vtse64.ll                   # zvt64e 64-bit tile load/store 端到端回归
llvm/test/CodeGen/RISCV/zvt-sched.mir                   # -mcpu=coral-rv32 与 -mtune=coral-rv32 调度测试
llvm/test/CodeGen/RISCV/zvt-sched-barrier.mir           # -riscv-enable-zvt-sched-barrier DAGMutation 测试
llvm/test/CodeGen/RISCV/zvt-hazard-verifier.mir         # 跨基本块 RISCVZvtHazardVerifier 正负例
llvm/test/Transforms/GVN/RISCV/zvt-vtmv-side-effects.ll # vtmv.v.t GVN 不误消除回归
llvm/test/tools/llvm-mca/RISCV/coral-zvt.s              # 全栈 RV32IMF + Zve32x + Zvt 资源压力门禁

# Clang 前端 2 项测试（补丁 03-coral-zvt-lit-tests.patch 提供）
clang/test/CodeGen/RISCV/zvt-builtins.c                 # 23 个 Clang Zvt Builtins IR + ASM 回归
clang/test/Sema/riscv-zvt-builtins.c                    # tile [0,15] 越界与非法向量实参 -verify 回归
```

### 关键写法规范（CI 抗脆性原则）

1. **MC 层同时写 `CHECK-ENC`、`CHECK-DIS` 与 `not llvm-mc` 负例**：
   ```asm
   # RUN: llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=+zvt16e,+zvt64e -show-encoding %s \
   # RUN:   | FileCheck %s --check-prefix=CHECK-ENC
   # RUN: llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=+zvt16e,+zvt64e -filetype=obj %s -o %t.o
   # RUN: llvm-objdump -d --mcpu=coral-rv32 --mattr=+zvt16e,+zvt64e %t.o \
   # RUN:   | FileCheck %s --check-prefix=CHECK-DIS
   # RUN: not llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=-zvtbase %s 2>&1 \
   # RUN:   | FileCheck %s --check-prefix=CHECK-NOBASE
   ```
2. **CodeGen 层使用合法可伸缩向量 `<vscale x 8 x i8>` / `<vscale x 8 x float>` 并可叠加 `-verify-machineinstrs`**；
3. **`llvm-mca` 层不锁死全部数字，只锁关键不变量**（防止后续 RTL 校准周期数时无谓打断 CI）：
   ```asm
   # RUN: llvm-mca -mtriple=riscv32 -mcpu=coral-rv32 -iterations=100 < %s | FileCheck %s
   # CHECK: Iterations:        100
   # CHECK: Instructions:      700
   # CHECK: Block RThroughput: 16.0
   # CHECK: CoralUnitALU
   # CHECK: CoralUnitCfg
   # CHECK: CoralUnitTileMMA
   # CHECK: CoralUnitTileMem
   # CHECK: CoralUnitTileMove
   # CHECK: Resource pressure per iteration:
   ```

## 3. 可观测验证（Observe）：实测全量回归门禁结果

在 Coral LLVM 24 构建目录执行：

```bash
BUILD="${BUILD:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/build}"
LLVM="${LLVM:-$HOME/work/coral/coralnpu-compiler/third_party/llvm-project}"
# 实测机布局为 /home/compiler-1/work/coral/...；你的工作区不同时先 export 这两个变量

# 1. Zvt 专项 12 项 LLVM lit 回归
"$BUILD/bin/llvm-lit" -v \
  "$LLVM/llvm/test/MC/RISCV/rvv/zvt.s" \
  "$LLVM/llvm/test/MC/RISCV/zvt-basic.s" \
  "$LLVM/llvm/test/MC/RISCV/zvt-matmul.s" \
  "$LLVM/llvm/test/CodeGen/RISCV/zvt-cpu.ll" \
  "$LLVM/llvm/test/CodeGen/RISCV/zvt-vsetvli.mir" \
  "$LLVM/llvm/test/CodeGen/RISCV/zvt-alt-fmm.ll" \
  "$LLVM/llvm/test/CodeGen/RISCV/zvt-vtse64.ll" \
  "$LLVM/llvm/test/CodeGen/RISCV/zvt-sched.mir" \
  "$LLVM/llvm/test/CodeGen/RISCV/zvt-sched-barrier.mir" \
  "$LLVM/llvm/test/CodeGen/RISCV/zvt-hazard-verifier.mir" \
  "$LLVM/llvm/test/Transforms/GVN/RISCV/zvt-vtmv-side-effects.ll" \
  "$LLVM/llvm/test/tools/llvm-mca/RISCV/coral-zvt.s"

# 2. Clang 2 项 Zvt 测试（当 CMake 配置 CLANG_INCLUDE_TESTS=OFF 时可直接用 clang -cc1 + FileCheck 执行）
RES=$("$BUILD/bin/clang" -print-resource-dir)
FEATS="-target-feature +zve32x -target-feature +zvtbase -target-feature +zvt8e -target-feature +zvti8i32mm"
"$BUILD/bin/clang" -cc1 -triple riscv32 -target-cpu coral-rv32 $FEATS -ffreestanding \
  -resource-dir "$RES" -internal-isystem "$RES/include" -O2 -emit-llvm \
  "$LLVM/clang/test/CodeGen/RISCV/zvt-builtins.c" -o - | "$BUILD/bin/FileCheck" "$LLVM/clang/test/CodeGen/RISCV/zvt-builtins.c"
"$BUILD/bin/clang" -cc1 -triple riscv32 -target-cpu coral-rv32 $FEATS -ffreestanding \
  -resource-dir "$RES" -internal-isystem "$RES/include" -fsyntax-only -verify \
  "$LLVM/clang/test/Sema/riscv-zvt-builtins.c"

# 3. 上游 RISCV MC 与 MCA 全量零回归验证
"$BUILD/bin/llvm-lit" --no-progress-bar "$LLVM/llvm/test/MC/RISCV" "$LLVM/llvm/test/tools/llvm-mca/RISCV"
```

实测结果（`compiler-1`）：
- **LLVM Zvt 专项矩阵**：`12 / 12 Passed (100.00%)`，耗时 `0.03s`；
- **Clang Zvt 前端测试**：`zvt-builtins.c`（IR + ASM `FileCheck`）与 `riscv-zvt-builtins.c`（Sema `-verify`）**2 / 2 Passed**（另 `examples/verify_examples.sh` **17 / 17 全绿**，含 `<riscv_zvt.h>` 端到端 C→ELF、预定义宏及 Sema/Feature 门禁）；
- **上游 `MC/RISCV` + `tools/llvm-mca/RISCV` 全量回归**：`936 / 936 Passed (100.00%)`，耗时 `0.84s`（其中 `MC/RISCV` 618 项 + `llvm-mca/RISCV` 318 项，含本次新增的 4 项，上游原有 932 项零退化）。

## 4. 刻意破坏实验（Break-It Lab）：验证负例门禁真的在干活

故意把 `zvt-basic.s` 里某条指令的编码最后一字节改错 1 bit，或者把 `RISCVSchedCoralZvt.td` 里 `InstRW` 中的 `VSETVLI` 临时注释掉，重跑 `llvm-lit`，确认对应测试用例会第一时间精准报 `FAIL` 并指出出错行号。

## 5. 进阶思考（Deep Dive）

- 如何利用 `llvm/utils/update_llc_test_checks.py` 自动生成并维护 `zvt-cpu.ll` 的 `CHECK` 行？手写最小 `CHECK`（如只匹配关键 Zvt 指令）与自动生成全函数 `CHECK`（匹配每条标量指令）在日常迭代中各有什么利弊？

下一节：毕业实战——新增一条 Zvt 指令的 8 步走查 + TableGen 排错手册 → [L07.2 新增指令 8 步走查与 TableGen 排错](02-add-instruction-and-tablegen-debug.md)。
