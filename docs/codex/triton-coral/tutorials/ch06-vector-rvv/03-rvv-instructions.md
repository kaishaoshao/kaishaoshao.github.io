# 6.3 节：把设备指令证据纳入向量阶段的累计验收

## 1. 这节课做什么

本节把第 6 章的向量化能力纳入正式累计验收（对应 `run_stage.py --stage S5`），重点解决一个常见误区：**只看输出数值正确，不足以证明后端真的跑在了 RVV 向量单元上**（因为回退成标量循环也能算出相同数字）。

因此本节同时验证三类证据：
1. **源码 → TTIR / Vector IR 证据**：确认 `tt.reduce` / `tt.scan` 的 `combine` 区域、归约轴与有效长度完整保留，且 `RVVVectorizePipeline.cpp` 产出的 LLVM IR 包含向量运算或合法的 RVV 叶调用。
2. **同一份 ELF 的多 VLEN 不变性（VLA 验收）**：用**同一份静态 RV32V ELF** 分别在 `VLEN=128` 和 `VLEN=256` 两种硬件宽度下运行，验证无需重编译且结果逐位一致。
3. **反汇编与执行轨迹 PC 证据**：检查实际执行过的 PC 区间是否真正命中 RVV 计算指令，而非仅有一次无用的 `vsetvli`。

### 必查 RVV 指令证据清单

在反汇编文件 `rvv.dis` 与设备执行轨迹中，不同算子必须对应命中下表中的关键 RVV 1.0 指令：

| 算子类别 | 必查核心 RVV 指令 | 语义核对要点 |
| --- | --- | --- |
| 动态 VL 分段控制 | `vsetvli` | 每轮按剩余有效元素数 `n` 动态更新 `vl`，保证尾块不越界 |
| 向量访存 | `vle32.v` / `vse32.v` | 仅访问 `[0, vl)` 有效元素；带空洞掩码时可见 `.t` 掩码后缀（`v0.t`） |
| 整数归约（`sum` / `max`） | `vredsum.vs` / `vredmax.vs` | 跨分段通过 `vmv.s.x` / `vmv.x.s` 传递标量种子 `acc` |
| 前缀扫描（`cumsum`） | `vslideup.vx` + `vadd.vv` + `vslidedown.vx` | 段内 Hillis-Steele 倍增滑移相加，段末用 `vslidedown(..., vl - 1)` 提取跨段 `carry` |
| 并列最左 `argmax` | `vredmax.vs` +（`vmseq.vx`/`vfirst.m` 或标量扫描） | 输入全为 `INT32_MIN` 或存在多个相同最大值时，必须稳定返回**最左索引** |

## 2. 编译、运行并检查指令

### A. 跑通参考 RVV 套件（同一 ELF 覆盖 VLEN=128 与 VLEN=256）

按 [统一命令](../../README.md#第-6-到-9-章参考测试) 设置环境，然后执行：

```bash
"$py" -B "$examples/ch06/run.py" --sdk "$sdk" --out "$out" --qemu "$qemu_rvv"
```

> **QEMU 版本提示**：`qemu_rvv` 需支持 RVV 1.0 与可配 `VLEN`（已验证 QEMU 7.2+；部分旧 WSL 默认的 QEMU 6.2 在 `-cpu rv32,v=true` 时不支持 RVV 1.0）。

脚本使用**同一份 ELF** 分别配置 `VLEN=128` 与 `VLEN=256` 共执行 22 组检查（含尾块保护字校验），通过时打印：
```text
PASS ch06: 22 RV32/QEMU checks, VLEN 128 and 256
```

随后检查生成的反汇编与报告：

```bash
grep -E "vsetvli|vredsum\.vs|vredmax\.vs|vslideup\.vx|vslidedown\.vx" "$out/rvv.dis"
cat "$out/summary.json"
```

### B. 顺手验证 6.1 节 MLIR Vector IR → RV32V 汇编（`llc` 快速自检）

把 [6.1 节](01-vlen-vectorization.md) 生成的 `masked-copy-llvm.mlir` 翻译成 LLVM IR 并用锁定 SDK 的 `llc` 观察实际生成的 RVV 指令：

```bash
"$CORAL_LLVM_BUILD/bin/mlir-translate" --mlir-to-llvmir   "$CORAL_TEST_OUT/masked-copy-llvm.mlir" -o "$CORAL_TEST_OUT/masked-copy.ll"

"$CORAL_LLVM_BUILD/bin/llc" -mtriple=riscv32-unknown-elf   -mattr=+m,+f,+zve32x,+zvl128b -O2   "$CORAL_TEST_OUT/masked-copy.ll" -o - | grep -E "vset|vle|vse|vmv"
```

### C. 无需 RVV QEMU 的独立编码与 C++ 编译自检（Ubuntu/WSL QEMU 6.2 推荐）

如果宿主机默认安装的 `qemu-riscv32` 低于 7.2（不支持 `-cpu rv32,v=true`），可以直接运行本节配套的零依赖验证脚本 [examples/ch06/check_rvv_codegen.py](../../examples/ch06/check_rvv_codegen.py)，它会一次完成三项实测：
1. 用锁定 LLVM 24 SDK 把 [collectives.c](../../examples/ch06/collectives.c) 交叉编译成 `rv32imf_zve32x_zvl128b` 目标文件，并用 `llvm-objdump` 逐条核对 7 种 RVV 1.0 必查指令计数；
2. 把 [RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp) 针对锁定 LLVM 24 MLIR 头文件编译成真实 `.o` 目标文件，保证 C++ API 零退化；
3. 将一段 16 元素 `vector<4xf32>` 加法经 `mlir-opt --convert-scf-to-cf --expand-strided-metadata --convert-to-llvm` + `mlir-translate` + `llc -mattr=+m,+f,+zve32f,+zvl128b` 降成真实 RV32V 汇编并断言生成 `vsetivli` / `vle32.v` / `vfadd.vv` / `vse32.v`。

```bash
python3 -B docs/codex/triton-coral/examples/ch06/check_rvv_codegen.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}"
```

实测预期输出：

```text
PASS ch06 RVV codegen: vsetvli=4, vle32.v=4, vse32.v=1, vredsum.vs=1, vredmax.vs=2, vslideup.vx=1, vslidedown.vx=1; RVVVectorizePipeline.o=47504B; MLIR->RV32V(vfadd.vv)=OK
```

### D. 在你的 `triton-coral` 仓库中动手接入 RVV 管线清单

当你在自己的 `triton-coral` 练习仓库推进到第 6 章时，按以下 4 步即可把上述 RVV 能力接入正式主线：

1. **拷贝文件**：把 `examples/ch06/RVVVectorizePipeline.cpp` 放入 `third_party/coral/lib/TritonCoralToLLVM/`，把 `examples/ch06/collectives.c` 放入 `third_party/coral/backend/runtime/`。
2. **更新 `third_party/coral/lib/TritonCoralToLLVM/CMakeLists.txt`**：在 `add_triton_library(TritonCoralToLLVM ...)` 中加入 `RVVVectorizePipeline.cpp`，并在 `LINK_LIBS` 补充 `MLIRVectorTransforms`、`MLIRVectorToSCF`、`MLIRVectorToLLVM`、`MLIRVectorToLLVMPass`（注意 LLVM 24 将 Pass 入口与转换模式拆在后两个库中）。
3. **更新 `third_party/coral/triton_coral.cc`**：向 Python 暴露 `coral.passes.add_rvv_to_llvmir(pm, vlen_bits=128, scalable=False)`，在 `backend/compiler.py` 中根据 `CoralOptions.enable_rvv` 切换 `add_rvv_to_llvmir`，并按 [6.1 节](01-vlen-vectorization.md#35-接入-coral-后端startscompilerpy-与-standardpipeline-升级) 启用 `start.S` 中的 `mstatus.VS = 0x6600`。
4. **验证编译与反汇编**：执行 `cmake --build build/coral-llvm24 --target triton -j12` 后，用 `llvm-objdump -d --mattr=+m,+f,+zve32x,+zvl128b` 检查导出的 ELF 包含 `vsetvli` 与向量算术/归约指令。

## 3. 正式设备累计门禁（G5）

正式后端接通 [RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp) 与 Coral 设备适配器后，执行完整累计回归（同时回归第 2–5 章标量/Block/JIT/结构化用例）：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S5 --cumulative   --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g5"
```

### 通过标准

- `S5.reduce_sum.n1000`、`S5.argmax.n5`、`S5.scan.jit` 等全部用例数值与保护字 100% 通过。
- 对 `signed sum` / `max` 保存同一装载 ELF 的反汇编和真实指令轨迹：执行 PC 必须落在当前 launch 区间，且能反向映射到 `.text` 可执行段的实际 RVV 机器码（详见 [证据协议](../../README.md#真实执行适配器协议版本2)）。
- 仅出现 `vsetvli` 配置指令但无实际向量计算指令不予通过。

完成向量阶段验收后，下一章进入 Coral 专用矩阵扩展 Zvt：[7.1 节：提供 Coral 真实 dot 形状和类型契约](../ch07-matrix-zvt/01-dot-contract.md)。
