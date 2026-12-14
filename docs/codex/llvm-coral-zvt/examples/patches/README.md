# Zvt 教程参考补丁集（相对于 `6cce5bca3` + 基线 `llvm-project-0001-add-zvt-support.patch`）

本目录提供 3 个按职责拆分的原子补丁，均已在临时干净工作树上通过 `git apply --check` 与实际编译/测试验证：

| 补丁 | 规模 | 内容概要 |
| --- | --- | --- |
| `01-coral-zvt-backend-enhancements.patch` | 15 files, +596/-13 | `Zvtbase -> Zve32x` 解耦、`vtmv.v.t` GVN 副作用修复、`DecoderTableZvt32` 反汇编注册、`CORAL_RV32`（自动 `DefaultMarch`）、完整 RV32IMF+Zve32x+Zvt `CoralZvtModel`、跨块 `RISCVZvtHazardVerifier` + `ZvtRegionDAGMutation`、以及 `L05.1` VSETVLI 精度修复（`PseudoVTFMM_ALT_F8/F16` 拆分 + `isZvtZero` + `computeVLVTYPEChanges` 纯 Zvt 触发修复） |
| `02-coral-zvt-clang-builtins.patch` | 3 files, +231/-1 | Clang 23 个 Zvt C Builtins（`BuiltinsRISCV.td` + `SemaRISCV.cpp` 范围/类型校验 + `CodeGen/TargetBuiltins/RISCV.cpp` lowering） |
| `03-coral-zvt-lit-tests.patch` | 14 files, +427 | 12 项 LLVM Zvt lit 用例（MC / GVN / CodeGen / VSETVLI / Scheduler / Hazard / llvm-mca）+ 2 项 Clang Zvt 用例（CodeGen IR+ASM / Sema `-verify`） |

## 应用方式

```bash
cd "$CORAL_LLVM_SRC"
git apply /path/to/01-coral-zvt-backend-enhancements.patch
git apply /path/to/02-coral-zvt-clang-builtins.patch
git apply /path/to/03-coral-zvt-lit-tests.patch
```
