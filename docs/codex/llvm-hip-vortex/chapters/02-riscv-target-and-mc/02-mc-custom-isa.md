# L02.2 MC 编解码全链路：CUSTOM0/1 指令集与 DecoderNamespace

LLVM 的 MC（Machine Code）层负责**汇编解析 → 二进制编码发射 → 对象反汇编**。改动 `RISCVInstrInfoXVortex.td` 后，`llvm-tblgen` 会重新生成四份核心表，出问题时按这四份表精准定位：
- `RISCVGenAsmMatcher.inc`：汇编文本助记符与操作数匹配（含 feature 谓词拦截）；
- `RISCVGenMCCodeEmitter.inc`：把 `MCInst` 编码成 32 位机器字；
- `RISCVGenDisassemblerTables.inc`：把 32 位机器字解码成 `MCInst`（按 `DecoderNamespace` 隔离）；
- `RISCVGenAsmWriter.inc`：把 `MCInst` 打印回汇编文本。

## 一、核心设计决策：为什么必须独立 `DecoderNamespace = "XVortex"`

RISC-V 的 `OPC_CUSTOM_0 (0x0b)` 编码空间被 CORE-V、XThead、SiFive、SpacemiT 等十几个厂商扩展同时复用。如果把 Vortex 指令放进默认解码命名空间，`llvm-tblgen` 编译 `RISCVGenDisassemblerTables.inc` 时会直接报 **Decoding conflict**，或者在反汇编普通二进制时随机错认成 `vx_*`。

因此所有 Vortex 指令统一声明 `DecoderNamespace = "XVortex"`，并在 `RISCVDisassembler.cpp` 的 `DecoderList32[]` 中绑定同一组 `FeatureBitset`：

```cpp
// llvm/lib/Target/RISCV/Disassembler/RISCVDisassembler.cpp（已合入 0d3d3fcd2）
static constexpr FeatureBitset XVortexGroup = {RISCV::FeatureVendorXVortex};

static constexpr DecoderListEntry DecoderList32[]{
    // ... 其他 Vendor Extensions ...
    {DecoderTableXVortex32, XVortexGroup, "Vortex simt extensions"},
    // Standard Extensions ...
};
```

**铁律**：`Predicates = [HasVendorXVortex]` 与 `XVortexGroup = {RISCV::FeatureVendorXVortex}` 必须使用同一个 feature。否则会出现“能汇编但反汇编不出来”或“关掉 `-mattr=-xvortex` 还能反汇编”的分裂行为。

## 二、全套核心 Vortex 自定义指令的 TableGen 定义

目前 `dev/vortex` 提交 `0d3d3fcd2` 已合入 `VX_TMC`；把 [L00.2](../00-hardware-and-boot/02-isa-csr-and-ipdom.md) 核对过的全套核心指令统一收口到 `llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td`（其中 `VX_TMC` 已合入，其余为拟补齐代码，均已在 `RISCVInstrInfo.td` 末尾 `include "RISCVInstrInfoXVortex.td"`）：

```tablegen
// llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td
let Predicates = [HasVendorXVortex], DecoderNamespace = "XVortex" in {

// ---- funct7 = 0b0000000: Warp 控制与同步 ----
let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in {
  // funct3 = 0: vx_tmc rs1
  def VX_TMC : RVInstR<0b0000000, 0b000, OPC_CUSTOM_0,
                       (outs), (ins GPR:$rs1), "vx_tmc", "$rs1"> {
    let rd = 0;
    let rs2 = 0;
  }

  // funct3 = 2: vx_split rd, rs1 (rs2=0) / vx_split_n rd, rs1 (rs2=1)
  def VX_SPLIT : RVInstR<0b0000000, 0b010, OPC_CUSTOM_0,
                         (outs GPR:$rd), (ins GPR:$rs1),
                         "vx_split", "$rd, $rs1"> {
    let rs2 = 0;
  }
  def VX_SPLIT_N : RVInstR<0b0000000, 0b010, OPC_CUSTOM_0,
                           (outs GPR:$rd), (ins GPR:$rs1),
                           "vx_split_n", "$rd, $rs1"> {
    let rs2 = 1;
  }

  // funct3 = 3: vx_join rs1
  def VX_JOIN : RVInstR<0b0000000, 0b011, OPC_CUSTOM_0,
                        (outs), (ins GPR:$rs1), "vx_join", "$rs1"> {
    let rd = 0;
    let rs2 = 0;
  }

  // funct3 = 5: vx_pred rs1, rs2 (rd=0) / vx_pred_n rs1, rs2 (rd=1)
  // 核对 decode.cpp:1028 & wctl_unit.cpp:42：按 rs1 & 1 (或取反) 收缩 tmask，
  // 若全假则自动回落到 rs2；用于 L04.3 的 divergent 循环掩码降级！
  def VX_PRED : RVInstR<0b0000000, 0b101, OPC_CUSTOM_0,
                        (outs), (ins GPR:$rs1, GPR:$rs2),
                        "vx_pred", "$rs1, $rs2"> {
    let rd = 0;
  }
  def VX_PRED_N : RVInstR<0b0000000, 0b101, OPC_CUSTOM_0,
                          (outs), (ins GPR:$rs1, GPR:$rs2),
                          "vx_pred_n", "$rs1, $rs2"> {
    let rd = 1;
  }

  // funct3 = 7: vx_wsync
  def VX_WSYNC : RVInstR<0b0000000, 0b111, OPC_CUSTOM_0,
                         (outs), (ins), "vx_wsync", ""> {
    let rd = 0;
    let rs1 = 0;
    let rs2 = 0;
  }
}

// funct3 = 4: vx_bar rs1, rs2 —— 注意同时设 mayLoad=1, mayStore=1 充当机器层内存屏障！
let hasSideEffects = 1, mayLoad = 1, mayStore = 1 in {
  def VX_BAR : RVInstR<0b0000000, 0b100, OPC_CUSTOM_0,
                       (outs), (ins GPR:$rs1, GPR:$rs2),
                       "vx_bar", "$rs1, $rs2"> {
    let rd = 0;
  }
}

// ---- funct7 = 0b0000001: Warp 级投票与 Shuffle（注意 funct7=1，绝不可写成 0） ----
let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in {
  class VXVoteInst<bits<3> funct3, string opcodestr>
      : RVInstR<0b0000001, funct3, OPC_CUSTOM_0,
                (outs GPR:$rd), (ins GPR:$rs1), opcodestr, "$rd, $rs1"> {
    let rs2 = 0;
  }
  def VX_VOTE_ALL    : VXVoteInst<0b000, "vx_vote_all">;
  def VX_VOTE_ANY    : VXVoteInst<0b001, "vx_vote_any">;
  def VX_VOTE_UNI    : VXVoteInst<0b010, "vx_vote_uni">;
  def VX_VOTE_BALLOT : VXVoteInst<0b011, "vx_vote_ballot">;

  // funct3 = 4..7: Warp 内跨 lane 洗牌（rs1=src_val, rs2=packed {mask[17:12], cval[11:6], bval[5:0]}）
  class VXShflInst<bits<3> funct3, string opcodestr>
      : RVInstR<0b0000001, funct3, OPC_CUSTOM_0,
                (outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2),
                opcodestr, "$rd, $rs1, $rs2">;
  def VX_SHFL_UP   : VXShflInst<0b100, "vx_shfl_up">;
  def VX_SHFL_DOWN : VXShflInst<0b101, "vx_shfl_down">;
  def VX_SHFL_BFLY : VXShflInst<0b110, "vx_shfl_bfly">;
  def VX_SHFL_IDX  : VXShflInst<0b111, "vx_shfl_idx">;
}

} // Predicates = [HasVendorXVortex], DecoderNamespace = "XVortex"
```

注意两个极其重要的 TableGen 细节：
1. `VX_BAR` 显式设置了 `mayLoad = 1, mayStore = 1`（而不仅仅是 `hasSideEffects = 1`），防止 MIR 调度器把共享内存的 `lw`/`sw` 跨过 `vx_bar` 乱序重排；
2. 每条指令中未在 `(outs)`/`(ins)` 绑定的固定字段（如 `rd = 0`、`rs2 = 0`、`rs2 = 1`）都显式赋值，防止编码位段未初始化。

### 本节完整补丁清单与构建单测命令

| 序号 | 文件路径 | 修改要点 |
|---|---|---|
| 1 | `llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td` | 写入上述 `VX_*` 指令定义（含 `VX_VOTE_*` 与 `VX_SHFL_*`） |
| 2 | `llvm/lib/Target/RISCV/RISCVInstrInfo.td` | 在末尾供应商扩展 include 区确认存在 `include "RISCVInstrInfoXVortex.td"` |
| 3 | `llvm/lib/Target/RISCV/Disassembler/RISCVDisassembler.cpp` | 在 `DecoderList32[]` 注册 `{DecoderTableXVortex32, XVortexGroup, ...}` |
| 4 | `llvm/test/MC/RISCV/xvortex-valid.s` / `xvortex-invalid.s` | 写入编码、反汇编往返与 `-mattr=-xvortex` 负例（可参考 [`examples/l02/xvortex-mc.s`](../../examples/l02/xvortex-mc.s)） |

增量构建并单跑 MC 回归：

```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 \
  --target llvm-mc llvm-objdump llc clang FileCheck

/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/llvm/test/MC/RISCV/xvortex-valid.s \
  /home/kaikai/vortex-word/llvm-project/llvm/test/MC/RISCV/xvortex-invalid.s
```

## 三、四类 MC `lit` 回归测试与首个设备对象 `store42.o`

> **这份夹具是逐条解锁的。** 本地 `dev/vortex` 目前只合入 `VX_TMC`，所以把 `examples/l02/xvortex-mc.s` 直接交给今天的 `llvm-mc`，会在第 13 行的 `vx_split t0, a0` 处报错停下。这不是环境问题：补齐本节 4 个文件（`RISCVInstrInfoXVortex.td`、`RISCVInstrInfo.td` 的 include、`RISCVDisassembler.cpp` 的注册、两份 `lit` 夹具）并重建后，整段才会通过。


正反例 `lit` 测试（`llvm/test/MC/RISCV/xvortex-valid.s` 与 `xvortex-invalid.s`）：

```asm
# llvm/test/MC/RISCV/xvortex-valid.s
# RUN: llvm-mc %s -triple=riscv64 -mattr=+xvortex -show-encoding \
# RUN:   | FileCheck -check-prefixes=CHECK-ASM %s
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+xvortex < %s \
# RUN:   | llvm-objdump --mattr=+xvortex -d - \
# RUN:   | FileCheck -check-prefixes=CHECK-DIS %s

vx_tmc a0
# CHECK-ASM: vx_tmc a0 # encoding: [0x0b,0x00,0x05,0x00]
# CHECK-DIS: vx_tmc a0

vx_split t0, a0
# CHECK-ASM: vx_split t0, a0 # encoding: [0x8b,0x22,0x05,0x00]
# CHECK-DIS: vx_split t0, a0

vx_join t0
# CHECK-ASM: vx_join t0 # encoding: [0x0b,0xb0,0x02,0x00]
# CHECK-DIS: vx_join t0

vx_vote_all a0, a1
# CHECK-ASM: vx_vote_all a0, a1 # encoding: [0x0b,0x85,0x05,0x02]
# CHECK-DIS: vx_vote_all a0, a1
```

```asm
# llvm/test/MC/RISCV/xvortex-invalid.s
# RUN: not llvm-mc -triple=riscv64 -mattr=-xvortex < %s 2>&1 \
# RUN:   | FileCheck -check-prefix=CHECK-NOEXT %s
# RUN: not llvm-mc -triple=riscv64 -mattr=+xvortex < %s 2>&1 \
# RUN:   | FileCheck -check-prefix=CHECK-BADOP %s

vx_tmc a0
# CHECK-NOEXT: instruction requires the following: 'XVortex'

vx_tmc 1
# CHECK-BADOP: invalid operand for instruction
```

最后用新 Clang + `llc` 生成第 3 章要用的首个设备对象 `store42.o`（2026-11-23 已在 `dev/vortex` 实测通过）：

```bash
root=/home/kaikai/vortex-word
docs=/home/kaikai/private/kaishaoshao.github.io/docs/codex/llvm-hip-vortex
llvm_bin="$root/build/llvm/bin"
out=$(mktemp -d)
"$llvm_bin/clang" -cc1 -triple riscv64-unknown-elf -target-cpu vortex \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-feature +zicsr -target-feature +zifencei -target-feature +zicond -target-feature +xvortex \
  -target-abi lp64d -x hip -fcuda-is-device -emit-llvm -O2 \
  "$docs/examples/l03/store42.hip" -o "$out/store42.ll"
"$llvm_bin/llc" -mtriple=riscv64 -mcpu=vortex -target-abi=lp64d \
  -filetype=obj "$out/store42.ll" -o "$out/store42.o"
"$llvm_bin/llvm-readelf" -h -A "$out/store42.o"
"$llvm_bin/llvm-objdump" -d "$out/store42.o"
```

反汇编里可见 `_Z7store42Pi` 由 `li a1, 42` + `sw a1, 0(a0)` + `ret` 完成，ELF attributes 含 `lp64d` 与 `xvortex1p0`。

## 常见反例

| 反例 | 现象 | 为什么危险 |
|---|---|---|
| 照抄参考旧工具的宽松解码 | `-mattr=-xvortex` 仍能编 `vx_tmc` | feature 门控形同虚设 |
| 忘记给 `VX_SPLIT` 固定 `let rs2 = 0;` | 编码位段随机或与 `VX_SPLIT_N` 冲突 | 反汇编与硬件行为错乱 |
| 忘记 `hasSideEffects = 1` | `-O2` 下指令被 DCE 删掉 | 掩码或屏障悄悄消失 |

## 这一节的产出

- `RISCVInstrInfoXVortex.td` 全套核心指令定义、`lit` 正反例、以及可用于第 3 章的 `store42.o`。

---

[上一节 · L02.1](01-cpu-feature-and-kernel-attr.md) · [本章目录](README.md) · [下一节 · L02.3](03-intrinsic-builtin-isel.md)
