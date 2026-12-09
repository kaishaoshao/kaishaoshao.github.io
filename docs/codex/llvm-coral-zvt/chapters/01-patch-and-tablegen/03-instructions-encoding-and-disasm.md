# L01.3 位域编码、`nf` 复用、`alt` 位与 `RISCVDisassembler` 反汇编注册

## 1. 现场问题（Symptom）：为什么能汇编出 `.o`，却反汇编不回来？

如果只应用原始的 9 文件补丁，运行编码再反汇编回读：

```bash
llvm-mc -triple=riscv32 -mattr=+zvtbase,+zvti8i32mm -filetype=obj examples/zvt.s -o /tmp/zvt.o
llvm-objdump -d --mattr=+zvtbase,+zvti8i32mm /tmp/zvt.o
```

你会发现 `llvm-mc` 顺利产出了 `.o`，但 `llvm-objdump -d` 却把 Zvt 指令解成了 `<unknown>` 或非法字！原因我们在 L01.1 已经从 `.inc` 里看到了：`RISCVInstrInfoZvt.td` 把所有指令放进了 `let DecoderNamespace = "Zvt"`，生成的 `DecoderTableZvt32` 从未被挂进反汇编器的查找列表。

## 2. 底层原理（Under the Hood）：按位域解剖 4 组指令编码

### 2.1 配置族（OP-V, `funct3 = OPCFG`）

- `msetmtype rs1, rs2`：`Inst{31-25} = 0b1000001`，`Inst{24-20} = rs2`，`Inst{19-15} = rs1`，`Inst{11-7} = 0b00000`。
- `msettn/msettm/msettk rd, rs1`：`Inst{31-25} = 0b1000010`，`Inst{24-20}` 分别编码 `00000`/`00001`/`00010`。

### 2.2 矩阵乘族（`ZvtMatmul`，OP-VE `0b1110111`）

```tablegen
class ZvtMatmul<bits<3> funct3, bit alt, RegisterClass vr_class, string opcodestr>
    : RVInst<(outs), (ins TR:$rd, vr_class:$vs2, vr_class:$vs1),
             opcodestr, "$rd, $vs2, $vs1", [], InstFormatR> {
  bits<5> vs2;
  bits<5> vs1;
  bits<4> rd;

  let Inst{31-26} = 0b111100;
  let Inst{25}    = 1;          // vm
  let Inst{24-20} = vs2;
  let Inst{19-15} = vs1;
  let Inst{14-12} = funct3;     // 000 = 整数 (vtmmu/vtmms), 001 = 浮点 (vtfmm/vtfmm.alt)
  let Inst{11-8}  = rd;         // 4-bit tile 号 (mt0-mt15)
  let Inst{7}     = alt;        // 关键：整数中 0=unsigned(vtmmu), 1=signed(vtmms); 浮点中 0=标准, 1=alt
  let Inst{6-0}   = OPC_OP_VE.Value;
}
```

> **常见混淆点（MC 层 vs Pseudo 层寄存器类）**：
> 在 `RISCVInstrInfoZvt.td` 的 MC 层定义中，`VTMMU_TVV`、`VTMMS_TVV`、`VTFMM_TVV`、`VTFMM_ALT_TVV` 四个真实指令传给 `ZvtMatmul` 的 `vr_class` **全都是 `VR`**（因为汇编语法上只看向量寄存器编号 `v0`-`v31`）。真正按精度区分寄存器组的，是 CodeGen 层的 **Pseudo**：
> - `PseudoVTMMU_TVV` / `PseudoVTMMS_TVV` → `VR`（LMUL=1）
> - `PseudoVTFMM_F16_TVV` → `VRM2`（LMUL=2）
> - `PseudoVTFMM_F32_TVV` / `PseudoVTFMM_ALT_TVV` → `VRM4`（LMUL=4）

### 2.3 Tile 访存族（`ZvtTileMemOp`，复用 `nf` 作为 EEW！）

```tablegen
let Inst{31-29} = nf;           // 注意：000/001/010/011 分别代表 EEW=8/16/32/64，不是分段数！
let Inst{28}    = 1;            // mew = 1
let Inst{27-26} = MOPLDUnitStride.Value;
let Inst{25}    = 1;            // vm = 1
let Inst{24-20} = rs2;          // tile 索引 GPR
let Inst{19-15} = rs1;          // 内存基址 GPR
let Inst{14-12} = 0b111;        // width
let Inst{6-0}   = opcode.Value; // LOAD-FP (0x07) 或 STORE-FP (0x27)
```

### 2.4 17 条实测黄金字节表（全书 MC 回归基准）

| 组 | 指令 | 小端编码字节 | 32-bit 指令字 |
| --- | --- | --- | --- |
| 配置 | `msetmtype a0, a1` | `57 70 b5 82` | `0x82b57057` |
| 配置 | `msettn a0, a1` | `57 f5 05 84` | `0x8405f557` |
| 配置 | `msettm a0, a1` | `57 f5 15 84` | `0x8415f557` |
| 配置 | `msettk a0, a1` | `57 f5 25 84` | `0x8425f557` |
| 移动 | `vtmv.v.t v8, a0` | `57 64 f5 43` | `0x43f56457` |
| 移动 | `vtmv.t.v a0, v8` | `57 60 85 5e` | `0x5e856057` |
| 生命周期 | `vtzero mt2` | `57 62 e0 43` | `0x43e06257` |
| 生命周期 | `vtdiscard` | `57 60 c0 43` | `0x43c06057` |
| 访存 | `vtle8 a0, 0(a1)` / `vtse8` | `07 f0 a5 12` / `27 f0 a5 12` | `0x12a5f007` / `0x12a5f027` |
| 访存 | `vtle16 a0, 0(a1)` / `vtse16` | `07 f0 a5 32` / `27 f0 a5 32` | `0x32a5f007` / `0x32a5f027` |
| 访存 | `vtle32 a0, 0(a1)` / `vtse32` | `07 f0 a5 52` / `27 f0 a5 52` | `0x52a5f007` / `0x52a5f027` |
| 访存 | `vtle64 a0, 0(a1)` / `vtse64` | `07 f0 a5 72` / `27 f0 a5 72` | `0x72a5f007` / `0x72a5f027` |
| 矩阵乘 | `vtmms.tvv mt0, v8, v10` | `f7 00 85 f2` | `0xf28500f7` |
| 矩阵乘 | `vtmmu.tvv mt1, v8, v10` | `77 01 85 f2` | `0xf2850177` |
| 矩阵乘 | `vtfmm.tvv mt0, v8, v10` | `77 10 85 f2` | `0xf2851077` |
| 矩阵乘 | `vtfmm.alt.tvv mt1, v8, v10` | `f7 11 85 f2` | `0xf28511f7` |

## 3. 动手实现（Implementation）：注册 `DecoderTableZvt32`

打开 `llvm/lib/Target/RISCV/Disassembler/RISCVDisassembler.cpp`，在 `DecoderList32[]` 开头加上 2 行：

```cpp
static constexpr DecoderListEntry DecoderList32[]{
    {DecoderTableZvt32, {RISCV::FeatureStdExtZvtbase},
     "Coral Zvt matrix extension"},
    // Vendor Extensions
    {DecoderTableXCV32, XCVFeatureGroup, "CORE-V extensions"},
    ...
```

增量构建 `llvm-objdump` 后，解码器在检测到 Subtarget 开启 `FeatureStdExtZvtbase` 时，就会先尝试用 `DecoderTableZvt32` 解码，再回退到标准表。

## 4. 可观测验证（Observe）：编码与反汇编双向闭环

```bash
llvm-mc -triple=riscv32 -mcpu=coral-rv32 -filetype=obj examples/zvt.s -o /tmp/zvt.o
llvm-objdump -d --mcpu=coral-rv32 /tmp/zvt.o
```

实测输出：

```text
00000000 <.text>:
       0: 82b57057     	msetmtype	a0, a1
       4: 43e06057     	vtzero	mt0
       8: 12a5f007     	vtle8	a0, (a1)
       c: f28500f7     	vtmms.tvv	mt0, v8, v10
      10: 43f56457     	vtmv.v.t	v8, a0
```

## 5. 刻意破坏实验（Break-It Lab）：手工二进制拆位核对

拿 `vtmms.tvv mt0, v8, v10` 的小端字节 `f7 00 85 f2` 还原成 32 位大端字 `0xf28500f7`：

```text
二进制：111100  1  01000  01010  000  0000  1  1110111
位域：  [31:26] 25 [24:20][19:15][14:12][11:8] 7  [6:0]
含义：  funct6  vm vs2=v8 vs1=v10 funct3 rd=0 alt opcode
数值：  111100  1  8      10      000    0     1   0x77 (OP-VE)
```

注意 bit `[7] = 1`（`alt=1`）：在整数矩阵乘里，`alt=1` 表示有符号 `vtmms.tvv`，`alt=0` 表示无符号 `vtmmu.tvv`。如果误写成 `alt=0`，你汇编出的机器码实际上变成了无符号乘法 `vtmmu.tvv`！

## 6. 进阶思考（Deep Dive）

- `DecoderList32[]` 中把 `DecoderTableZvt32` 放在标准 `DecoderTable32` 之前有什么潜在风险？如果未来某个标准扩展占用了与 Zvt 相同的 `mew=1` 或 `OP-VE` 空间，且用户同时开启了两者，解码顺序会如何影响反汇编结果？

下一节：深入 Intrinsic 内存属性，并亲手复现补丁里一个真实的 GVN 静默错编漏洞 → [L01.4 Intrinsic 内存属性与 GVN 漏洞实验](04-intrinsics-side-effects-and-gvn-lab.md)。
