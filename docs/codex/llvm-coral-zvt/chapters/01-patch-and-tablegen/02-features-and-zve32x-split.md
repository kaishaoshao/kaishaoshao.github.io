# L01.2 8 个 Zvt Feature、`Zve32f` 依赖过宽争议与 `Zve32x` 拆分

## 1. 现场问题（Symptom）：为什么纯 INT8 的 Coral CPU 被迫打开了向量浮点 `Zve32f`？

在原始补丁中，编译纯 INT8 矩阵指令（如 `vtmms.tvv`）时，观察 `llc` 生成的 ELF `.attribute 5`：

```asm
.attribute 5, "rv32i2p1_f2p2_zicsr2p0_zve32f1p0_zve32x1p0_zvl32b1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3"
```

注意里面的 **`zve32f1p0`**！明明我们的代码和硬件都是纯 INT8 矩阵核（目标串为 `rv32imf_zve32x`），编译器却把向量单精度浮点扩展 `Zve32f` 给隐式拉进来了。一旦上游自动向量化器（LoopVectorizer / SLPVectorizer）看到 `Subtarget->hasStdExtZve32f()` 为真，就会给纯标量浮点循环生成 `vfadd.vv` 等向量浮点指令——放到只有 `Zve32x` 的硬件上会直接触发 **Illegal Instruction 异常**！

## 2. 底层原理（Under the Hood）：补丁的 8 个 Feature 与依赖图

在 `llvm/lib/Target/RISCV/RISCVFeatures.td` 中，补丁定义了 8 个 `RISCVExtension` 和 2 个组合 `Predicate`：

| Feature | 规格版本 | 含义 | 补丁原始依赖 | 拆分后正确依赖 |
| --- | --- | --- | --- | --- |
| `Zvtbase` | 0.3 | 矩阵扩展基础（`mset*`/`vtmv*`/`vtzero`/`vtdiscard`/`vtle32`/`vtse32`） | `Zve32f`（**过宽**） | **`Zve32x`** |
| `Zvt8e` | 0.3 | 8-bit tile load/store（`vtle8`/`vtse8`） | `Zvtbase` | `Zvtbase` |
| `Zvt16e` | 0.3 | 16-bit tile load/store（`vtle16`/`vtse16`） | `Zvtbase` | `Zvtbase` |
| `Zvt64e` | 0.3 | 64-bit tile load/store（`vtle64`/`vtse64`） | `Zvtbase` | `Zvtbase` |
| `Zvti8i32mm` | 0.3 | INT8→INT32 矩阵乘（`vtmms.tvv`/`vtmmu.tvv`） | `Zvtbase` | `Zvtbase` |
| `Zvtf8f32mm` | 0.3 | FP8→FP32 矩阵乘（`vtfmm.alt.tvv`） | `Zvtbase` | **`Zvtbase`, `Zve32f`** |
| `Zvtf16f32mm` | 0.3 | FP16→FP32 矩阵乘（`vtfmm.tvv`/`vtfmm.alt.tvv`） | `Zvtbase` | **`Zvtbase`, `Zve32f`** |
| `Zvtf32f32mm` | 0.3 | FP32→FP32 矩阵乘（`vtfmm.tvv`） | `Zvtbase` | **`Zvtbase`, `Zve32f`** |

外加两个组合谓词，用于一条指令由多个子扩展共同使能的场景：

```tablegen
def HasZvtAnyFMM
    : Predicate<"Subtarget->hasStdExtZvtf16f32mm() || Subtarget->hasStdExtZvtf32f32mm()">,
      AssemblerPredicate<(any_of FeatureStdExtZvtf16f32mm, FeatureStdExtZvtf32f32mm),
                         "either 'Zvtf16f32mm' or 'Zvtf32f32mm'">;

def HasZvtAltFMM
    : Predicate<"Subtarget->hasStdExtZvtf8f32mm() || Subtarget->hasStdExtZvtf16f32mm()">,
      AssemblerPredicate<(any_of FeatureStdExtZvtf8f32mm, FeatureStdExtZvtf16f32mm),
                         "either 'Zvtf8f32mm' or 'Zvtf16f32mm'">;
```

**注意 `Predicate` 与 `AssemblerPredicate` 的双轨机制**：
- `Predicate<"...">` 是 C++ 字符串，给 **SelectionDAG / CodeGen** 使用；
- `AssemblerPredicate<(any_of ...), "...">` 给 **MC AsmParser** 使用，第二个字符串就是报错信息 `error: instruction requires the following: ...` 的来源！

## 3. 动手实现（Implementation）：收窄 `Zvtbase` 依赖

修改 `llvm/lib/Target/RISCV/RISCVFeatures.td`：

```tablegen
def FeatureStdExtZvtbase
    : RISCVExtension<0, 3, "RISC-V Vector Matrix Extension Base",
                     [FeatureStdExtZve32x]>;

// 仅当启用浮点矩阵乘扩展时，才隐式要求 Zve32f
def FeatureStdExtZvtf8f32mm
    : RISCVExtension<0, 3, "RISC-V Vector Matrix Extension FP8-FP32 Matrix Multiply",
                     [FeatureStdExtZvtbase, FeatureStdExtZve32f]>;

def FeatureStdExtZvtf16f32mm
    : RISCVExtension<0, 3, "RISC-V Vector Matrix Extension FP16-FP32 Matrix Multiply",
                     [FeatureStdExtZvtbase, FeatureStdExtZve32f]>;

def FeatureStdExtZvtf32f32mm
    : RISCVExtension<0, 3, "RISC-V Vector Matrix Extension FP32-FP32 Matrix Multiply",
                     [FeatureStdExtZvtbase, FeatureStdExtZve32f]>;
```

这一改动一举两得：
1. 纯 INT8 组合（`Zvtbase + Zvt8e + Zvti8i32mm`）不再污染 `Zve32f`，与 CoralNPU `rv32imf_zve32x` 硬件严丝合缝；
2. 已有开启 `+zvtf16f32mm` / `+zvtf32f32mm` 的测试（如 `llvm/test/MC/RISCV/rvv/zvt.s`）依然会自动拉入 `Zve32f`，**100% 向后兼容**。

## 4. 可观测验证（Observe）：核对 ELF 属性与正负例

重新编译 `llc` / `llvm-mc` 后对比 `.attribute 5`：

```bash
# 仅开 INT8 Zvt：属性中含 zve32x1p0，不含 zve32f
llc -mtriple=riscv32 -mattr=+zvtbase,+zvt8e,+zvti8i32mm \
  -filetype=asm examples/demo.ll -o - | grep '\.attribute'

# 加开 FP32 Zvt：属性中自动出现 zve32f1p0
llc -mtriple=riscv32 -mattr=+zvtbase,+zvtf32f32mm \
  -filetype=asm examples/demo.ll -o - | grep '\.attribute'
```

## 5. 刻意破坏实验（Break-It Lab）：验证 Implies 传递性

如果命令写成 `-mattr=+zvti8i32mm,-zvtbase`，会发生什么？

```bash
llvm-mc -triple=riscv32 -mattr=+zvti8i32mm,-zvtbase examples/zvt.s
```

在 LLVM 的 `SubtargetFeature` 传递闭包规则里，**显式关闭（`-zvtbase`）会级联关闭所有依赖它的子扩展**（`Zvt8e`、`Zvti8i32mm` 等也会一并被关掉）！因此 `msetmtype`、`vtle8`、`vtmms.tvv` 会分别精确报出缺少 `Zvtbase`、`Zvt8e`、`Zvti8i32mm`。

## 6. 进阶思考（Deep Dive）

- `RISCVExtension<0, 3, ...>` 与 `RISCVExperimentalExtension<0, 3, ...>` 在 LLVM RISCV 后端里有何区别？如果将 Zvt 提交到 LLVM 上游社区，未批准（unratified）的 draft v0.3 扩展是否必须使用 `RISCVExperimentalExtension`（要求用户在 `-march` 显式加 `experimental-zvtbase`）？

下一节：逐位解剖指令编码并修复反汇编表 → [L01.3 位域编码与反汇编注册](03-instructions-encoding-and-disasm.md)。
