# L02.2 落地 `CORAL_RV32`、Feature 覆盖优先级与正负例验收矩阵

## 1. 现场问题（Symptom）：如何让一条 `-mcpu=coral-rv32` 精准控制 8 个 Zvt 开关？

如果 `coral-rv32` 把全部 8 个 Zvt 扩展无脑全开，那么：
- 标称只支持 INT8 的硬件会被放行 FP16/FP32 矩阵指令；
- `Zve32f` 会被悄悄打开；
- 测试无法分辨“CPU 默认开启”和“`-mattr` 显式追加”。

因此我们为 `coral-rv32` 确立**最小精确默认集**：只默认开启 CoralNPU 基础硬件必然具备的扩展（`Zve32x` + `Zvtbase` + `Zvt8e` + `Zvti8i32mm`），而把 `Zvt16e`、`Zvt64e` 与浮点 FMM 留给 `-mattr` 按需开启（或未来 `coral-rv32-f` 型号）。

## 2. 动手实现（Implementation）：在 `RISCVProcessors.td` 定义 `CORAL_RV32`

在 `llvm/lib/Target/RISCV/RISCVProcessors.td` 末尾（`// clang-format on` 之前）新增：

```tablegen
def CORAL_RV32 : RISCVProcessorModel<"coral-rv32",
                                     NoSchedModel,   // 第 6 章替换为 CoralZvtModel
                                     [Feature32Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtM,
                                      FeatureStdExtF,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZve32x,
                                      FeatureStdExtZvtbase,
                                      FeatureStdExtZvt8e,
                                      FeatureStdExtZvti8i32mm],
                                     [],
                                     "rv32imf_zicsr_zve32x">,
                  GenericTuneInfo;
```

逐字段解释：
- `Feature32Bit`：声明 RV32 处理器（不可遗漏）；
- `FeatureStdExtI / M / F / Zicsr`：CoralNPU 标量与启动代码（`csrw`/`csrs`）基线；
- `FeatureStdExtZve32x`：向量整数基线（前提是 Ch01.2 已把 `Zvtbase` 依赖从 `Zve32f` 改为 `Zve32x`）；
- `FeatureStdExtZvtbase / Zvt8e / Zvti8i32mm`：默认即具备基础 Zvt、8-bit tile 搬运与 INT8 矩阵乘；
- `GenericTuneInfo`：继承 `RISCVProcessors.td` 内置的通用 tune 元数据表项（供 `getRISCVTuneInfo` 检索）。

增量编译：

```bash
ninja -C "$LLVM_BUILD" -j 24 llc llvm-mc llvm-mca llvm-objdump
```

## 3. 底层原理（Under the Hood）：Feature 合并与覆盖优先级

当命令行同时出现 `-mcpu` 和 `-mattr` 时，`MCSubtargetInfo::InitMCProcessorInfo` 按以下严格顺序叠加：

1. **展开 `-mcpu=coral-rv32`**：打开 `Features` 列表中的所有位及其 `Implies` 传递闭包；
2. **按从左到右顺序应用 `-mattr`**：
   - `+feat`：置位该 feature 及其传递依赖；
   - `-feat`：清零该 feature **以及所有依赖它的子扩展**（例如 `-zvtbase` 会级联关闭 `zvt8e` 和 `zvti8i32mm`）。

## 4. 可观测验证（Observe）：正负例全覆盖实测

### 4.1 CPU 身份识别
```bash
llc -mtriple=riscv32 -mcpu=help 2>&1 | grep coral-rv32
# 实测输出：
#   coral-rv32          - Select the coral-rv32 processor.
```

### 4.2 正例（不写任何 `-mattr`，靠 `coral-rv32` 默认集直接汇编）
```bash
llvm-mc -triple=riscv32 -mcpu=coral-rv32 -show-encoding examples/zvt.s
# 实测输出：
# 	msetmtype	a0, a1                  # encoding: [0x57,0x70,0xb5,0x82]
# 	vtzero	mt0                             # encoding: [0x57,0x60,0xe0,0x43]
# 	vtle8	a0, (a1)                        # encoding: [0x07,0xf0,0xa5,0x12]
# 	vtmms.tvv	mt0, v8, v10            # encoding: [0xf7,0x00,0x85,0xf2]
# 	vtmv.v.t	v8, a0                          # encoding: [0x57,0x64,0xf5,0x43]
```

### 4.3 负例与按需追加矩阵

| 测试命令 | 实测结果 | 证明了什么 |
| --- | --- | --- |
| `llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=-zvtbase examples/zvt.s` | 5 条指令全部报错：分别缺 `Zvtbase` / `Zvt8e` / `Zvti8i32mm` | `-zvtbase` 正确级联关闭全部子扩展 |
| `llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=-zvti8i32mm examples/zvt.s` | 仅 `vtmms.tvv` 报错缺 `Zvti8i32mm`，其余 4 条正常通过 | 子扩展开关彼此隔离 |
| `echo 'vtle16 a0, 0(a1)' \| llvm-mc -triple=riscv32 -mcpu=coral-rv32` | 报错：`instruction requires the following: 'Zvt16e'` | 未默认开启的扩展不会误放行 |
| `echo 'vtle16 a0, 0(a1)' \| llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=+zvt16e -show-encoding` | 通过：`[0x07,0xf0,0xa5,0x32]` | `-mattr` 可在 CPU 之上按需叠加 |
| `echo 'vtfmm.tvv mt0, v8, v10' \| llvm-mc -triple=riscv32 -mcpu=coral-rv32` | 报错：`requires ... either 'Zvtf16f32mm' or 'Zvtf32f32mm'` | 浮点矩阵乘默认关闭 |

## 5. 刻意破坏实验（Break-It Lab）：验证顺序敏感性

对比以下两条命令的结果：

```bash
echo 'vtmms.tvv mt0, v8, v10' | llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=-zvtbase,+zvti8i32mm
echo 'vtmms.tvv mt0, v8, v10' | llvm-mc -triple=riscv32 -mcpu=coral-rv32 -mattr=+zvti8i32mm,-zvtbase
```

第一条会成功（后出现的 `+zvti8i32mm` 重新打开了依赖的 `zvtbase`），第二条会失败（后出现的 `-zvtbase` 级联关掉了 `zvti8i32mm`）。理解这个左右求值顺序，你在排查 CMake / Bazel 多层叠加编译参数时就能一眼定位根因。

## 6. 进阶思考（Deep Dive）

- 尝试在 `RISCVProcessors.td` 中再增加一个浮点变体 `coral-rv32-f`（多包含 `FeatureStdExtZve32f`、`FeatureStdExtZvt16e`、`FeatureStdExtZvtf16f32mm`、`FeatureStdExtZvtf32f32mm`），思考：在产品线扩展到 5 个型号时，应该如何利用 TableGen 的 `list<SubtargetFeature>` 变量和 `!listconcat` 避免复制粘贴？

下一节：把 `-mcpu=coral-rv32` 向上打通到 Clang Driver 与 ELF `.riscv.attributes` → [L02.3 Clang Driver 与 ELF 属性透传](03-clang-driver-and-elf-attributes.md)。
