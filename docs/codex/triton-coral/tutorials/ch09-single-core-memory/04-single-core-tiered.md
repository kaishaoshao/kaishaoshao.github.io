# 9.4 节：先让一核完整搬入、计算并写回

## 1. 这节课做什么

`S7-04` 用真实的标准 Triton `block_add` 生成 core0 镜像。PicoRV32 根据序列化计划沿 `HBF → 3D DRAM → DTCM → 3D DRAM` 搬运。前置是已经完成 [第 8 章](../ch08-single-core-coverage/02-single-core-acceptance.md) 的单核能力验收。

## 2. 生成计划与设备镜像

按 [统一命令](../../tutorial.md#第-6-到-9-章参考测试) 设置环境，再运行：

```bash
"$py" -B "$examples/ch09/run.py" --sdk "$sdk" --coralnpu "$workspace/coralnpu" --out "$out"
```

| 产物 | 用途 |
| --- | --- |
| `block-add.ttir`、`block-add.ll`、`block-add.elf` | 真实 Triton 输入，经第 4 章的受限 lowering 生成 v2 kernel。 |
| `plan.json`、`plan.inc`、`hbf-input.bin` | 设备任务、固件使用的静态表和宿主预置的 HBF 输入。HBF 预置地址是 `0x80008000`。 |
| `controller.bin` | PicoRV32 boot 镜像。装载并读回 kernel，核对 17 次 core0 启动、DRAM 数值和两侧保护字。 |
| `summary.json` | 宿主模型的结果，包括 68 个任务、4B 尾段、提前拒绝和部分写入错误恢复。 |

[images.py](../../examples/ch09/images.py) 按固定芯片提交 `f9ab975c` 生成固件并链接控制器。预期打印 `PASS ch09: DMA model, preflight/recovery tests, PicoRV32 image, and Triton-derived block ELF`。报告里的 `reference-model` 证据用于验证计划规则。真实 RTL 的 host/适配器还要预装 `hbf-input.bin`，加载 `controller.bin`，采集实际数据搬运和完成证据。

## 3. G7 设备验收

在真实适配器中实现预置 HBF、镜像装载、trace 收集和错误注入后运行：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S7 \
  --case S7.tiers.mask1 --case S7.tiers.mask1.jit \
  --case S7.hbf-write --case S7.owner --case S7.dma-mid \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g7"
```

检查最终 DRAM 输出和拓扑路径。部分 DMA 写入后，确认设备已停止才回收，旧句柄应失效，新会话可以重新计算。设备侧正常 case 仍只调度 core0。完成后进入 [第 10 章多核调度](../ch10-multicore-rt/01-core-mask.md)。
