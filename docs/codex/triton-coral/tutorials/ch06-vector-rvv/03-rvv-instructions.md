# 6.3 节：把设备指令证据纳入向量阶段的累计验收

## 1. 这节课做什么

`S5-03` 汇合三类证据。真实源码产生 TTIR，锁定 SDK 生成 RVV 代码，执行结果逐项对照独立参考。正式设备验收还检查实际执行的 PC 和 ELF 字节。

## 2. 编译、运行并检查指令

按 [统一命令](../../tutorial.md#第-6-到-9-章参考测试) 设置环境，然后执行：

```bash
"$py" -B "$examples/ch06/run.py" --sdk "$sdk" --out "$out" --qemu "$qemu_rvv"
```

`qemu_rvv` 要支持 RVV 1.0 和可设的 VLEN。已验证 QEMU 7.2，当前 WSL 上默认的 QEMU 6.2 在 `-cpu rv32,v=true` 时报不支持。脚本使用同一 ELF、分别设 128/256 bit VLEN，共执行 22 组检查。最后应打印 `PASS ch06: 22 RV32/QEMU checks, VLEN 128 and 256`。

先打开 `rvv.dis` 搜索 `vredsum.vs`、`vredmax.vs` 和 `vslideup.vx`，再看 `summary.json` 中各 VLEN 的结果。脚本同时验证输出末尾保护字。这里的 ELF 来自 RVV 参考实现，真实 TTIR 的检查单独保存。

## 3. G5 设备回归

正式后端实现向量 lowering 并接通 Coral 适配器后运行：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S5 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g5"
```

对 signed sum/max，保存同一装载 ELF 的反汇编和实际指令轨迹。PC 必须落在当前 launch 区间并能映射到可执行段的实际字节。单独看到 `vsetvli` 只能确认配置指令。完整的 argmax 和 scan 还要逐项核对结果。 [证据协议](../../plan.md#真实执行适配器协议版本2)
