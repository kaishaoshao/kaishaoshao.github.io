# L02.5 生成第一个设备对象

把同一个 `store42` 从 IR 生成 RV64 可重定位对象，拿到 L03 的链接输入。

- **操作** 先用下方通用 RV64 命令建立对照。下面沿用 L01 的 `VORTEX_DOCS_ROOT`。接通 L02.2～L02.4 后，再用你的 Vortex 设备配置生成 `.ll/.o`，保存实际编译参数。

  ```bash
  cd /home/kaikai/vortex-word
  l02_out=$(mktemp -d)
  build/llvm/bin/clang++ -cc1 -triple riscv64-unknown-elf -target-cpu generic-rv64 \
    -target-feature +m -target-feature +f -target-feature +d \
    -target-abi lp64d -x hip -fcuda-is-device -emit-obj -O0 \
    "$VORTEX_DOCS_ROOT/examples/l01/attributes.hip" -o "$l02_out/store42.o"
  build/llvm/bin/llvm-readelf -h -s -A "$l02_out/store42.o"
  build/llvm/bin/llvm-objdump -d "$l02_out/store42.o"
  ```

- **测试与通过标准** 通用对照和新设备对象的 ELF 头都应显示小端 ELF64、RISC-V、`ET_REL` 与 double-float ABI，符号及反汇编能找到 `store42` 和写入 42 的代码。新路径另外在 IR 检查逻辑标记和有效 CPU/features。
- **实现注意** IR 属性未必会以同名符号留在对象里。在生成对象前保存 IR，方便 L03 接入 wrapper。固化公共 offload 命令在 L05.5 完成。

## Vortex 设备对象示例

用 `llvm/unittests/Vortex/L03/store42.hip` 生成设备 IR 和对象。下面沿用用户实验的 `clang -cc1` 到 `llc` 流程，在各自的调用里明确目标特征和 ABI。公开 Clang driver 的默认配置见 L02.3。

```bash
root=/home/kaikai/vortex-word
llvm_bin="$root/build/llvm/bin"
source="$root/llvm-project/llvm/unittests/Vortex/L03/store42.hip"
out=$(mktemp -d)
"$llvm_bin/clang" -cc1 -triple riscv64-unknown-elf -target-cpu vortex \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-feature +zicsr -target-feature +zifencei -target-feature +zicond -target-feature +xvortex \
  -target-abi lp64d -x hip -fcuda-is-device -emit-llvm -O2 "$source" -o "$out/store42.ll"
"$llvm_bin/llc" -mtriple=riscv64 -mcpu=vortex -target-abi=lp64d \
  -filetype=obj "$out/store42.ll" -o "$out/store42.o"
rg 'attributes #' "$out/store42.ll"
"$llvm_bin/llvm-readelf" -h -A "$out/store42.o"
"$llvm_bin/llvm-objdump" -d "$out/store42.o"
```

2026-11-23 核对了两条路径。原脚本的直接 `-cc1` 调用只把 `+64bit,+i` 写入 IR 函数的 `target-features`。随后带 `-mcpu=vortex` 的 `llc` 仍产出了 double-float ABI 与 `xvortex` 的对象。上面的示例给 `-cc1` 显式传入这组特征，便于同时确认 IR 属性和最终 ELF。

在反汇编中找到实际设备函数。用户记录的符号为 `_Z7store42Pi`，由 `li`、`sw` 完成一次普通的 42 写入。MC 章节的 TMC 单独验收。

---

[上一节 · L02.4](04-tmc-mc.md) · [本章目录](chapter-03-cpu-and-tmc.md) · [下一节 · L03.0](../03-store42/00-direct-elf.md)
