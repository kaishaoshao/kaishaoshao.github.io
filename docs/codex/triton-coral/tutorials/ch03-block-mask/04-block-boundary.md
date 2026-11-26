# 3.4 节：覆盖长度、布局别名和 BLOCK 的正负边界

## 1. 这节课做什么

`S2-04` 把前几节的运行时 `N`、mask 和逻辑 Grid 放在一起验收。用已有 kernel 和独立参考分别检查精确别名、全假 mask、尾块和非法 BLOCK。这里是单核 AOT 的 G2 出口。

## 2. 提交前检查形状与别名

在 `backend/compiler.py` 的 AOT 特化入口检查 `BLOCK`，在适配器准备缓冲区、写帧和启动之前检查范围及别名。本例只描述 3.1 的规则一维、按同一索引读写的逐元素路径。`byte_count` 表示实际有效元素所需的字节数，因此 `masked_other` 的输入和输出各有自己的大小。

```python
def validate_block(block):
    # arange 的范围来自 constexpr，这里校验受限路径需要的 2 的幂。
    if type(block) is not int or block <= 0 or block & (block - 1):
        raise ValueError("NC_UNSUPPORTED_SHAPE")
    return block


def can_fuse_pointwise(src, dst, byte_count):
    if byte_count < 0:
        raise ValueError("negative access size")
    # 允许精确原地和相离区间，调用方已验证索引映射一致。
    return (byte_count == 0 or src == dst or
            src + byte_count <= dst or dst + byte_count <= src)
```

对 3.1 的 `vector_add`，分别检查 X 与 Z、Y 与 Z。两个输入互相重叠没有写冲突。`src == dst` 表示同地址，仍须证明每个 lane 读写同一元素才可复用这条判断。`masked_other` 使用不同的输入和输出范围，本章参考实现要求二者相离。显式 `other` 不改变目标输出长度。

AOT 驱动从请求取 `N`，验证其可表示为非负 i32。对于本节按 `max(1, ceil(N/BLOCK))` 发出的一维 Grid，还要用宽位整数核对最后一个逻辑索引 `nx*BLOCK-1`，以及所有实际读写范围的设备地址和对齐。`validate_block()` 只检查合法的 2 的幂，后续仍需验证受支持形状和设备资源。若 `tl.arange(0,3)` 在前端就拒绝，适配器应将该请求认作 `NC_UNSUPPORTED_SHAPE` 并记录零启动。其他编译错误应保留各自的诊断。

## 3. 用一个手算例子确认别名依赖

读四个元素再整体写回时，输出若从输入后一个元素开始，正确结果依赖写入前的四个旧值。将第 2 节的两个函数和下面的断言顺序保存到 `/tmp/coral-ch03-alias.py`。断言分别计算整块语义和错误的逐元素交错结果。

```python
assert validate_block(16) == 16
assert validate_block(64) == 64
try:
    validate_block(3)
except ValueError as error:
    assert str(error) == "NC_UNSUPPORTED_SHAPE"
else:
    raise AssertionError("BLOCK=3 was accepted")

assert can_fuse_pointwise(0x1000, 0x1000, 16)
assert can_fuse_pointwise(0x1000, 0x1010, 16)
assert not can_fuse_pointwise(0x1000, 0x1004, 16)

data = [1, 2, 3, 4, 0]
ordered = data.copy()
# 先读完旧输入，再一次性写回结果。
ordered[1:5] = [x + 10 for x in ordered[0:4]]
interleaved = data.copy()
# 逐 lane 交错会让下一轮读取上一轮刚写入的值。
for lane in range(4):
    interleaved[lane + 1] = interleaved[lane] + 10
assert ordered == [1, 11, 12, 13, 14]
assert interleaved == [1, 11, 21, 31, 41]
print("PASS: BLOCK and alias checks")
```

```sh
python3 /tmp/coral-ch03-alias.py
```

`S2.inplace` 的设备用例是精确别名。它让 `Y.alias_of=X`，所以运行时只分配一份缓冲，帧中的两个 binding 相同。初始化按 X 的输入执行一次。若给 Y 再写一遍哨兵，就会破坏待加载的 X。

## 4. 分层跑完 G2

先跑宿主测试和真实源码前端。负例 `S2.bad-block` 用设备适配器的诊断接口核对。

```bash
"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py -q
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S2 \
  --case S2.constexpr.0 --case S2.constexpr.1 --case S2.mask.n37.b64 \
  --output "$s2/boundary-ttir"
```

在正式 C++ block 转换接好前，可以用同一组标准 Triton kernel 先验证 core0 AOT 的数值和 ABI。从教程仓库根目录执行下列命令，使用 [参考 compiler](../../examples/ch04/compiler.py) 读取真正的 TTIR、生成 RV32 ELF 并在 QEMU 回读。`--s2-aot` 运行的是 `triton.compile(ASTSource(...))` 路径。

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
"$workspace/triton-coral/.venv/bin/python" -B docs/codex/triton-coral/examples/ch04/run.py \
  --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install" --out /tmp/coral-ch03-aot --s2-aot
```

预期 `PASS ch03: 7 cases (QEMU reference)`。检查两次启动的 `S2.abi-grid-tail`，以及 `S2.other` 的 13 项尾部填 7。`S2.mask.n0.b16` 保持空数据路径，设备实际访问范围仍由下面的 G2 回归检查。二维和三维逻辑 Grid 按 3.3 固件与设备用例验收。

下列命令使用 [协议 2 适配器](../../README.md#真实执行适配器协议版本2) 执行累计回归，要求返回真实设备产物、启动、访问轨迹和读回数据。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S2 --cumulative --adapter "$CORAL_ADAPTER" --output "$s2/g2"
```

| 重点用例 | 通过时看到什么 |
| --- | --- |
| `S2.mask.n0.b16` | `N=0` 仍启动一个 program，完成标志正确，kernel 不读写数据缓冲。零 Grid 留到 S3。 |
| `S2.mask.n37.b16` / `S2.mask.n37.b64` | 分别启动 3 次和 1 次，覆盖相同的 37 个元素，padding 未触碰。 |
| `S2.other` | load 只读 3 项。store 写满 16 项，尾部 13 项都是 7。 |
| `S2.inplace` | 两个 binding 指向同一地址，结果等于旧输入逐项加一。 |
| `S2.constexpr.0` / `S2.constexpr.1` | 两个编译期分支分别产生 `[-6,3,14]`、`[-10,-1,22]`；后者仍按输入做逐 lane 选择。 |
| `S2.bad-block` | 报 `NC_UNSUPPORTED_SHAPE`，无设备启动。 |

全部 S0–S2 用例及其证据核对通过后，再进入 [第 4 章的 JIT](../ch04-jit-runtime/01-driver-dispatch.md)。
