# 3.2 节：只访问有效 lane，并正确实现显式 other

## 1. 这节课做什么

`S2-02` 实现 `tl.load(ptr, mask=mask, other=...)` 和 `tl.store(..., mask=mask)` 各自的控制流。先读懂上一节的共用 mask，再观察一个 load 有 mask、store 没有 mask 的例子。代码仍落在 `TritonCoralToLLVM.cpp` 的 block lowering；交给 `scf.if` 控制真正的访存。 [Triton load](https://triton-lang.org/main/python-api/generated/triton.language.load.html) · [Triton store](https://triton-lang.org/main/python-api/generated/triton.language.store.html)

## 2. 各自处理 load 和 store

对于动态 masked load，创建一个返回 i32 的 `scf.if`。真分支形成输入地址并加载，假分支返回当前 lane 的 `other`。对于 masked store，使用无结果的 `scf.if`，假分支没有写操作。显式 `other` 要按 load 的元素类型和广播规则转换；省略 `other` 时，屏蔽 lane 的 load 结果未指定。`other` 是否出现都不改变 mask 为假时禁止读内存的约定。

保存下面的完整模块为 `"$s2/masked-other.mlir"`。它对应 [S2.other](../../examples/stage_cases/s2_block.py) 的 `masked_other(X, Y, N, BLOCK=16)`。与 3.0 保持相同的设备签名，虽然这个 kernel 不读取 context。

```mlir
func.func @masked_other(%x: !llvm.ptr, %y: !llvm.ptr, %n: i32,
                         %ctx: !llvm.ptr) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %block = arith.constant 16 : i32
  %other = arith.constant 7 : i32
  scf.for %lane = %zero to %block step %one : i32 {
    %ok = arith.cmpi slt, %lane, %n : i32
    // 真分支才能读取 X。两个分支把选定的 i32 交给后面的 store。
    %value = scf.if %ok -> i32 {
      %src = llvm.getelementptr %x[%lane] : (!llvm.ptr, i32) -> !llvm.ptr, i32
      %loaded = llvm.load %src {alignment = 4 : i64} : !llvm.ptr -> i32
      scf.yield %loaded : i32
    } else {
      scf.yield %other : i32
    }
    %dst = llvm.getelementptr %y[%lane] : (!llvm.ptr, i32) -> !llvm.ptr, i32
    llvm.store %value, %dst {alignment = 4 : i64} : i32, !llvm.ptr
  }
  return
}
```

## 3. 读条件块和它的结果

- 输入只有 3 项。lane `3..15` 走假分支，连输入地址对应的 load 都不会执行。把 load 提到分支外并在结果上加 `select` 会提前触发非法读取。
- 输出有 16 项，store 没有 mask，所以每个 lane 都要写。LLVM IR 中，load 分支合流后的值通常由 `phi` 代表，合流之后才执行 store。输出为 `[3,4,5] + [7]*13`。
- `S2.mask.n0.b16` 用的是不同 kernel。它的 load 和 store 都有 mask，所以一个 program 仍正常完成，输入和输出数据区都无访存。设备轨迹应区分 kernel 参数帧的读取、控制 MMIO 和数据访问。
- 本例的两个缓冲区不相交。把这段按 lane 交错实现推广到别名参数前，先应用 [3.1 的依赖检查](01-vector-add-loop.md#3-为什么这条融合循环成立)。

## 4. 先验 IR 和 ELF，再验真实访问

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S2 --case S2.other --case S2.mask.n0.b16 --output "$s2/mask-ttir"
bash "$s2/lower-block.sh" "$CORAL_LLVM_BUILD/bin" "$s2/masked-other"
cat "$s2/masked-other.ll"
link_block masked-other other-entry

"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py \
  -k test_mask_rejects_read_or_write_in_padding -v
```

核对真实 TTIR 的 `tt.load` 有 mask 和 `dense<7>`，`tt.store` 不携带 mask。参考 LLVM IR 里应看到控制 load 的分支，以及从两个前驱接收 load 结果或 `7` 的合流值。用 3.1 的函数将参考 IR 与 3.0 的 C 入口链接，确认 `masked_other` 的核内签名可被最终 ELF 调用。最后一条命令自检宿主访存证据校验器。

接好实际 pass 和启动器后，用 [3.4 的回归命令](04-block-boundary.md) 执行 `S2.other`、`S2.mask.n0.b16`、`S2.mask.n37.b16` 和 `S2.abi-grid-tail`。同时验结果与实际读写范围，避免只看输出就漏掉被丢弃的越界 load。
