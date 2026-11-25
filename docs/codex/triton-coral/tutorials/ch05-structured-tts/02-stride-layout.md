# 5.2 节：分析二维指针的基址、偏移、步长和有效范围

## 1. 这节课做什么

`S4-02` 把 `strided_bias` 的二维地址分解为基址、行列坐标和元素步长。输入 X 每行 stride 为 11，输出 Y 为 9，逻辑列数都是 7。第 5.4 节可以共用一个逻辑计算，而物理 stride 由 view 保留。

| 修改位置 | 责任 |
| --- | --- |
| `third_party/coral/lib/TritonCoralToLLVM/` 的结构化转换组件 | 从 `tt.addptr` 向上查看 `tt.splat`、`tt.expand_dims`、广播和算术，识别 `base + row*stride + col`。 |
| 同一组件的 mask 重写 | 从行和列的比较得到有效矩形。拿不到规则矩形时继续使用带掩码路径。 |

## 2. 写转换后必须形成的 strided view

完整文件是 [strided-bias.mlir](../../examples/ch05/strided-bias.mlir)。[5.6 的脚本](06-converge-structured.md#4-运行完整参考测试) 会自动读取它。若单独执行下文命令，先将文件复制到 `"$CORAL_TEST_OUT/strided-bias.mlir"`。本例只匹配 unit column stride、正行 stride、矩形 mask 和独立 X/Bias/Y 缓冲。入参描述符的逻辑尺寸须与 `m/n` 一致，`pid` 来自 3.0 的逻辑坐标。为避免算术溢出，launch 校验保证 `pid*4` 和真实缓冲访问范围可表示。未覆盖的布局继续走合法的显式索引路径或报告相应诊断。

```mlir
func.func @strided_bias(%x: memref<?x?xi32, strided<[?, 1], offset: ?>>,
                        %bias: memref<?xi32>,
                        %y: memref<?x?xi32, strided<[?, 1], offset: ?>>,
                        %m: index, %n: index, %pid: index) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %row = arith.muli %pid, %c4 : index
  %rest = arith.subi %m, %row : index
  %rows = arith.minsi %rest, %c4 : index
  %cols = arith.minsi %n, %c8 : index
  %has_rows = arith.cmpi sgt, %rows, %c0 : index
  %has_cols = arith.cmpi sgt, %cols, %c0 : index
  %nonempty = arith.andi %has_rows, %has_cols : i1
  scf.if %nonempty {
    // 行偏移和列尺寸使用元素单位。subview 继承各自的动态行 stride。
    %xt = memref.subview %x[%row, 0] [%rows, %cols] [1, 1]
      : memref<?x?xi32, strided<[?, 1], offset: ?>>
      to memref<?x?xi32, strided<[?, 1], offset: ?>>
    %bt = memref.subview %bias[0] [%cols] [1]
      : memref<?xi32> to memref<?xi32, strided<[1]>>
    %yt = memref.subview %y[%row, 0] [%rows, %cols] [1, 1]
      : memref<?x?xi32, strided<[?, 1], offset: ?>>
      to memref<?x?xi32, strided<[?, 1], offset: ?>>
    linalg.generic {
      indexing_maps = [affine_map<(r, c) -> (r, c)>,
                       affine_map<(r, c) -> (c)>,
                       affine_map<(r, c) -> (r, c)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%xt, %bt : memref<?x?xi32, strided<[?, 1], offset: ?>>,
                    memref<?xi32, strided<[1]>>)
      outs(%yt : memref<?x?xi32, strided<[?, 1], offset: ?>>) {
    ^bb0(%xval: i32, %bval: i32, %old: i32):
      %sum = arith.addi %xval, %bval : i32
      linalg.yield %sum : i32
    }
  }
  return
}
```

5.1 的 `tts.get_structured_state` 是分析与重写的占位。真正的 view 只在分解成功、得到有效尺寸之后生成。这个示例直接展示可写入的 buffer 形式，5.4 还有 tensor 形式，用于先做计算变换再 bufferize。

## 3. 手算第二个 program

`M=5,N=7,BM=4,BN=8` 时，`pid=1` 得到 `row=4`。X 最后一行从元素 44 开始，Y 从元素 36 开始。切片形状 `1×7`，输入读到元素 50，输出写到 42。Y 下标 43、44 为本行 padding，保持初值。遇到全空 program，在创建 view 前退出，避免非法起始偏移。

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/strided-bias.mlir" -o /dev/null
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 --case S4.stride-broadcast \
  --output "$CORAL_TEST_OUT/s4-stride"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=STRIDE \
  --input-file="$CORAL_TEST_OUT/s4-stride/S4.stride-broadcast.0.ttir"
"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py \
  -k test_access_oracle_known_masks_and_strides -v
```

实际 pass 接入后，应从真实 TTIR 生成等价 view，核对 X、Y 各自的 stride 与循环合法范围。保留 `S4.stride-broadcast` 的 AOT/JIT 读回及 padding 断言。 [独立参考](../../examples/stage_cases/s4_structured.py)
