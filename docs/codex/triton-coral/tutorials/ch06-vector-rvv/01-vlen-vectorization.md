# 6.1 节：按目标 VLEN 和动态 VL 分段向量化

## 1. 这节课做什么
- **功能目标**：按目标 VLEN 和动态 VL 分段向量化。
- **支持语法**：`跨 VLEN 逻辑块向量化切分`
- **涉及方言**：vector 方言 / RVV 目标配置
- **阶段标记**：`S5-01`（所属章节：第 6 章：向量归约、前缀扫描与 RVV 指令生成）
- **实现注意**：物理 VLEN 来自当前配置。尾块必须使用动态 VL 或有效 mask，不得越界读取物理字节。

## 2. 把每轮长度和逐 lane 掩码分开

| 量 | 含义 |
| --- | --- |
| `BLOCK` | Triton program 内的逻辑元素数。 |
| `VLEN` | 目标的物理向量寄存器宽度，单位是 bit。 |
| `VLMAX` | 当前 SEW/LMUL 配置最多能容纳的元素数，按 `LMUL × VLEN / SEW` 计算。 |
| `vl` | 本轮执行的元素数。将剩余合法元素数作为 AVL 请求，写回索引使用硬件返回的实际 `vl`。 |
| lane mask | 在有效长度内逐 lane 决定是否读写，可以在中间留下空洞。 |

在 `N=37, BLOCK=64` 的例子中，尾部只允许访问索引 `0..36`。当有效 lane 是一个连续前缀时，可在 RVV lowering 中用 `vl` 表达前缀。如果只访问其中的偶数索引，继续保留逐 lane mask。表达 load 的 `other` 时使用明确的 passthrough，表达 store 时屏蔽相应的写入。若后续计算会读取 inactive lane 的 `other`，降低时还要显式保留该值。 [MLIR Vector](https://mlir.llvm.org/docs/Dialects/Vector/) · [LLVM RVV lowering](https://llvm.org/docs/RISCV/RISCVVectorExtension.html)

## 3. 观察标准 Vector IR 如何保留掩码

将下面的片段保存为 `"$CORAL_TEST_OUT/masked-copy.mlir"`。调用者传入满足 `0 <= remaining <= 8` 的剩余元素数，以及逻辑谓词 `selected`。例如 `base=32`、`remaining=5`、`selected` 取偶数 lane 时，仅有设备元素 `32`、`34`、`36` 被读写。

```mlir
func.func @masked_copy(%x: memref<?xi32>, %y: memref<?xi32>,
                       %base: index, %remaining: index,
                       %selected: vector<8xi1>) {
  %prefix = vector.create_mask %remaining : vector<8xi1>
  %active = arith.andi %prefix, %selected : vector<8xi1>
  %other = arith.constant dense<7> : vector<8xi32>
  %values = vector.maskedload %x[%base], %active, %other
      : memref<?xi32>, vector<8xi1>, vector<8xi32> into vector<8xi32>
  vector.maskedstore %y[%base], %active, %values
      : memref<?xi32>, vector<8xi1>, vector<8xi32>
  return
}
```

## 3.5 接入 Coral 后端：`start.S`、`compiler.py` 与 `StandardPipeline` 升级

为了把 RVV 向量指令真正无缝接到第 2–5 章已经建好的后端工程里，需要同步做三处最小增量升级（后续第 7、8 章的矩阵与数学叶函数都直接复用这里的钩子）：

### 1) 升级 `third_party/coral/backend/runtime/start.S`（开启 `mstatus.VS`）

[2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 的 `start.S` 只开启了浮点单元状态 `mstatus.FS`（bit[14:13] = `0x6000`）。在裸机上执行任何 RVV 指令（如 `vsetvli` / `vle32.v`）之前，**必须同步开启向量扩展状态 `mstatus.VS`（bit[10:9] = `0x0600`）**，否则硬件会直接触发非法指令异常：

```asm
  /* [6.1 升级 2.5] 同时开启 mstatus.FS (0x6000) 与 mstatus.VS (0x0600)，
   * 对应 bit[14:13]=11 与 bit[10:9]=11。第 7 章开启 Zvt 时再补充矩阵状态位。 */
  li t0, 0x6600
  csrs mstatus, t0
  fscsr zero
```

### 2) 升级 `third_party/coral/backend/compiler.py`（RVV 编译参数与叶函数静态链接钩子）

1. 将 2.5 的 `_CORAL_FLAGS` 升级为启用 RVV 嵌入式整数向量子集（`zve32x` + `zvl128b`）：
   ```python
   # [6.1 升级 2.5] 追加 _zve32x_zvl128b；若需同时保留纯标量配置，可按 CoralOptions 切换。
   _CORAL_FLAGS = ("-march=rv32imf_zicsr_zve32x_zvl128b", "-mabi=ilp32", "-mno-relax")
   ```
2. 在 `compiler.py` 增加以下设备叶函数列表。第 6 章使用 `collectives.c`，后续可加入 `matmul.c`、`PortableWorkloadLeaves.c` 和 `HalfMatmul.c`。设备专用编译的 `zvt.o` 由第 7.3 节单独提供。
   ```python
   # [6.1 新增] 第 6–8 章按需追加的设备端静态叶函数（位于 backend/runtime/ 下）。
   _RUNTIME_EXTRA_SRCS: tuple[str, ...] = (
       # "collectives.c",  # 6.2 节放入 runtime/ 后取消注释
   )

   _RUNTIME_EXTRA_HEADERS: tuple[str, ...] = ()
   _RUNTIME_EXTRA_OBJECTS: tuple[str, ...] = ()

   # 在 CoralBackend.hash() 已有的 _RUNTIME_FILES 循环后追加。
   for name in (*_RUNTIME_EXTRA_SRCS, *_RUNTIME_EXTRA_HEADERS, *_RUNTIME_EXTRA_OBJECTS):
     digest.update(name.encode("utf-8"))
     digest.update(hashlib.sha256((_RUNTIME / name).read_bytes()).digest())

   # 在 make_elf() 编译完 start.o / entry.o / kernel.o 之后追加。
   extra_objs = []
   for src_name in _RUNTIME_EXTRA_SRCS:
     obj = work / f"{Path(src_name).stem}.o"
     run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
         "-I", str(_RUNTIME), "-c", str(_RUNTIME / src_name), "-o", str(obj))
     extra_objs.append(str(obj))

   extra_objs.extend(str(_RUNTIME / name) for name in _RUNTIME_EXTRA_OBJECTS)
   link_flags = ("-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined")
   objects = (str(entry_o), str(kernel_o), *extra_objs)
   run(linker, *link_flags, "-T", str(_RUNTIME / "link.ld"),
       str(start_o), *objects, "-o", str(elf))
   # 在 options.qemu 的配套链接中也使用同一个 objects。
   # 先按 4.3 生成 linux_start 和 harness，再调用下方链接命令。
   run(linker, *link_flags, "-T", str(_RUNTIME / "linux_link.ld"),
       str(linux_start), str(harness), *objects, "-o", str(linux_elf))
   ```

两个链接命令分别保留在各自的分支。将叶函数用到的项目头文件名登记进 `_RUNTIME_EXTRA_HEADERS`，预编译对象登记进 `_RUNTIME_EXTRA_OBJECTS`，让对应输入变化时缓存能失效。

### 3) 在 5.6 的 `addCoralStandardLLVM()` 中挂载 Vector → LLVM

先在 5.6 已验证的布局与掩码契约上生成 Vector IR。若由 Linalg 向量化，应在对应运算退化为普通循环前执行。C++ 集成时，以 [StandardPipeline.cpp](../../examples/ch05/StandardPipeline.cpp) 的 `addCoralStandardLLVM()` 为模板，在 `createConvertSCFToControlFlowPass()` 之后、`createFinalizeMemRefToLLVMConversionPass()` 之前加入 Vector→LLVM，并链接 `MLIRVectorToLLVM`。

```cpp
  // [6.1 新增] 把 vector.maskedload / maskedstore / reduction 降成 LLVM 向量与 masked intrinsic。
  pm.addPass(mlir::createConvertVectorToLLVMPass());
```

## 4. 核对 lowering 与设备证据

[collectives.c](../../examples/ch06/collectives.c) 给出了实际 RV32 RVV 分段实现。用 [6.3 的脚本](03-rvv-instructions.md#2-编译运行并检查指令) 在两种 VLEN 下比较结果。第 6.1 节的 MLIR 例子仍用于观察任意 mask 怎样变成 LLVM masked intrinsic。

按 [第一次运行](../../README.md#第一次运行) 设置环境。

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/masked-copy.mlir" \
  --convert-vector-to-llvm -o "$CORAL_TEST_OUT/masked-copy-llvm.mlir"
rg 'llvm\.intr\.masked\.(load|store)' "$CORAL_TEST_OUT/masked-copy-llvm.mlir"

"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S5 \
  --case S5.reduce_sum.n37 --case S5.scan --output "$CORAL_TEST_OUT/s5-vector"
```

第一组命令应看到 LLVM masked load 和 store。若后续 lowering 需要同时传递 mask 和有效向量长度，可查看 LLVM `llvm.vp.*` 对应操作。手写的 `vector<8xi32>` 只用于观察语义，后端根据 VLEN 和实际 `vl` 生成分段代码。第二组命令生成现有 37 元素用例的 TTIR。调试后端时可另做非连续 mask 对照。在输出的未选 lane 和尾部预填哨兵值，检查只有选中的位置被写回；同时检查访存轨迹或边界保护，防止被屏蔽的地址实际发生读取。设备指令证据的核对步骤见 [6.3](03-rvv-instructions.md)。
