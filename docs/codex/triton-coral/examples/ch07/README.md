# `examples/ch07/` 代码索引（方案 A：扁平保留 + 1:1 映射表）

为了不破坏 `check_coral_dialect.py`、跨章引用与历史链接，本目录保持扁平，按如下三类严格区分 **纯 Zvt 主线**、**非 Zvt 回退** 与 **早期原型**：

## 一、纯 Zvt 主线代码（对应 `triton-coral/third_party/coral/`）

| `examples/ch07/` 文件 | `triton-coral/third_party/coral/` 真实位置 | 对应小节 | 作用 |
| :--- | :--- | :---: | :--- |
| [dot_contract.py](dot_contract.py) | `backend/compiler.py`（回调参考） | [7.1 节](../../tutorials/ch07-matrix-zvt/01-dot-contract.md) | `coral_min_dot_size` / `verify_tile` 形状与类型契约 |
| [DotToLinalg.cpp](DotToLinalg.cpp) | `lib/Conversion/DotToLinalg/DotToLinalg.cpp` | [7.1 节](../../tutorials/ch07-matrix-zvt/01-dot-contract.md) | 将 `tt.dot` 转换为 `linalg.matmul` |
| [Coral.td](Coral.td) / [Coral.h](Coral.h) / [Coral.cpp](Coral.cpp) | `include/Dialect/Coral/` & `lib/Dialect/Coral/` | [7.2 节](../../tutorials/ch07-matrix-zvt/02-coral-dialect.md) | `coral.tile_mma` TableGen、头文件与 **5 dtype** Verifier |
| [MatrixDescriptor.h](MatrixDescriptor.h) | `include/Conversion/DotToLinalg/` | [7.3 节](../../tutorials/ch07-matrix-zvt/03-zvt-lowering.md) | 矩阵描述符结构体（宿主/设备 32-bit 对齐） |
| [LowerCoralTile.h](LowerCoralTile.h) / [LowerCoralTile.cpp](LowerCoralTile.cpp) | `include/Transforms/Tile/` & `lib/Transforms/Tile/` | [7.3 节](../../tutorials/ch07-matrix-zvt/03-zvt-lowering.md) | **全 5 dtype**（`i8/u8/f32/f16/bf16`）`linalg.matmul → coral.tile_mma → call` |
| [CoralZvtIntrinsicsPass.cpp](CoralZvtIntrinsicsPass.cpp) | `lib/Transforms/Tile/CoralZvtIntrinsicsPass.cpp` | [7.3 节](../../tutorials/ch07-matrix-zvt/03-zvt-lowering.md) | Route B：**18/18 条 `Zve32f`-合法 Zvt 指令**（`llvm.riscv.zvt.*` + `vtmv` InlineAsm） |
| [coral_zvt_host.c](coral_zvt_host.c) | `backend/runtime/coral_zvt_host.c` | [7.3 节](../../tutorials/ch07-matrix-zvt/03-zvt-lowering.md) | **全 5 dtype** K-major 打包与宿主参考自测 |
| [coral_zvt.S](coral_zvt.S) | `backend/runtime/coral_zvt.S` | [7.3 节](../../tutorials/ch07-matrix-zvt/03-zvt-lowering.md) | 真实 Zvt 汇编微内核（`vtmms/vtmmu/vtfmm/vtfmm.alt` + `vtmv.t.v` 预加载） |
| [check_coral_dialect.py](check_coral_dialect.py) | 仅教程仓 host/SDK 校验 | [7.4 节](../../tutorials/ch07-matrix-zvt/04-zvt-acceptance.md) | TableGen 生成 + `Coral.cpp` / `LowerCoralTile.cpp` 严格编译校验 |
| [test_zvt_codegen_e2e.py](test_zvt_codegen_e2e.py) | `unittest/L07/test_zvt_codegen_e2e.py` | [7.4 节](../../tutorials/ch07-matrix-zvt/04-zvt-acceptance.md) | **5/5** 全 18 条 Zvt 操作码、5 dtype 降级与 ELF 验收 |

## 二、非 Zvt 代码（默认无 `-DZVT_ON` 模拟器下的 RVV 回退）

| 文件 | 真实位置 | 说明 |
| :--- | :--- | :--- |
| [Block2DDotLowering.cpp](Block2DDotLowering.cpp) | `lib/Transforms/Tile/Block2DDotLowering.cpp` | **生成的是 RVV `vfmacc.vf`，不是 Zvt 指令！** 供默认未开 `-DZVT_ON` 的 `coral-rvv-sim` 跑通官方 `03-matrix-multiplication.py` |
| [test_official_matmul_rtl.py](test_official_matmul_rtl.py) | `unittest/L07/test_official_matmul_rtl.py` | 配套 RVV 回退路径的 `03-matmul` Live RTL 精度测试（`max_err=0.00`） |

## 三、早期历史原型（仅供参考，非当前主线）

| 文件 | 说明 |
| :--- | :--- |
| [matmul.c](matmul.c) | 早期带 `#ifdef CORAL_HOST_TEST` 的 C 参考包装，主线已由 `coral_zvt_host.c` + `coral_zvt.S` 取代 |
| [matmul-link.mlir](matmul-link.mlir) | 早期 MemRef 调用链接原型 IR |
| [run.py](run.py) | 早期独立 ELF/QEMU 对照运行夹具 |
