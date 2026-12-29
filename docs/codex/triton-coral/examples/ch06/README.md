# `examples/ch06/` 代码索引（方案一：扁平保留 + 1:1 映射表）

为了保持 `check_rvv_codegen.py`、`examples/_legacy/README.md` 与跨章链接零破坏，本目录保持扁平不拆子目录，并按如下表格 1:1 对应 `triton-coral/third_party/coral/` 中的真实落位：

| `examples/ch06/` 文件 | `triton-coral/third_party/coral/` 真实位置 | 路线 / 对应小节 | 说明 |
| :--- | :--- | :--- | :--- |
| [RVVVectorizePipeline.cpp](RVVVectorizePipeline.cpp) | `lib/Transforms/Vectorize/RVVVectorizePipeline.cpp` | Route A · [6.1 节](../../tutorials/ch06-vector-rvv/01-vector-pipeline.md) | `CoralLinalgVectorizePass` + `CoralRV32VectorToLLVMPass` + `Lower1DConstantMaskToArith` |
| [CoralReduceToRvvPass.cpp](CoralReduceToRvvPass.cpp) | `lib/Transforms/Vectorize/CoralReduceToRvvPass.cpp` | Route A · [6.2 节](../../tutorials/ch06-vector-rvv/02-reduce-loop.md) | 1D/2D 最内层轴 `linalg.reduce` + `LMUL=1/2/4` + `numAcc=1/2` |
| [CoralRvvIntrinsicsPass.cpp](CoralRvvIntrinsicsPass.cpp) | `lib/Transforms/Vectorize/CoralRvvIntrinsicsPass.cpp` | Route B · [6.3 节](../../tutorials/ch06-vector-rvv/03-rvv-intrinsics.md) | 13 个可伸缩 `llvm.intr.riscv.*` 原语（26 操作码） |
| [BlockRvvLowering.cpp](BlockRvvLowering.cpp) | `lib/Transforms/Vectorize/BlockRvvLowering.cpp`（参考/旧版） | 参考 | 早期逐 op 向量化辅助；现主线已由 `BlockLowering.cpp` 接管 |
| [collectives.c](collectives.c) | `backend/runtime/collectives.c` | Route C · [6.4 节](../../tutorials/ch06-vector-rvv/04-leaf-kernels.md) | `u32` 位归约与兜底叶子库（遵守 `_RUNTIME_EXTRA_SRCS` 无 `kernel_entry()` 约束） |
| [rvv_bf16_seg.c](rvv_bf16_seg.c) | `backend/runtime/rvv_bf16_seg.c` | Route C · [6.4 节](../../tutorials/ch06-vector-rvv/04-leaf-kernels.md) | `vlseg2/vsseg2` 与 BF16 转换/乘加（`zvfbfmin`+`zvfbfwma`） |
| [official_vector_add_rvv.py](official_vector_add_rvv.py) | `unittest/L06/`（对应官方 `01-vector-add.py`） | 6.5 节 · [6.5 节](../../tutorials/ch06-vector-rvv/05-official-vector-add.md) | 官方 Vector Add 标量 RV32F vs RVV 双模式验收脚本 |
| [test_rvv_auto_codegen_e2e.py](test_rvv_auto_codegen_e2e.py) | `unittest/L06/test_rvv_auto_codegen_e2e.py` | 6.6 节 · [6.6 节](../../tutorials/ch06-vector-rvv/06-rvv-acceptance.md) | 零环境变量 **7/7 Live RTL** 三路线总门禁与周期基准 |
| [check_rvv_codegen.py](check_rvv_codegen.py) | 仅教程仓 host/SDK 校验 | 6.6 节 · [6.6 节](../../tutorials/ch06-vector-rvv/06-rvv-acceptance.md) | 18 指令编码、`entry.o` 无符号冲突与 LLVM 24 严格编译检查 |
| [run.py](run.py) | 仅教程仓 QEMU 夹具 | 可选 | 独立 C 叶函数 QEMU 回归夹具 |
