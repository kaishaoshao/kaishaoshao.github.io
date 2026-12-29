# `examples/ch05/` 代码索引（方案 A：扁平保留 + 1:1 映射表）

为了不破坏 `check_tts_dialect.py`、跨章引用与历史链接，本目录保持扁平，但**严格区分「正式 C++ MLIR 主线」与「归档的早期 Python 模板原型」**——后者已从第 5 章正文剥离/折叠，**不参与正式 `triton-coral` 编译**：

## 一、正式 C++ MLIR `tts` / 结构化主线（对应 `triton-coral/third_party/coral/`）

| `examples/ch05/` 文件 | `triton-coral/third_party/coral/` 真实位置 | 对应小节 | 作用 |
| :--- | :--- | :---: | :--- |
| [TritonStructured.td](TritonStructured.td) / [TritonStructured.h](TritonStructured.h) / [TritonStructured.cpp](TritonStructured.cpp) | `include/Dialect/TritonStructured/` & `lib/Dialect/TritonStructured/` | [5.1 节](../../tutorials/ch05-structured-tts/01-tts-subset.md) | 完整 6-Op `tts` 方言（`make_tptr`/`load`/`store`/`get_structured_state`/`gather`/`scatter`） |
| [PtrAnalysis.h](PtrAnalysis.h) / [PtrAnalysis.cpp](PtrAnalysis.cpp) | `include/Analysis/` & `lib/Analysis/` | [5.2 节](../../tutorials/ch05-structured-tts/02-stride-layout.md) | `triton-shared` 风格通用仿射指针/步长/掩码逆向分析 |
| [StructuredBuilders.cpp](StructuredBuilders.cpp) | `lib/Conversion/StructuredToMemref/StructuredBuilders.cpp` | [5.2 节](../../tutorials/ch05-structured-tts/02-stride-layout.md) | `memref.subview` 动态行步长视图构造器 |
| [ResolveStructuredState.cpp](ResolveStructuredState.cpp) | `lib/Conversion/TritonToStructured/ResolveStructuredState.cpp` | [5.3 节](../../tutorials/ch05-structured-tts/03-loop-dynamic-branch.md) | 循环携带结构化状态与 `scf.for` 校验辅助 |
| [StaticTransposeLowering.cpp](StaticTransposeLowering.cpp) | `lib/Conversion/StructuredToMemref/StaticTransposeLowering.cpp` | [5.4 节](../../tutorials/ch05-structured-tts/04-linalg-tensor.md) | 静态二维转置降级为 `linalg.transpose` |
| [StructuredToMemref.h](StructuredToMemref.h) / [StructuredToMemref.cpp](StructuredToMemref.cpp) | `include/Conversion/StructuredToMemref/` & `lib/Conversion/StructuredToMemref/` | [5.5 节](../../tutorials/ch05-structured-tts/05-bufferization-llvm.md) | 消除全部 6 个 `tts` 操作，降级为 `memref` / `linalg` |
| [StandardPipeline.cpp](StandardPipeline.cpp) | `lib/Conversion/StructuredToMemref/StandardPipeline.cpp` | [5.5 节](../../tutorials/ch05-structured-tts/05-bufferization-llvm.md) | `CoralMidEndSliceFusionPass` + `OneShotBufferize` + `LowerMemRefCopyToLoopsPass` |
| [TritonToStructured.h](TritonToStructured.h) / [TritonToStructuredPass.cpp](TritonToStructuredPass.cpp) | `include/Conversion/TritonToStructured/` & `lib/Conversion/TritonToStructured/` | [5.6 节](../../tutorials/ch05-structured-tts/06-converge-structured.md) | 通用 `TTIR → tts`、`canRunStructuredPipeline()` 与 `CoralBarePtrWrapperPass` |
| [check_tts_dialect.py](check_tts_dialect.py) | 仅教程仓 LLVM 24 校验脚本 | [5.1 节](../../tutorials/ch05-structured-tts/01-tts-subset.md) | TableGen + 5 个核心 C++ 文件 `-Wall -Wextra -Werror` 严格编译校验 |

## 二、归档：早期 Python TTIR 模板匹配原型（非正式主线，仅教学对照）

以下文件是教程早期在 C++ `tts` Pass 落地前编写的**单算子 Python 模板替换原型**，硬编码了固定签名与 `.mlir` 模板，**`triton-coral` 正式编译器不使用它们**：

| 归档文件 | 原本用途（硬编码原型） | 已被哪个正式 C++ 组件替代 |
| :--- | :--- | :--- |
| [strided_lowering.py](strided_lowering.py) + [strided-bias.mlir](strided-bias.mlir) | 硬编码 `strided_bias` 签名做 Python SSA 匹配并字符串替换 `.mlir` 模板 | `PtrAnalysis.cpp` + `StructuredBuilders.cpp` |
| [loop_lowering.py](loop_lowering.py) + [dynamic-control.mlir](dynamic-control.mlir) | 硬编码循环模板做 Python SSA 匹配 | `ResolveStructuredState.cpp` + `TritonToStructuredPass.cpp` |
| [transpose_lowering.py](transpose_lowering.py) + [column-bias.mlir](column-bias.mlir) | 硬编码转置/列广播模板做 Python SSA 匹配 | `StaticTransposeLowering.cpp` + `linalg.generic` |
| [strided_entry.c](strided_entry.c) | 早期 `strided-bias.mlir` 专用 C 入口包装 | `CoralBarePtrWrapperPass`（`TritonToStructured.h`） |
| [structured.py](structured.py) / [run.py](run.py) / [check_native.py](check_native.py) / [scratch.py](scratch.py) | 早期把上述 Python 模板串起来的宿主/QEMU 演示脚本 | `StandardPipeline.cpp` + `unittest/L08/test_structured_pipeline_rtl.py` |
