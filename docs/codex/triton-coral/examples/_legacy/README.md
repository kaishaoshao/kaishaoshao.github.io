# `_legacy/`：已归档的早期隔离参考原型

本目录仅保留教程演进过程中已由正式主线取代的历史原型，**不要把这里的文件复制进你的 `triton-coral` 动手实践仓库**：

| 归档文件 | 原位置 | 现行正式替代 |
| --- | --- | --- |
| `SelectDeviceMatmul.cpp` | `examples/ch07/` | [examples/ch07/LowerCoralTile.cpp](../ch07/LowerCoralTile.cpp)（统一两阶段 `linalg.matmul → coral.tile_mma → func.call`） |
| `upstream_vector.py` / `Fp32VectorAdd.cpp` / `fp32_start.S` / `fp32_entry.c` | `examples/ch08/` | 主线 Ch02.4–Ch03.1 + [6.4 节 `examples/ch06/official_vector_add_rvv.py`](../ch06/official_vector_add_rvv.py)（标量 RV32F 与 RVV `vfadd.vv` 双模式） |
