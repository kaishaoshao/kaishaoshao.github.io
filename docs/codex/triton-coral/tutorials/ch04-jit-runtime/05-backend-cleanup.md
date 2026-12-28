# 4.5 节：前期代码整理与去脚手架任务

## 1. 为什么要做一次前期清理？

完成 Ch01–Ch04 的单核标量与 JIT 闭环后，`third_party/coral/backend/` 已经能直接跑通 `kernel[grid](...)` 和 `coral-rvv-sim` RTL；但如果直接带着 Ch02–Ch03 的临时草稿和残留字节码进入 Ch05–Ch08 的 C++ 编译主线，很容易让人分不清哪些文件属于**生产后端**、哪些只是**早期测试夹具**。

对照 `third_party/nvidia/backend/`（仅 `__init__.py`、`compiler.py`、`driver.py`、`driver.c`），本节完成进入第 5 章前的**安全整理**，并明确二期收敛为 3 个核心文件的路线图。

---

## 2. 本节立即执行的清理动作（零破坏）

### A. 把测试专用草稿移出 `backend/`

`third_party/coral/backend/block_launch.py` 是第 3.2 节的启动期预检测试脚本，全仓只有 `unittest/L03/mask-grid.py` 调用它。将它迁入 `unittest/L03/`：

```bash
git mv third_party/coral/backend/block_launch.py third_party/coral/unittest/L03/block_launch.py
rm -f third_party/coral/backend/__pycache__/block_launch.*.pyc
```

同时更新 `third_party/coral/unittest/L03/mask-grid.py` 中对 `block_launch.py` 的引用路径（改为相对 `Path(__file__).resolve().with_name("block_launch.py")`）：

```python
from pathlib import Path
validate = run_path(str(Path(__file__).resolve().with_name("block_launch.py")))["validate_vector_add_launch"]
```

### B. 清理残留字节码并确认 `backend/` 目录边界

清理完后，`third_party/coral/backend/` 只保留真正被编译/运行时链路引用的 **7 个 Python 模块**：

```text
third_party/coral/backend/
├── __init__.py
├── name.conf
├── compiler.py       # [必留] TTIR -> LLIR -> ELF 与编译缓存
├── driver.py         # [必留] CoralDriver / CoralLauncher（kernel[grid](...)）
├── rtl_transport.py  # [运行期必留] 对接 coral-rvv-sim（真芯片期替换为 C 驱动）
├── abi.py            # [过渡] v2/v3 帧编解码（二期定型单一 ABI 后并入 driver.py）
├── runtime_abi.py    # [过渡] DeviceBuffer 与参数校验（二期并入 driver.py）
├── runtime_elf.py    # [过渡] 静态 ELF 边界校验（二期下沉至 C 加载器）
├── entry_codegen.py  # [过渡] Python 拼 entry.c（Ch08.5 接通 CoralKernelEntryPass 后删除）
└── runtime/          # start.S / task_abi.h / link.ld / entry.c.in
```

> 养成在 Git 仓库内始终使用 `python3 -B` 的习惯，避免 `__pycache__/*.pyc` 残留造成误判（例如移走 `.py` 后 `grep` 仍扫到旧 `.pyc`）。

---

## 3. 整理后的回归验证

```bash
# 确认不再残留旧路径引用
grep -rn "backend/block_launch" third_party/coral/ || echo "OK zero stale refs"

# 验证 L03 引用脚本语法与 Ch04 全部 4 项测试（4-1 ~ 4-4）
.venv/bin/python3 -B -m py_compile third_party/coral/unittest/L03/block_launch.py third_party/coral/unittest/L03/mask-grid.py
bash third_party/coral/unittest/L04/4-1.sh
bash third_party/coral/unittest/L04/4-2.sh
bash third_party/coral/unittest/L04/4-3.sh
bash third_party/coral/unittest/L04/4-4.sh
```

**完成标准**：
- `third_party/coral/backend/` 中不再存在 `block_launch.py` 及其残留 `.pyc`；
- `grep` 无任何 `backend/block_launch` 残留引用；
- `L04/4-1.sh`～`4-4.sh` 全部 **PASS**。

---

## 4. 二期收敛路线（Ch08.5 完成后再做，避免过早重构）

| 阶段 | 收敛动作 | 收益 |
| :--- | :--- | :--- |
| **Ch04.5（本节）** | 移出 `block_launch.py`、清理残留 `.pyc`、固定 `backend/` 边界 | 不破坏 Ch01–Ch04 验收，目录语义立刻清晰 |
| **Ch08.5 后** | 用 `CoralKernelEntryPass.cpp` 直接在 LLVM IR 中生成 `kernel_entry(ptr %args)`，**删除 `entry_codegen.py`** | 少一次 Python 拼 C 与 `clang` 子进程调用 |
| **产品化/真芯片期** | 定稿单一 ABI（去掉 v2/v3 并存），将 `abi.py` + `runtime_abi.py` + `runtime_elf.py` 并入 `driver.py` / C 驱动 | 终态只留 **`compiler.py` + `driver.py` + 传输层**（完全对齐 NVIDIA） |

---

## 导航

- 上一节：[4.4 节：用标准 JIT 验收单核基础能力](04-jit-acceptance.md)
- 下一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
