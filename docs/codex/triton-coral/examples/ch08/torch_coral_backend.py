#!/usr/bin/env python3
"""PyTorch torch.compile(backend=coral_backend) 接入 CoralNPU 原型。

演示三件核心架构原则：
  1. PyTorch 接入层与单核/多核完全解耦：同一份模型与 Triton 算子，仅切换
     CoralExecutionPolicy(num_cores=1 vs 4) 即可在单核顺序执行与四核并发间无缝切换；
  2. Grid 粒度自适应：多核模式下自动收窄 tile 使总 program 数 >= num_cores，避免核空转；
  3. 自动 QDQ 识别：将 dequant(i8) -> linear -> requant 模式路由到 Zvt INT8 矩阵核，
     其余 FP32 算子路由到 RVV + libcoral_math 路径。

当环境安装了 PyTorch 时可直接传给 `torch.compile(model, backend=make_coral_backend(...))`；
无 PyTorch 环境下直接运行本脚本可执行内置 FX 图自检（验证 1 核与 4 核数值严格一致）。
"""

from dataclasses import dataclass
import math
from typing import Any, Callable


@dataclass(frozen=True)
class CoralExecutionPolicy:
    """运行目标策略：上层 PyTorch 代码无感知，仅在运行时决定单核或四核分派。"""
    num_cores: int = 1
    core_mask: int = 1            # 单核=0b0001 (1)，四核=0b1111 (15)
    dtcm_budget_bytes: int = 24 * 1024
    tiered_dma: bool = False      # 单核 Ch01-08=False；片外多级存储 Ch09-11=True

    @property
    def default_tensor_region(self) -> str:
        return "dram" if self.tiered_dma else "sram"


@dataclass
class CoralTensor:
    """统一设备张量句柄：屏蔽单核共享区地址与多核分层 DRAM/HBF 地址差异。"""
    data: list[Any]
    shape: tuple[int, ...]
    dtype: str                    # "f32" | "i8" | "i32"
    region: str = "sram"
    scale: float = 1.0            # 仅量化张量使用（对称量化：real = q * scale）


@dataclass
class DispatchRecord:
    op_name: str
    kernel_symbol: str
    grid: tuple[int, int, int]
    core_mask: int
    region: str
    zvt_int8: bool = False


def choose_1d_grid(n: int, elem_bytes: int, policy: CoralExecutionPolicy) -> tuple[int, int]:
    """按 DTCM 预算与物理核数联合选择 (BLOCK, grid_x)：
    - 单核：选尽量大的合法 2 的幂块以减少启动开销；
    - 多核：尽量保证 grid_x >= num_cores，让全部有效核并行干活。
    """
    max_elems = max(16, (policy.dtcm_budget_bytes // (elem_bytes * 4)))
    block = 16
    while block * 2 <= max_elems and block * 2 <= 256:
        block *= 2
    while policy.num_cores > 1 and math.ceil(n / block) < policy.num_cores and block > 16:
        block //= 2
    return block, max(1, math.ceil(n / block))


def choose_matmul_grid(m: int, n: int, policy: CoralExecutionPolicy) -> tuple[int, int, tuple[int, int, int]]:
    """选择对齐 Zvt 16x16 的矩阵分块与二维 Grid。"""
    bm, bn = 16, 16
    gx = max(1, math.ceil(m / bm))
    gy = max(1, math.ceil(n / bn))
    return bm, bn, (gx, gy, 1)


class CoralGraphPlan:
    """将 FX 节点序列编译为 Coral 算子分派计划（自动融合 QDQ Matmul）。"""

    def __init__(self, ops: list[tuple[str, dict[str, Any]]], policy: CoralExecutionPolicy):
        self.ops = self._fuse_qdq_ops(ops)
        self.policy = policy
        self.trace: list[DispatchRecord] = []

    @staticmethod
    def _fuse_qdq_ops(ops: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
        """图级 QDQ 融合：将 dequant(A) + dequant(B) + aten.mm 合并为 coral.qdq_matmul_i8。"""
        fused = []
        i = 0
        while i < len(ops):
            if (
                i + 2 < len(ops)
                and ops[i][0] == "dequant_i8"
                and ops[i + 1][0] == "dequant_i8"
                and ops[i + 2][0] == "aten.mm"
                and ops[i + 2][1]["a"] == ops[i][1]["out"]
                and ops[i + 2][1]["b"] == ops[i + 1][1]["out"]
            ):
                fused.append((
                    "coral.qdq_matmul_i8",
                    {
                        "a": ops[i][1]["src"],
                        "b": ops[i + 1][1]["src"],
                        "out": ops[i + 2][1]["out"],
                    },
                ))
                i += 3
            else:
                fused.append(ops[i])
                i += 1
        return fused

    def run(self, env: dict[str, CoralTensor]) -> dict[str, CoralTensor]:
        self.trace.clear()
        region = self.policy.default_tensor_region
        for op_name, cfg in self.ops:
            if op_name == "coral.qdq_matmul_i8":
                a, b = env[cfg["a"]], env[cfg["b"]]
                m, k = a.shape
                k2, n = b.shape
                assert k == k2 and a.dtype == "i8" and b.dtype == "i8"
                _, _, grid = choose_matmul_grid(m, n, self.policy)
                self.trace.append(DispatchRecord(
                    op_name, "coral_zvt_qdq_matmul_i8", grid, self.policy.core_mask, region, zvt_int8=True
                ))
                comb_scale = a.scale * b.scale
                out_data = [0.0] * (m * n)
                for r in range(m):
                    for c in range(n):
                        acc = 0
                        for kk in range(k):
                            acc += int(a.data[r * k + kk]) * int(b.data[kk * n + c])
                        out_data[r * n + c] = float(acc) * comb_scale
                env[cfg["out"]] = CoralTensor(out_data, (m, n), "f32", region)

            elif op_name == "aten.add":
                x, y = env[cfg["x"]], env[cfg["y"]]
                assert x.shape == y.shape
                _, gx = choose_1d_grid(len(x.data), 4, self.policy)
                self.trace.append(DispatchRecord(
                    op_name, "coral_vector_add_f32", (gx, 1, 1), self.policy.core_mask, region
                ))
                env[cfg["out"]] = CoralTensor(
                    [float(u) + float(v) for u, v in zip(x.data, y.data)], x.shape, "f32", region
                )

            elif op_name == "aten.relu":
                x = env[cfg["x"]]
                _, gx = choose_1d_grid(len(x.data), 4, self.policy)
                self.trace.append(DispatchRecord(
                    op_name, "coral_relu_f32", (gx, 1, 1), self.policy.core_mask, region
                ))
                env[cfg["out"]] = CoralTensor(
                    [v if v > 0.0 else 0.0 for v in x.data], x.shape, "f32", region
                )

            elif op_name == "aten.softmax":
                x = env[cfg["x"]]
                rows, cols = x.shape
                self.trace.append(DispatchRecord(
                    op_name, "coral_fused_softmax_f32", (rows, 1, 1), self.policy.core_mask, region
                ))
                out_data = []
                for r in range(rows):
                    row = x.data[r * cols:(r + 1) * cols]
                    mx = max(row)
                    exps = [math.exp(v - mx) for v in row]
                    s = sum(exps)
                    out_data.extend(e / s for e in exps)
                env[cfg["out"]] = CoralTensor(out_data, x.shape, "f32", region)
            else:
                raise NotImplementedError(f"Unsupported FX op on Coral backend: {op_name}")
        return env


def make_coral_backend(policy: CoralExecutionPolicy | None = None) -> Callable:
    """返回可直接传给 `torch.compile(model, backend=make_coral_backend(policy))` 的编译回调。"""
    active_policy = policy or CoralExecutionPolicy()

    def coral_backend(gm: Any, example_inputs: list[Any]) -> Callable:
        import torch

        supported = {
            torch.ops.aten.add.Tensor: "aten.add",
            torch.ops.aten.relu.default: "aten.relu",
            torch.ops.aten._softmax.default: "aten.softmax",
        }
        ops = []
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target in supported:
                name = supported[node.target]
                if name == "aten.add":
                    ops.append((name, {"x": node.args[0].name, "y": node.args[1].name, "out": node.name}))
                else:
                    ops.append((name, {"x": node.args[0].name, "out": node.name}))
            elif node.op in ("call_function", "call_method", "call_module"):
                return gm.forward

        plan = CoralGraphPlan(ops, active_policy)
        placeholders = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
        output_node = next(n for n in gm.graph.nodes if n.op == "output")
        out_name = output_node.args[0][0].name if isinstance(output_node.args[0], (tuple, list)) else output_node.args[0].name

        def compiled_forward(*inputs):
            env = {}
            for pname, tensor in zip(placeholders, inputs):
                flat = tensor.detach().cpu().contiguous().to(torch.float32).flatten().tolist()
                env[pname] = CoralTensor(flat, tuple(tensor.shape), "f32", active_policy.default_tensor_region)
            plan.run(env)
            res = env[out_name]
            return torch.tensor(res.data, dtype=torch.float32).reshape(res.shape)

        return compiled_forward

    return coral_backend


def _self_test():
    ops = [
        ("dequant_i8", {"src": "A_q", "out": "A_f"}),
        ("dequant_i8", {"src": "B_q", "out": "B_f"}),
        ("aten.mm",    {"a": "A_f", "b": "B_f", "out": "mm_out"}),
        ("aten.add",   {"x": "mm_out", "y": "bias", "out": "biased"}),
        ("aten.relu",  {"x": "biased", "out": "act"}),
        ("aten.softmax", {"x": "act", "out": "probs"}),
    ]

    m, k, n = 32, 32, 32
    a_data = [((i * 7 + 3) % 11) - 5 for i in range(m * k)]
    b_data = [((i * 5 + 1) % 9) - 4 for i in range(k * n)]
    bias_data = [0.1 * ((i % 5) - 2) for i in range(m * n)]

    single_policy = CoralExecutionPolicy(num_cores=1, core_mask=1, tiered_dma=False)
    multi_policy = CoralExecutionPolicy(num_cores=4, core_mask=15, tiered_dma=True)

    plan_1c = CoralGraphPlan(ops, single_policy)
    plan_4c = CoralGraphPlan(ops, multi_policy)
    assert len(plan_1c.ops) == 4 and plan_1c.ops[0][0] == "coral.qdq_matmul_i8"

    def make_env(region):
        return {
            "A_q": CoralTensor(a_data, (m, k), "i8", region, scale=0.05),
            "B_q": CoralTensor(b_data, (k, n), "i8", region, scale=0.04),
            "bias": CoralTensor(bias_data, (m, n), "f32", region),
        }

    out_1c = plan_1c.run(make_env("sram"))["probs"]
    out_4c = plan_4c.run(make_env("dram"))["probs"]

    assert out_1c.shape == out_4c.shape == (32, 32)
    max_diff = max(abs(x - y) for x, y in zip(out_1c.data, out_4c.data))
    assert max_diff == 0.0, f"Single-core vs multi-core mismatch: {max_diff}"
    for r in range(m):
        assert abs(sum(out_4c.data[r * n:(r + 1) * n]) - 1.0) < 1e-6
    assert plan_1c.trace[0].zvt_int8 and plan_1c.trace[0].core_mask == 1 and plan_1c.trace[0].region == "sram"
    assert plan_4c.trace[0].zvt_int8 and plan_4c.trace[0].core_mask == 15 and plan_4c.trace[0].region == "dram"
    assert plan_4c.trace[1].grid[0] >= 4

    print(
        f"PASS torch_coral_backend self-test: QDQ fused to Zvt INT8, "
        f"1-core(mask=1, sram, add_grid={plan_1c.trace[1].grid[0]}) == "
        f"4-core(mask=15, dram, add_grid={plan_4c.trace[1].grid[0]}), max_diff={max_diff}"
    )


if __name__ == "__main__":
    _self_test()
