# L00.2 Vortex 执行模型、CUSTOM0/1 编码与硬件 IPDOM 栈

要为 Vortex 写 LLVM 后端，不能停留在“GPU 是多线程 SIMT”这种泛泛概念上——你必须精确掌握三个硬件事实：**标量指令如何在 warp 上执行**、**CUSTOM0 全部指令的位段布局**、以及 **SimX `wctl_unit.cpp` 中硬件 IPDOM 栈的真实状态机**。

## 一、三层硬件组织与参数红线

核对本机 `vortex/VX_config.toml`（默认配置）：

```toml
VX_CFG_NUM_CLUSTERS = 1
VX_CFG_NUM_CORES    = 1
VX_CFG_NUM_WARPS    = 4       # 每 core 4 个硬件 warp slot
VX_CFG_NUM_THREADS  = 4       # 每 warp 4 个 lane（不是 32！）
VX_CFG_NUM_BARRIERS = 8       # 每 core 8 个硬件屏障槽
VX_CFG_EXT_M_ENABLE = true
VX_CFG_EXT_F_ENABLE = true
VX_CFG_EXT_D_ENABLE = true    # XLEN=64 时自动开启
VX_CFG_EXT_ZICOND_ENABLE = true
VX_CFG_EXT_A_ENABLE = false   # 默认关闭！
VX_CFG_EXT_C_ENABLE = false   # 默认关闭！
VX_CFG_LMEM_ENABLE  = true    # 片上本地共享内存开启
```

由此推出本书所有实验与编译器的硬件基线约束：
- **每 warp 4 lane**（`full_mask = 0xF`，绝不可硬编码 `0xFFFFFFFF`）；
- **单 core 最大每 block 线程数 `maxThreadsPerBlock = 4 × 4 = 16`**（绝不可硬编码 `block=256` 或 SGEMM `T=16`）；
- **标量取指、并行执行**：一条 `add a0, a1, a2` 没有被向量化，而是 warp 内 4 个 lane 共享取指与译码，各自用本 lane 寄存器堆的 `a1/a2` 写本 lane 的 `a0`，受 **active thread mask（`tmask`）** 门控。这就是为什么编译器可以直接复用 LLVM `RISCV` 标量代码生成——直到出现**线程相关条件分支（分歧）**。

## 二、CUSTOM0 全部核心指令位段表（核对自 `sim/simx/decode.cpp` 与 `vx_intrinsics.h`）

标准 R 型 32 位指令布局：

```text
位段    31..25   24..20   19..15   14..12   11..7   6..0
字段    funct7   rs2      rs1      funct3   rd      opcode (CUSTOM0 = 0x0b = 0001011)
```

核对 `vortex/sim/simx/decode.cpp` 第 1000–1080 行，`CUSTOM0 (0x0b)` 按 `funct7` 分为两大族：

### 族 1：`funct7 = 0b0000000`（Warp 控制与同步）

| funct3 | 指令 | 固定位段 / 模式位 | 操作数 | 硬件语义 |
|---|---|---|---|---|
| `0` | `vx_tmc` | `rd=0, rs2=0` | `rs1` (mask) | 将当前 warp 的 `tmask` 设为 `rs1`；`rs1=0` 时停机/退役本 warp |
| `1` | `vx_wspawn` | `rd=0` | `rs1` (num_warps), `rs2` (pc) | 激活指定数量 warp 并跳到 `pc`（KMU 模式下用户 kernel 不直接用） |
| `2` | `vx_split` / `vx_split_n` | `rs2=0` 正谓词 / `rs2=1` 反谓词 | `rd` (token), `rs1` (pred) | 分歧入栈，返回压栈前 IPDOM 栈深 `token` |
| `3` | `vx_join` | `rd=0, rs2=0` | `rs1` (token) | IPDOM 汇合（第一次翻转 mask 跳回 `PC+4`，第二次弹栈恢复） |
| `4` | `vx_bar` | `rd=0` | `rs1` (bar_id), `rs2` (num_warps) | 同步屏障：等待 `num_warps` 个 warp 到达同一 `bar_id` |
| `5` | `vx_pred` / `vx_pred_n` | `rd=0` 正谓词 / `rd=1` 反谓词 | `rs1` (pred), `rs2` (fallback_mask) | 按谓词直接掩码化 `tmask`（不压 IPDOM 栈） |
| `6` | `vx_bar.arrive` / `wait` | `rd!=0` arrive / `rd=0` wait | `rd`, `rs1`, `rs2` | 分离到达/等待屏障 |
| `7` | `vx_wsync` | `rd=0, rs1=0, rs2=0` | 无 | 等待本 warp 所有在途长延迟指令排空 |

### 族 2：`funct7 = 0b0000001`（Warp 级投票与洗牌）

| funct3 | 指令 | 固定位段 | 操作数 | 硬件语义 |
|---|---|---|---|---|
| `0` | `vx_vote_all` | `rs2=0` | `rd`, `rs1` (pred) | 当前所有活跃 lane 的 `pred` 非零则返回 1，否则 0 |
| `1` | `vx_vote_any` | `rs2=0` | `rd`, `rs1` (pred) | 任一活跃 lane 的 `pred` 非零则返回 1 |
| `2` | `vx_vote_uni` | `rs2=0` | `rd`, `rs1` (pred) | 所有活跃 lane 的 `pred` 布尔值完全一致则返回 1 |
| `3` | `vx_vote_ballot` | `rs2=0` | `rd`, `rs1` (pred) | 返回活跃 lane 的谓词位图 |
| `4..7` | `vx_shfl_{up,down,bfly,idx}` | — | `rd`, `rs1` (val), `rs2` (b/c/mask) | warp 内寄存器洗牌 |

**手算校验两例**：
- `vx_tmc a0`（`funct7=0, rs2=0, rs1=10, funct3=0, rd=0, opcode=0x0b`）→ `0x0005000b`（小端 `0b 00 05 00`）；
- `vx_vote_all a0, a1`（`funct7=1, rs2=0, rs1=11, funct3=0, rd=10, opcode=0x0b`）→ `0x0205850b`（小端 `0b 85 05 02`）。

**特别警惕两处位段陷阱**：
1. `SPLIT.N` 的 `rs2=1` 和 `PRED.N` 的 `rd=1` 是**模式位**，不是读写 `x1 (ra)`；
2. `VOTE` 族在 `funct7=1`，绝不能写成 `funct7=0, funct3=5`（那是 `PRED`）。

## 三、硬件 IPDOM 栈源码剖析（`sim/simx/wctl_unit.cpp`）

**这是整个 SIMT 编译器最关键的一段硬件代码**。直接看 SimX `wctl_unit.cpp` 第 104–156 行的真实执行逻辑（精简保留核心语义）：

```cpp
// sim/simx/wctl_unit.cpp
case WctlType::SPLIT: {
  Word next_pc = trace->PC + 4;              // 关键！硬件记住的是紧跟 SPLIT 的下一条指令地址
  for (uint32_t t = 0; t < num_threads; ++t) {
    auto cond = (rs1_data.at(t).i & 0x1) ^ not_pred;
    then_tmask[t] = warp.tmask.test(t) && cond;
    else_tmask[t] = warp.tmask.test(t) && !cond;
  }
  bool is_divergent = then_tmask.any() && else_tmask.any();
  auto stack_size = warp.ipdom_stack.size();
  // 所有线程的 rd 写入压栈前的栈深（token）
  dst_data[t].i = stack_size;
  if (is_divergent) {
    // 优先执行活跃 lane 更少的一侧，把最大 IPDOM 栈深压缩到 O(log W)！
    next_tmask = (then_tmask.count() <= else_tmask.count()) ? then_tmask : else_tmask;
    warp.ipdom_stack.emplace(/*orig_tmask=*/warp.tmask, /*else_PC=*/next_pc);
  }
  core_->setTmask(trace->wid, next_tmask);
} break;

case WctlType::JOIN: {
  auto stack_ptr = rs1_data.at(thread_last).u;
  if (stack_ptr != warp.ipdom_stack.size()) { // 若当初 SPLIT 未发生真分歧，这里直接 no-op！
    if (warp.ipdom_stack.top().fallthrough) {
      // 第二次到达 JOIN：两侧都跑完了，恢复原始 mask 并弹栈
      next_tmask = warp.ipdom_stack.top().orig_tmask;
      warp.ipdom_stack.pop();
    } else {
      // 第一次到达 JOIN：翻转 mask 到另一侧，并把 PC 跳回当初保存的 SPLIT_PC + 4！
      next_tmask = ~warp.tmask & warp.ipdom_stack.top().orig_tmask;
      warp.PC = warp.ipdom_stack.top().else_PC;
      warp.ipdom_stack.top().fallthrough = true;
    }
  }
  core_->setTmask(trace->wid, next_tmask);
} break;
```

读懂这 40 行硬件代码，直接推导出**编译器后端必须死守的四条铁律**：

1. **`if/else` 只需一对 `vx_split` + `vx_join`**，绝不是嵌套两次 `split(p)` / `split(~p)`：因为第一次到 `vx_join` 时硬件会自动翻转 mask 并把 PC 跳回 `SPLIT_PC + 4` 处的条件分支，从而执行另一侧！
2. **`PC + 4` 紧邻铁律**：`vx_split` 压栈的是 `PC + 4`，因此 **`vx_split` 后面紧挨着的下一条 32 位指令必须是对应的条件分支（`beq`/`bne`）**。如果寄存器分配或指令调度在两者中间插了一条 `lw`/`mv`/`addi`，第二次翻转回来时会重复执行那条被插进去的指令，甚至把条件寄存器破坏掉！第 5 章将用 `PseudoVXSplitBeq` 从机制上根治这个问题。
3. **执行顺序不确定性**：硬件为了最小化栈深，会先跑 `then_tmask` 和 `else_tmask` 中 `count()` 更少的一侧。因此编译器绝不能假设 `then` 永远先于 `else` 执行。
4. **共享 IPDOM 块必须严格 LIFO 逆序 `vx_join`**：`JOIN` 比较的是 `stack_ptr != ipdom_stack.size()` 并始终操作 `ipdom_stack.top()`。如果外层 `t_outer` 的 `vx_join` 排在内层 `t_inner` 之前，外层会把内层栈帧错误翻转或弹掉，直接触发 `IPDOM stack is empty!` 崩溃。

## 四、Vortex 完整 CSR 地址表（核对自 `vortex/build64/sw/VX_types.h`）

| CSR 名称 | 地址 | 语义 | uniformity | 对应 HIP / 后端用途 |
|---|---|---|---|---|
| `VX_CSR_THREAD_ID` | `0xCC0` | warp 内 lane 编号（0..3） | **divergent** | 仅用于 warp 内运算，**绝不等于 `threadIdx.x`** |
| `VX_CSR_WARP_ID` | `0xCC1` | core 内 warp 槽号（0..3） | divergent | 底层调度识别 |
| `VX_CSR_CORE_ID` | `0xCC2` | core 编号 | uniform | 底层硬件识别 |
| `VX_CSR_ACTIVE_THREADS` | `0xCC4` | 当前活跃 `tmask` | **divergent 且易变** | `__activemask()`；严禁标 `IntrNoMem`/`pure` |
| `VX_CSR_MHARTID` | `0xF14` | 全局硬件线程 ID | divergent | `vx_start.S` 按此切分每线程独立栈 |
| `VX_CSR_CTA_ID` | `0xCD0` | 当前 CTA 在 core 内的局部 ID | uniform | `vx_bar` 的 `bar_id`（第 6 章） |
| `VX_CSR_CTA_RANK` | `0xCD1` | 本 warp 在 CTA 内的子组编号 | uniform (warp 内) | `get_sub_group_id()` |
| `VX_CSR_CTA_SIZE` | `0xCD2` | 本 CTA 包含的 warp 总数 | uniform | `vx_bar` 的 `num_warps`（第 6 章） |
| `VX_CSR_CTA_THREAD_ID_{X,Y,Z}` | `0xCD3`–`0xCD5` | CTA 内线程坐标 | **divergent** | `threadIdx.{x,y,z}`（第 4 章） |
| `VX_CSR_CTA_BLOCK_ID_{X,Y,Z}` | `0xCD6`–`0xCD8` | Grid 内 CTA 坐标 | uniform | `blockIdx.{x,y,z}` |
| `VX_CSR_CTA_BLOCK_DIM_{X,Y,Z}` | `0xCD9`–`0xCDB` | Block 维度 | uniform | `blockDim.{x,y,z}` |
| `VX_CSR_CTA_GRID_DIM_{X,Y,Z}` | `0xCDC`–`0xCDE` | Grid 维度 | uniform | `gridDim.{x,y,z}` |
| `VX_CSR_CTA_LMEM_ADDR` | `0xCDF` | 本 CTA 独享 LMEM 基址 | uniform | `__shared__` (`addrspace(3)`) 基址（第 6 章） |
| `VX_CSR_CTA_ENTRY` | `0xCE1` | 本次 launch 的 kernel 入口 PC | uniform | `vx_start.S` 跳入 `kernel_pc` |
| `VX_CSR_MSCRATCH` | `0x340` | 本次 launch 参数区地址 | uniform | `vx_start.S` 装入 `a0` 传给 wrapper |

## 常见反例

| 反例 | 为什么致命 |
|---|---|
| 凭直觉写 `if/else` 为两次嵌套 `split(p)` 与 `split(~p)` | 逻辑上得到空掩码且违背 `wctl_unit.cpp` 的单对 IPDOM 语义 |
| 忽略 `PC + 4` 铁律，允许调度器在 `vx_split` 与 `beq` 之间插指令 | 第一次 `vx_join` 跳回 `PC+4` 时重复执行中间指令，产生难以追踪的数据损坏 |
| 用 `VX_CSR_THREAD_ID (0xCC0)` 实现 `threadIdx.x` | `block=4` 时碰巧全对，`block=8`（跨 2 warp）立刻错位 |
| 把 `VX_CSR_ACTIVE_THREADS (0xCC4)` 标为 `IntrNoMem` | O2 下被 LICM/CSE 外提出分支，读到过期掩码 |

## 这一节的产出

- 能对着 `wctl_unit.cpp` 手工画出一段 `if/else` 与两层嵌套 `if` 在 4-lane warp 下的 IPDOM 栈入栈/翻转/弹栈轨迹。
- 记住四条硬件铁律（单对 IPDOM、`PC+4` 紧邻、先跑小分支、LIFO 逆序 join）与 `0xCD0`–`0xCE1` 全套 CTA CSR 地址。

---

[上一节 · L00.1](01-architecture-and-ladder.md) · [本章目录](README.md) · [下一节 · L00.3](03-boot-chain-and-vxbin.md)
