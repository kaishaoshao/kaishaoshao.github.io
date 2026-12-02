# L00.2 Vortex 微架构全景、ISA/CSR 编码与对编译器的八大深层影响

要为 Vortex 写 LLVM 后端，不能停留在“GPU 是多线程 SIMT”这种泛泛概念上——编译器里每一个 Pass 的存在理由、每一条看似苛刻的约束，**背后都对应着 Vortex 硬件源码里的某一段真实逻辑**。这一节把四个地基一次讲透：**Vortex 微架构全景与流水线**、**CUSTOM0 全指令位段**、**`wctl_unit.cpp` 硬件 IPDOM 状态机**、以及 **Vortex 架构对 LLVM 编译器影响最深的八个维度**。

## 一、Vortex 微架构全景：五层组织、按序 SIMT 流水线与存储层次

核对本机 `vortex/VX_config.toml`（默认配置）与 `sim/simx/{processor,socket,core,cta_dispatcher}.*`：

```toml
VX_CFG_NUM_CLUSTERS = 1
VX_CFG_SOCKET_SIZE  = 1       # 每 socket 1 个 core
VX_CFG_NUM_CORES    = 1
VX_CFG_NUM_WARPS    = 4       # 每 core 4 个硬件 warp slot
VX_CFG_NUM_THREADS  = 4       # 每 warp 4 个 lane（SIMD_WIDTH = 4，不是 32！）
VX_CFG_NUM_BARRIERS = 8       # 每 core 8 个硬件屏障槽
VX_CFG_ICACHE_ENABLE = true   # Socket 级 L1 I-Cache
VX_CFG_DCACHE_ENABLE = true   # Socket 级 L1 D-Cache（默认关闭 L2/L3 时兼任 LLC）
VX_CFG_LMEM_ENABLE   = true   # Core 片上本地共享内存（Scratchpad，Bank 数 = LSU lane 数）
VX_CFG_LSU_STACK_INTERLEAVE_ENABLE = true  # 每线程私有栈跨 lane 交错访问优化
VX_CFG_EXT_M_ENABLE = true
VX_CFG_EXT_F_ENABLE = true
VX_CFG_EXT_D_ENABLE = true    # XLEN=64 时自动开启
VX_CFG_EXT_ZICOND_ENABLE = true
VX_CFG_EXT_A_ENABLE = false   # 默认关闭！
VX_CFG_EXT_C_ENABLE = false   # 默认关闭！
VX_CFG_EXT_TFU_ENABLE = false # 超越函数单元默认关闭！
```

把整颗 Vortex 芯片（SimX / RTL）的层次与数据流画成一张全景图：

```text
Host Runtime (libhipvortex -> vortex2.h)
  │  提交 vx_launch_info_t { kernel, args_host, grid_dim, block_dim, lmem_size }
  ▼
[Processor] Command Processor (CP Ring) + KMU (Kernel Management Unit) + Global DRAM / (可选 L3)
  │
  ▼
[Cluster]  (默认 1) ── 可选 L2 Cache（默认关闭）
  │
  ▼
[Socket]   (默认 1) ── 共享 L1 I-Cache / L1 D-Cache（默认开）+ 可选 DXA/TEX/RTU
  │
  ▼
[Core]     (默认 1)
  ├─ CTA Dispatcher（硬件派发 Block -> Warp，写 0xCD0..0xCDF CSR，分配每 CTA 屏障槽与 LMEM 槽）
  ├─ Warp Scheduler（4 Warp Slot，各自独立 PC、tmask、硬件 IPDOM 栈）+ 8 硬件 Barrier 槽
  ├─ 6 级按序 SIMT 流水线（核对 sim/simx/core.cpp）：
  │    Schedule/Fetch ─→ Decode ─→ IBuffer ─→ Scoreboard / OPC (Per-Lane RegFile)
  │                                               │
  │                  ┌────────────────────────────┼───────────────────────┐
  │                  ▼                            ▼                       ▼
  │             ALU (4 lane)                 FPU (4 lane)            LSU (4 lane)       SFU / WCTL
  │        标量算术/Zicond/Br/Vote/Shfl     FP32/FP64/FMA/FSQRT    Global D$ / LMEM    SPLIT/JOIN/BAR/TMC/CSR
  │                  └────────────────────────────┴───────────────────────┘
  │                                               ▼
  │                                            Commit（按 tmask 掩码写回各 lane 寄存器堆）
  └─ 存储三层视角：
       1) 每 lane 私有寄存器堆（32×64b GPR + 32×64b FPR）
       2) 每 lane 私有栈（全局内存高址区按 MHARTID 切分，栈交错开启）
       3) Core 片上 Scratchpad LMEM（按 CTA 切分，基址经 CSR 0xCDF 给出，多 Bank 并行）
```

由微架构直接锁定本书所有实验与编译器的四条物理基线：
- **每 warp 4 lane**（`warpSize = 4`，`full_mask = 0xF`，绝不可硬编码 `32` 或 `0xFFFFFFFF`）；
- **单 core 最大每 block 线程数 `maxThreadsPerBlock = 4 × 4 = 16`**（绝不可硬编码 `block=256` 或 SGEMM `T=16`）；
- **标量指令流 + 隐式 SIMT 并行**：一条 `add a0, a1, a2` 没有被向量化，而是 warp 内 4 个 lane 共享取指与译码，各自用本 lane 寄存器堆的 `a1/a2` 写本 lane 的 `a0`，受 **active thread mask（`tmask`）** 门控；
- **按序发射 + Scoreboard 停顿**：没有乱序执行（OoO）窗口，隐藏访存与长延迟算术全靠 **多活跃 warp 切换** 和 **编译器指令调度 / 避免无谓寄存器 spill**。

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
| `5` | `vx_pred` / `vx_pred_n` | `rd=0` 正谓词 / `rd=1` 反谓词 | `rs1` (pred), `rs2` (fallback_mask) | 按谓词直接收缩 `tmask`（全假时回落 `rs2`，不压 IPDOM 栈） |
| `6` | `vx_bar.arrive` / `wait` | `rd!=0` arrive / `rd=0` wait | `rd`, `rs1`, `rs2` | 分离到达/等待屏障 |
| `7` | `vx_wsync` | `rd=0, rs1=0, rs2=0` | 无 | 等待本 warp 所有在途长延迟指令排空 |

### 族 2：`funct7 = 0b0000001`（Warp 级投票与洗牌）

| funct3 | 指令 | 固定位段 | 操作数 | 硬件语义 |
|---|---|---|---|---|
| `0` | `vx_vote_all` | `rs2=0` | `rd`, `rs1` (pred) | 当前所有活跃 lane 的 `rs1 & 1` 均为 1 则返回 1，否则 0 |
| `1` | `vx_vote_any` | `rs2=0` | `rd`, `rs1` (pred) | 任一活跃 lane 的 `rs1 & 1` 为 1 则返回 1 |
| `2` | `vx_vote_uni` | `rs2=0` | `rd`, `rs1` (pred) | 所有活跃 lane 的 `rs1 & 1` 完全一致则返回 1 |
| `3` | `vx_vote_ballot` | `rs2=0` | `rd`, `rs1` (pred) | 返回活跃 lane 的谓词位图 |
| `4..7` | `vx_shfl_{up,down,bfly,idx}` | — | `rd`, `rs1` (val), `rs2` (b/c/mask) | SIMD group 内跨 lane 寄存器洗牌 |

**手算校验两例**：
- `vx_tmc a0`（`funct7=0, rs2=0, rs1=10, funct3=0, rd=0, opcode=0x0b`）→ `0x0005000b`（小端 `0b 00 05 00`）；
- `vx_vote_all a0, a1`（`funct7=1, rs2=0, rs1=11, funct3=0, rd=10, opcode=0x0b`）→ `0x0205850b`（小端 `0b 85 05 02`）。

**特别警惕两处位段陷阱**：
1. `SPLIT.N` 的 `rs2=1` 和 `PRED.N` 的 `rd=1` 是**模式位**，不是读写 `x1 (ra)`；
2. `VOTE` / `SHFL` 族在 `funct7=1`，绝不能写成 `funct7=0, funct3=5`（那是 `PRED`）。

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
2. **`PC + 4` 紧邻铁律**：`vx_split` 压栈的是 `PC + 4`，因此 **`vx_split` 后面紧挨着的下一条 32 位指令必须是对应的条件分支（`beq`/`bne`）**，且 `$rd != $rs1`（不能覆写条件寄存器）。如果寄存器分配或指令调度在两者中间插了一条 `lw`/`mv`/`sd`，第二次翻转回来时会重复执行那条被插进去的指令！第 5 章将通过 Post-RA `RISCVVortexSIMTBundlePass` + `RISCVVortexVerifySIMTPass` 从机制上根治这个问题。
3. **执行顺序不确定性**：硬件为了最小化栈深，会先跑 `then_tmask` 和 `else_tmask` 中 `count()` 更少的一侧。因此编译器绝不能假设 `then` 永远先于 `else` 执行。
4. **共享 IPDOM 块必须严格 LIFO 逆序 `vx_join`**：`JOIN` 比较的是 `stack_ptr != ipdom_stack.size()` 并始终操作 `ipdom_stack.top()`。如果外层 `t_outer` 的 `vx_join` 排在内层 `t_inner` 之前，外层会把内层栈帧错误翻转或弹掉，直接触发 `IPDOM stack is empty!` 崩溃。

## 四、Vortex 完整 CSR 地址表（核对自 `vortex/build64/sw/VX_types.h`）

| CSR 名称 | 地址 | 语义 | uniformity | 对应 HIP / 后端用途 |
|---|---|---|---|---|
| `VX_CSR_THREAD_ID` | `0xCC0` | warp 内 lane 编号（0..3） | **divergent** | 仅用于 warp 内运算，**绝不等于 `threadIdx.x`** |
| `VX_CSR_WARP_ID` | `0xCC1` | core 内 warp 槽号（0..3） | uniform (warp 内) | 底层调度识别 |
| `VX_CSR_CORE_ID` | `0xCC2` | core 编号 | uniform | 底层硬件识别 |
| `VX_CSR_ACTIVE_THREADS` | `0xCC4` | 当前活跃 `tmask` | **uniform（但随控制流易变！）** | `__activemask()` / 循环保存掩码；**严禁标 `IntrNoMem`/`pure`** |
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

## 五、Vortex 架构对 LLVM 编译器后端影响最深的八大维度（全局设计总图）

读完上面硬件细节，最关键的问题是：**这些硬件特性到底如何倒逼 LLVM 23 `RISCV` 后端的设计决策？** 下面这张映射表把全书第 2～8 章所有硬核编译器改动全部归因回 Vortex 硬件本质：

| # | Vortex 架构特性（硬件真源） | 对 LLVM 编译器后端的深层影响 | 本书落点 |
|---|---|---|---|
| **1** | **标量 RV64 ISA + 隐式 SIMT 锁步**（无显式向量寄存器，靠 `tmask` 门控写回） | 可直接复用上游 `RISCV` 90% 的标量代码生成、寄存器分配与 `lp64d` ABI；但上游标量优化器完全不懂线程分歧，必须在 IR 层接入 `RISCVTTIImpl`（`ValueUniformity`）、`RISCVVortexUnifyExitNodesPass`、`StructurizeCFG` 与 `RISCVVortexDivergencePass` | [L04.1](../04-simt-ir-and-cfg/01-cta-and-uniformity.md)–[L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md) |
| **2** | **硬件 IPDOM 栈机制**（`PC+4` 紧邻、先跑小分支、LIFO 栈顶、栈深有限） | 决定 4 条后端生死线：① `[VX_SPLIT, BEQ/BNE]` 必须物理紧邻且禁止 `$rd == $rs1`（Post-RA 捆绑 + 终检）；② 共享 IPDOM 必须按 `DominatorTree` 深度逆序插 `vx_join`；③ **Divergent 循环回边绝不能每轮压栈**，必须走 `0xCC4` + `vx_vote_all` + `vx_pred_n` + `vx_tmc` 零压栈降级；④ 所有非内联 `__device__` 函数也必须经过 SIMT Pass | [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md)、[L05.1](../05-simt-isel-and-mir/01-pseudo-split-branch.md)–[L05.3](../05-simt-isel-and-mir/03-machine-branch-and-zicond.md) |
| **3** | **标量条件分支只读最高活跃 lane `thread_last`**（核对 `sim/simx/alu_unit.cpp:387`） | ① 任何**机器层凭空新增的条件分支**（如上游 `RISCVISelLowering::emitSelectPseudo` 展开浮点 `select`，或 `cmpxchg` 展开 `lr/sc` 循环）都会绕过 IR 分歧 Pass 导致静默算错，必须用 `+zicond` + 浮点 bitcast 拦截；② Divergent 循环退出必须**先**在当前活跃集做 uniform 跳转、**再**在出口块 `vx_tmc` 恢复掩码，否则 `thread_last` 读到休眠 lane 旧值陷入死循环 | [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md)、[L05.3](../05-simt-isel-and-mir/03-machine-branch-and-zicond.md)、[L06.3](../06-memory-and-sync/03-atomics-and-globals.md) |
| **4** | **统一 64 位平坦地址空间 + 硬件按 CTA 分配片上 LMEM（`0xCDF`）与多 Bank** | RISC-V ISA 没有独立的共享内存访存指令：前端用 `VortexAddrSpaceMap` 把 `__shared__` 标为 `addrspace(3)`，后端在 IR 层必须将全部 `addrspace(3)` 归零到 `csrr(0xCDF) + offset` 并清理残留全局符号（防止落入全局 `.bss`）；同时把 `static_lmem_bytes` 写入 `.vortex_kargs` 交给 `vx_launch_info_t.lmem_size`；代码/算子层需规避 `VX_CFG_LMEM_NUM_BANKS` 冲突 | [L06.1](../06-memory-and-sync/01-shared-mem-and-addrspace.md)、[L08.3](../08-debugging-and-profiling/03-perf-profiling-and-opt.md) |
| **5** | **多 CTA 同 Core 并发 + 8 槽硬件屏障（`0xCD0` / `0xCD2`）** | `__syncthreads()` 严禁硬编码 `bar_id=0`，必须读 `VX_CSR_CTA_ID (0xCD0)` 与 `VX_CSR_CTA_SIZE (0xCD2)`；IR intrinsic 严禁标 `IntrNoMem` 且必带 `IntrConvergent`，MIR `VX_BAR` 必标 `mayLoad=1, mayStore=1, hasSideEffects=1`，防止 `-O2` 把访存跨屏障重排或把屏障复制进分歧分支 | [L06.2](../06-memory-and-sync/02-barrier-and-memory-order.md) |
| **6** | **每硬件线程独立私有栈（`MHARTID` 切分）+ 32 寄存器 + 按序 Scoreboard** | ① 私有栈使 `%tok` 在 `RegAllocGreedy` 中 spill 到 `sd/ld (sp)` 在语义上完全安全，支持 Post-RA 捆绑主线；② 但按序流水线没有 OoO 隐藏延迟，每次 spill 都直打 LSU/D-Cache，且单 hart 栈空间有限，编译器必须严控栈帧膨胀（`byval` 只读结构体靠内联+SROA 消栈拷贝）与过度展开 | [L03.2](../03-kernel-abi-and-image/02-kentry-wrapper-and-abi.md)、[L05.2](../05-simt-isel-and-mir/02-token-ra-and-device-calls.md)、[L08.3](../08-debugging-and-profiling/03-perf-profiling-and-opt.md) |
| **7** | **KMU 单指针启动（`MSCRATCH → a0`）+ 裸机无 OS 链接环境（`link64.ld` / `VXSYMTAB`）** | 硬件不懂多参数 HIP 核函数：编译器必须自动生成 `RISCVVortexKEntryPass`（`__vx_kentry_*` 放入 `.vx_entry` 段 + 挂 `llvm.used` + `byval` 每 lane `alloca` 保护 + 导出 `.vortex_kargs`）；设备编译必须配 `-mcmodel=medany`、`-fno-math-errno` 和 `-mllvm -disable-loop-idiom-all`（防止优化器把循环改写成裸机缺失的 `memset`） | [L03.2](../03-kernel-abi-and-image/02-kentry-wrapper-and-abi.md)、[L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md)、[L07.1](../07-driver-and-runtime/01-clang-driver-and-offload.md) |
| **8** | **高度可配的扩展开关 + 4-lane Warp + `VX_VOTE` 单比特检查 + 预编译标量库风险** | ① `-mcpu=vortex` 严格对齐默认 `VX_config.toml`（开 `IMFD+Zicsr+Zifencei+Zicond+XVortex`，**关 A/C/TFU**），A 扩展原子双轨管理；② `VX_VOTE_*` 硬件只检 `rs1 & 1`，头文件必须先 `pred != 0` 归一化；③ 预编译标量 `libm.a` 内部无 `vx_split`，分歧调用需用 `-mcpu=vortex` 重编 `libm_vortex.a` 或走无分支设备快路径 | [L02.1](../02-riscv-target-and-mc/01-cpu-feature-and-kernel-attr.md)、[L06.3](../06-memory-and-sync/03-atomics-and-globals.md)、[L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md) |

> **一句话总结 Vortex 后端工程本质**：把标量 LLVM `RISCV` 后端改造成 Vortex SIMT 后端，**不是去重写一套代码生成器，而是围绕上面这 8 处“标量假设与 SIMT 硬件的摩擦带”，精准架设护栏与转换 Pass**。

## 常见反例

| 反例 | 为什么致命 |
|---|---|
| 凭直觉写 `if/else` 为两次嵌套 `split(p)` 与 `split(~p)` | 逻辑上得到空掩码且违背 `wctl_unit.cpp` 的单对 IPDOM 语义 |
| 忽略 `PC + 4` 铁律，允许调度器在 `vx_split` 与 `beq` 之间插指令 | 第一次 `vx_join` 跳回 `PC+4` 时重复执行中间指令，产生难以追踪的数据损坏 |
| 用 `VX_CSR_THREAD_ID (0xCC0)` 实现 `threadIdx.x` | `block=4` 时碰巧全对，`block=8`（跨 2 warp）立刻错位 |
| 把 `VX_CSR_ACTIVE_THREADS (0xCC4)` 标为 `IntrNoMem` | O2 下被 LICM/CSE 外提出分支，读到过期掩码 |
| 照搬桌面 GPU 经验默认 `warpSize=32` / `block=256` 或忽略按序流水线 spill 代价 | 触发越界或 `stall_lsu`/`stall_scrb` 暴涨 |

## 这一节的产出

- 掌握 Vortex 从 Command Processor / KMU 到 6 级按序 SIMT 流水线与三层存储的完整微架构图。
- 能对着 `wctl_unit.cpp` 手工画出 `if/else` 与两层嵌套 `if` 在 4-lane warp 下的 IPDOM 栈轨迹，并说清 Vortex 架构倒逼 LLVM 后端做出关键设计的 **8 大核心维度**。

---

[上一节 · L00.1](01-architecture-and-ladder.md) · [本章目录](README.md) · [下一节 · L00.3](03-boot-chain-and-vxbin.md)
