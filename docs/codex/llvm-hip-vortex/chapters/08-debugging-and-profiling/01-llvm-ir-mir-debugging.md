# L08.1 LLVM/Clang 编译器排错实战：print-changed、opt-bisect、MIR 截断与 llvm-reduce

改 LLVM 后端代码最怕两件事：**① 改完不知道被哪个 Pass 破坏了**；**② 复现用例几百行，每次调一次都要重编整份 `.hip` 跑 30 秒**。这一节把 LLVM 工程师日常最高频的 5 把“手术刀”整理成直接可复制的命令套路（全部封装在 [`examples/l08/debug_pipeline.sh`](../../examples/l08/debug_pipeline.sh)）。

## 一、看清流水线里到底发生了什么：`-print-changed` 与 `-filter-print-funcs`

不要一上来就开 `-print-after-all`（一个中等 kernel 会吐出几十万行 IR/MIR）。在 LLVM 23 中，优先用**只打印发生改动的 Pass** + **按函数名过滤**：

```bash
# 1) 只看目标核函数在 IR 优化与 CodeGen 中每一步的差异
llc -mtriple=riscv64 -mcpu=vortex -O2 \
  -print-changed=diff \
  -filter-print-funcs=_Z6vecaddPKfS0_Pfi \
  vecadd.ll -o vecadd.s 2> pipeline.diff

# 2) 如果是从 clang 入口调试，用 -mllvm 透传给后端
clang++ -cc1 -triple riscv64-unknown-elf -target-cpu vortex \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-feature +zicsr -target-feature +zifencei -target-feature +zicond -target-feature +xvortex \
  -target-abi lp64d -x hip -fcuda-is-device -O2 \
  -mllvm -print-after=riscv-vortex-divergence \
  -mllvm -print-after=riscv-expand-pseudo \
  vecadd.hip -S -o vecadd.s
```

**定向打开自己 Pass 的 `LLVM_DEBUG(...)` 日志**（需编译 LLVM 时开 `-DLLVM_ENABLE_ASSERTIONS=ON`，正是我们 `build.md` 的基线配置）：

```cpp
// 在 RISCVVortexDivergencePass.cpp 顶部定义调试通道名：
#define DEBUG_TYPE "riscv-vortex-divergence"
// 代码里写：
LLVM_DEBUG(dbgs() << "Split site in " << BB.getName()
                  << " -> IPDOM " << IPDOM->getName()
                  << " (domLevel=" << Level << ")\n");
```

运行时只打开指定通道，输出极其干净：
```bash
llc -mtriple=riscv64 -mcpu=vortex -O2 \
  -debug-only=riscv-vortex-divergence,riscv-vortex-simt-bundle,isel \
  vecadd.ll -o /dev/null
```

## 二、`-O0 PASS / -O2 FAIL` 终极武器：`-opt-bisect-limit` 二分定位

当你发现同一个 kernel 在 `-O0` 下输出全对、一开 `-O2` 就算错，**千万别盲猜**，直接用 LLVM 内置的 `opt-bisect-limit` 二分查找具体是第几个 Pass 改坏了代码：

```bash
# 第 1 步：传 -1 让编译器打印出所有运行的优化 Pass 编号（例如共 180 个）
llc -mtriple=riscv64 -mcpu=vortex -O2 -opt-bisect-limit=-1 vecadd.ll -o /dev/null 2>&1 \
  | tail -n 20

# 第 2 步：二分搜索 N（比如先试 90 -> 45 -> 67 ...），用你的验证脚本测生成的汇编/SimX
llc -mtriple=riscv64 -mcpu=vortex -O2 -opt-bisect-limit=67 vecadd.ll -o vecadd.o
# 若 66 通过、67 失败，打印出的第 67 号 Pass 就是唯一罪魁祸首！
```

常见在 Vortex 上被 `-opt-bisect-limit` 抓出来的“惯犯”：
- `SimplifyCFG` / `InstCombine`：把 `if/else` 折叠成浮点 `select`（触发 [L05.3](../05-simt-isel-and-mir/03-machine-branch-and-zicond.md) 的 `emitSelectPseudo`）；
- `LoopIdiomRecognize`：把初始化循环改写成 `memset`（需 [L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md) 的 `-disable-loop-idiom-all`）；
- `GVN` / `MachineScheduler`：当 `VX_BAR` 漏标 `mayLoad/mayStore` 或 `IntrNoMem` 写错时把访存跨屏障重排；
- `BranchFolder` / `MachineBlockPlacement`：把 `VX_SPLIT` 与紧随其后的条件分支拆开。

## 三、把后端 Bug 截成 20 行 `.mir` 秒级单测（`-stop-before` + `-run-pass`）

在调试 `RISCVVortexSIMTBundlePass`、`RISCVExpandPseudo` 或 `RISCVVortexVerifySIMTPass` 时，完全不需要每次从 `.hip` 重跑全流水线：

```bash
# 1) 在目标 Pass 运行之前把完整的机器中间表示序列化成 .mir 文件
llc -mtriple=riscv64 -mcpu=vortex -O2 \
  -stop-before=riscv-expand-pseudo \
  vecadd.ll -o repro.mir

# 2) 只跑这一个 Pass（耗时 < 50ms！），并全程打开机器验证器
llc -mtriple=riscv64 -mcpu=vortex \
  -run-pass=riscv-expand-pseudo \
  -verify-machineinstrs \
  repro.mir -o -

# 3) 也可以串联两个相邻 Pass（验证捆绑 -> 展开 -> 终检）
llc -mtriple=riscv64 -mcpu=vortex \
  -run-pass=riscv-vortex-simt-bundle,riscv-expand-pseudo,riscv-vortex-verify-simt \
  -verify-machineinstrs \
  repro.mir -o -
```

截出来的 `repro.mir` 删掉无关基本块后，直接加上 `; RUN:` 和 `; CHECK:` 就是一条高价值 `lit` 回归测试（参考 [`examples/l05/split-bundle.mir`](../../examples/l05/split-bundle.mir)）！

## 四、自动把 500 行崩溃 IR 缩减成 10 行：`llvm-reduce`

遇到 `llc` 断言崩溃（例如 `Assertion 'TokReg != CondReg' failed`）或 `VerifySIMTPass` 报错时，用 `llvm-reduce` 全自动瘦身：

```bash
# 1) 写一个 4 行判定脚本 is_bug.sh（返回 0 表示“Bug 仍在复现”）
cat <<'EOF' > /tmp/is_bug.sh
#!/usr/bin/env bash
/home/kaikai/vortex-word/build/llvm/bin/llc \
  -mtriple=riscv64 -mcpu=vortex -O2 -verify-machineinstrs "$1" -o /dev/null 2>&1 \
  | grep -Fq "Vortex SIMT violation"
EOF
chmod +x /tmp/is_bug.sh

# 2) 让 llvm-reduce 自动把 big_kernel.ll 缩成最小复现 reduced.ll
/home/kaikai/vortex-word/build/llvm/bin/llvm-reduce \
  --test=/tmp/is_bug.sh \
  big_kernel.ll -o reduced.ll
```

几秒到几十秒后，`reduced.ll` 里只会剩下触发 Bug 所需的 10～20 行最简 IR，一眼就能看清根因。

## 五、SelectionDAG 可视化与 ISel 匹配失败定位

当你在 [L02.3](../02-riscv-target-and-mc/03-intrinsic-builtin-isel.md) 写了 TableGen `Pat<...>` 却报 `LLVM ERROR: Cannot select: intrinsic %llvm.riscv.vortex....` 时：

```bash
llc -mtriple=riscv64 -mcpu=vortex -debug-only=isel test.ll -o /dev/null 2>&1 \
  | rg -C 6 'ISEL: Starting selection|Match failed|Cannot select'
```

90% 的 `Cannot select` 只有三个原因：
1. **类型宽度不对**：RV64 上 `GPR` 合法类型是 `i64`，而 `Pat` 写了 `i32`；
2. **谓词没满足**：`Predicates = [HasVendorXVortex, IsRV64]` 漏传了 `-mcpu=vortex` 或 `-mattr=+xvortex`；
3. **节点带链（Chain）没匹配**：非 `IntrNoMem` 的 intrinsic（如 `int_riscv_vortex_barrier`、`int_riscv_vortex_split`）在 DAG 中是 `INTRINSIC_VOID` 或 `INTRINSIC_W_CHAIN`（带输入/输出 Chain），若手写 SDNode 模式漏了 `SDNPHasChain` 就会匹配失败（直接用 `Pat<(int_riscv_vortex_...), ...>` 时 TableGen 会自动处理 Chain）。

## 常见反例

| 反例 | 为什么浪费时间 |
|---|---|
| 不加 `-filter-print-funcs` 直接跑 `-print-after-all` | 日志淹没在几十个无关 helper 里，根本找不到改动点 |
| 遇到 `-O0 PASS / -O2 FAIL` 手工删改源码猜原因 | 删一行源码可能连带改变内联和寄存器分配；用 `-opt-bisect-limit` 才能锁定精确 Pass |
| 写完 Pass 调试时不加 `-verify-machineinstrs` | 破坏了隐式寄存器活跃信息（`Kill`/`Dead`/`LiveIn`），埋雷到后面随机崩 |

## 这一节的产出

- 掌握 5 套 LLVM 23 精准排错工作流，并可直接运行配套脚本 [`examples/l08/debug_pipeline.sh`](../../examples/l08/debug_pipeline.sh)。

---

[上一节 · L07.3](../07-driver-and-runtime/03-streams-events-and-lifetime.md) · [本章目录](README.md) · [下一节 · L08.2](02-simx-trace-and-disasm.md)
