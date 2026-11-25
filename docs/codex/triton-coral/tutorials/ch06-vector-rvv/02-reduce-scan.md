# 6.2 节：实现 sum/max、并列 argmax 与整数扫描

## 1. 这节课做什么

`S5-02` 从真实 Triton 源码识别 `tt.reduce` 的 combine region 和 `tt.scan` 的 axis。先接连续一维 i32。输入是逻辑 block 的有效区间，长度由运行时 `N` 决定。

## 2. 实现规则与源码

[collectives.c](../../examples/ch06/collectives.c) 提供能单独交叉编译的 RVV 内核。把已有的 shape、stride、mask 合法化放在调用它之前。正式 lowering 可以把同样的算法表达成 Vector IR，再降到 RISC-V intrinsic。

| 操作 | 本课实现 |
| --- | --- |
| sum | 初值为 0。每轮按实际 `vl` 取数，`vredsum.vs` 的 lane 0 作为下一轮种子。 |
| signed max | 初值为 `INT32_MIN`，使用 `vredmax.vs`。比较保持有符号语义。 |
| argmax | 找到最大值后，从输入首元素寻找第一次匹配。覆盖并列最大值以及唯一输入等于 `INT32_MIN`。 |
| inclusive scan | 每段用 `vslideup` 和加法计算前缀，叠加上一段末值，再用本段最后一个有效 lane 更新 carry。 |

累加使用 i32 位模式；每轮的输入指针、输出指针和余量同步更新。G5 首批用例只处理连续有效区。一般 mask 带空洞时仍要保留逐 lane 谓词，并明确 masked load 的 `other` 如何参与归约。

## 3. 验证

直接运行 [6.3 的命令](03-rvv-instructions.md#2-编译运行并检查指令)。覆盖 `N=1/3/37/1000` 的 sum/max、两个 argmax 边界和 37 个前缀结果。`rvv.dis` 保存归约和扫描指令，`ttir/` 供核对 combine 与 axis。
