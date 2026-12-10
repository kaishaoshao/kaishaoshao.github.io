# 真实执行适配器协议（版本 2）

> 本规范从 [全书总目录](README.md) 拆出，供实现真实 Coral 设备/RTL 阶段门禁适配器（`G2–G10`）时查阅；初学第 0–3 章时无需细读本页。

## 协议契约与证据字段

适配器在编译和运行时仓库实现。当前教程提供样例、ABI 参考打包器和证据校验器。实现适配器后，使用 `run_stage.py` 核对同一次调用的产物和输出。

没有设备时先用 [adapter_stub.py](examples/adapter_stub.py)：它校验协议 2 请求后以退出码 2 失败，不写任何执行证据。设置 `export CORAL_ADAPTER="$CORAL_TUTORIAL/adapter_stub.py"` 后运行任一阶段命令，应看到 `FAIL: adapter failed for <case>`，并在该用例目录的 `adapter.log` 看到 `STUB_NO_DEVICE`。这能确认请求已生成、适配器被调用；它不会让门禁通过。

1. runner 用同一个 Python 解释器执行 `coral_test_adapter.py --request request.json --response response.json`。请求和响应使用 `protocol: 2`。`nonce`、`request_sha256`、`kernel_source_sha256` 和 `pipeline: current-mainline` 共同标识请求。runner 保留独立参考，只把 `output_bindings` 发给适配器。

   适配器从 `kernels` 按函数名导入源码。`kernel_source_sha256` 使用 `kernels.source_sha256()` 计算，覆盖该包下所有 `.py` 文件名和源码，以统一换行后按文件名排序编码。记录自己的代码包摘要，便于发现适配器加载了另一份源码。
2. 顶层 `build` 记录 Triton、LLVM 和 Coral 提交，以及 `target`、`abi`、`abi_version`、源码摘要和 pipeline。每个 `artifact` 是 `{path, sha256}`，相对路径位于本用例目录。执行步骤另记录 `invocation` 的 `api`、`backend`、`kernel`、`grid`、`request_sha256`、`step` 和调用产物 ELF 的哈希。
3. `aot` 的调用入口标为 `aot_bridge`。`jit` 通过 [jit_entry.py](examples/jit_entry.py) 调用 `kernel[grid](...)` 并确认选择 Coral driver。两种模式都要核对执行 ELF 与调用产物的身份。

| 模式 | 要保存的证据 |
| --- | --- |
| `frontend` | 源码生成的 `ttir`，以及成功的 `verification.ttir`。 |
| `ir` | TTIR 证据和 `llvm_dialect`，以及成功的 `verification.llvm_dialect`。`empty_kernel` 只需函数、参数和返回。 |
| `aot` / `jit` | TTIR、真实 `llir`/`elf`/`trace`、LLVM/ELF 验证结果、调用记录和完整 `outputs`。`execution` 为 `rtl` 或 `device`。 |
| 零 grid | 标准 JIT 调用记录、没有 launch 的轨迹和保持原样的输出。可以直接返回。 |

`same_session` 请求的每份 invocation 记录同一非空 `session_id` 和递增 `submission_seq`。`step_features` 指明该步需要的指令，反汇编及轨迹绑定到对应 kernel 的执行区间。`S8.state-reload` 用于区分同会话切换与分别启动的用例。

RVV/Zvt 步骤的 `instruction_checks` 列出允许的归约或矩阵 opcode。适配器使用锁定 SDK 的 `llvm-objdump -d` 保存带原始指令字的完整反汇编，PC 使用 ELF 中的设备局部地址。校验器把轨迹 PC、可执行加载段、指令字节和每次 launch 的预期 opcode 对齐。例如 signed sum/max 核对 `vredsum.vs` / `vredmax.vs`，INT8 矩阵核对 `vtmms.tvv`。

需要精确检查 FP32 或 BF16 的绑定设置 `encoding: ieee_bits`，输入和回读使用位宽匹配的无符号整数。宿主按位比较有限数、零和无穷。NaN 期望可用 `{"class":"nan"}`，这项断言允许设备返回不同 payload。普通数值用例继续使用原有精确或容差断言。

---

- 返回：[全书总目录](README.md)
- 环境配置：[环境搭建与验收清单](setup.md)
