# 2.7 节：启动 core0 并关联每次加载与完成

## 1. 这节课做什么

让 PicoRV32 控制核加载 2.6 校验过的段、写 ABI v2 参数帧并启动 Coral core0。仿真宿主从共享 SRAM 读回实际输出、完成字和调用记录。先跑 `S1.copy`，再在同一模拟器进程里跑 `S1.reload` 的三次调用。这节对应 `S1-05`。

| 仓库 | 文件 | 职责 |
|---|---|---|
| `triton-coral` | `third_party/coral/tools/build_scalar_boot.py` | 从用例输入和 ELF 生成控制固件所需的数据 |
| `coralnpu` | `experiments/multicore/die/firmware/triton_scalar.c` | 运行在 PicoRV32 上的 core0 装载、启动与等待 |
| `coralnpu` | `experiments/multicore/die/smoke_die.cc` | 增加只读结果的模式，沿用已有 RTL 和 `DieBench` |
| 临时输出目录 | `run_scalar_case.sh` | 复用两边构建与运行命令 |

控制核的 MMIO、`coral_start_mask()`、`coral_wait_mask()` 和 `die_finish()` 沿用芯片仓库已有实现。你可以使用 `feat/ncoral-dma-events-zvt` 上的基础模型，或带同样控制口的 VME 模型。标量代码使用 RV32IMF。 [控制固件源码](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/runtime.c)

## 2. 生成控制固件数据

新建 `third_party/coral/tools/build_scalar_boot.py`。从固定测试目录的 `suite.cases()` 读输入。每个二进制先经过 `pack()`，输出对应的装载清单。生成的 C 头只含输入、帧和镜像，期望值由 2.8 的宿主测试独立检查。

```python
import argparse
import json
from pathlib import Path
import struct

from abi import pack_frame
from pack_aot import pack, sha256
from suite import cases

X = 0x20000000
Y = 0x20000404
DONE = 0x20000C00
STEMS = {1: "add1", 7: "add7", -5: "add_neg5"}


def word(value):
    return f"0x{value & 0xffffffff:08x}u"


def emit_case(case, compiled, output):
    output.mkdir(parents=True, exist_ok=True)
    lines = []
    jobs = []
    manifests = {}
    for seq, step in enumerate(case["steps"], 1):
        stem = "copy" if step["kernel"] == "scalar_copy" else STEMS[step["constants"]["DELTA"]]
        if stem not in manifests:
            image = output / stem
            manifest = pack(compiled / f"{stem}.elf", image)
            manifests[stem] = manifest
            segments = []
            for i, segment in enumerate(manifest["segments"]):
                data = (image / segment["image"]).read_bytes()
                assert sha256(data) == segment["sha256"]
                words = struct.unpack(f"<{len(data) // 4}I", data)
                symbol = f"{stem}_s{i}"
                lines.append(f"static const uint32_t {symbol}[] = "
                             "{" + ", ".join(map(word, words)) + "};")
                segments.append(f"{{{word(segment['address'])}, {len(words)}, {symbol}}}")
            lines.append(f"static const Segment {stem}_segments[] = "
                         "{" + ", ".join(segments) + "};")

        frame = bytearray(pack_frame(2, [X, Y], [], program_id=[0, 0, 0],
                                     grid=step["grid"], core_id=0, done=DONE))
        struct.pack_into("<I", frame, 0, case.get("abi_version", 2) & 0xffffffff)
        input_value = step["buffers"]["X"]["values"][0]
        initial_output = step["buffers"]["Y"]["values"][0]
        manifest = manifests[stem]
        frame_words = ", ".join(map(word, struct.unpack("<17I", frame)))
        jobs.append(f"  {{{word(input_value)}, {word(initial_output)}, "
                    f"{manifest['entry']}, {len(manifest['segments'])}, {stem}_segments, "
                    f"{{{frame_words}}}}},")
        (output / f"frame-{seq}.bin").write_bytes(frame)

    lines.extend(["static const Job jobs[] = {", *jobs, "};"])
    (output / "scalar_jobs.h").write_text("\n".join(lines) + "\n")
    (output / "jobs.json").write_text(json.dumps({"case": case["id"], "count": len(jobs)},
                                                 indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("compiled", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    allowed = {c["id"]: c for c in cases() if c["stage"] == "S1" and c["mode"] == "aot"}
    if args.case not in allowed:
        parser.error(f"unknown S1 AOT case: {args.case}")
    emit_case(allowed[args.case], args.compiled, args.output)
```

## 3. 增加 PicoRV32 控制固件

新建 `coralnpu/experiments/multicore/die/firmware/triton_scalar.c`。这里读 `platform.h` 的控制寄存器，用 `task_abi.h` 的参数帧定义。步骤依次是停核、装载并读回、写帧和入口、启动、等待 done 加 WFI、留存结果。同一批次复用同一组输入、输出和完成地址。

```c
#include "platform.h"
#include "../../device/task_abi.h"

#define X_ADDRESS (SHARED_BASE + 0x000u)
#define Y_ADDRESS (SHARED_BASE + 0x404u)
#define DONE_ADDRESS (SHARED_BASE + 0xc00u)
#define RESULT_ADDRESS (SHARED_BASE + 0x1000u)
#define NC_ABI_VERSION 1u

typedef struct {
  uint32_t address, words;
  const uint32_t *data;
} Segment;

typedef struct {
  uint32_t input, initial_output, entry, count;
  const Segment *segments;
  uint32_t frame[sizeof(NcKernelArgs) / sizeof(uint32_t)];
} Job;

#include "scalar_jobs.h"

enum { JOB_COUNT = sizeof(jobs) / sizeof(jobs[0]) };
_Static_assert(JOB_COUNT >= 1 && JOB_COUNT <= 8, "scalar result log capacity");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected v2 ABI");

static uint32_t run_job(const Job *job, uint32_t before) {
  const uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  write32(X_ADDRESS, job->input);
  write32(Y_ADDRESS, job->initial_output);
  write32(Y_ADDRESS - 4, 0xa5a5a5a5u);
  write32(Y_ADDRESS + 4, 0x5a5a5a5au);
  write32(DONE_ADDRESS, 0);

  if (job->frame[0] != NC_KERNEL_ABI)
    return NC_ABI_VERSION;
  if (job->frame[1] != sizeof(NcKernelArgs) || job->frame[8] != 0 ||
      job->frame[9] != X_ADDRESS || job->frame[10] != Y_ADDRESS ||
      job->frame[16] != DONE_ADDRESS)
    die_finish(DIE_BAD_CONFIG);

  write32(csr, 3);  // Assert reset and gate the core clock.
  for (uint32_t i = 0; i < job->count; ++i) {
    const Segment *segment = &job->segments[i];
    for (uint32_t j = 0; j < segment->words; ++j)
      write32(coral_address(0, segment->address + 4 * j), segment->data[j]);
    for (uint32_t j = 0; j < segment->words; ++j)
      if (read32(coral_address(0, segment->address + 4 * j)) != segment->data[j])
        die_finish(DIE_BAD_RESULT);
  }
  write32(csr + 4, job->entry);
  for (uint32_t i = 0; i < sizeof(job->frame) / sizeof(job->frame[0]); ++i)
    write32(coral_address(0, NC_ARGS_ADDRESS + 4 * i), job->frame[i]);

  coral_start_mask(1);
  uint32_t error = coral_wait_mask(1, 100000);
  if (error) {
    write32(csr, 3);
    die_finish(error);
  }
  if (read32(SYSTEM_BASE + SYS_LAUNCHES) != before + 1)
    die_finish(DIE_BAD_RESULT);
  return 0;
}

void control_main(void) {
  if (read32(SYSTEM_BASE + SYS_ID) != 0x434f5241u)
    die_finish(DIE_BAD_CONFIG);
  for (uint32_t i = 0; i < JOB_COUNT; ++i) {
    const uint32_t before = read32(SYSTEM_BASE + SYS_LAUNCHES);
    write32(SYSTEM_BASE + SYS_PHASE, i + 1);
    const uint32_t status = run_job(&jobs[i], before);
    const uint32_t launches = read32(SYSTEM_BASE + SYS_LAUNCHES);
    if (launches != before + (status == 0))
      die_finish(DIE_BAD_RESULT);
    const uint32_t row[] = {i + 1, launches, status, read32(X_ADDRESS),
                            read32(Y_ADDRESS), read32(Y_ADDRESS - 4),
                            read32(Y_ADDRESS + 4), read32(DONE_ADDRESS)};
    for (uint32_t j = 0; j < 8; ++j)
      write32(RESULT_ADDRESS + 32 * i + 4 * j, row[j]);
  }
  die_finish(DIE_PASS);
}
```

`run_job()` 返回后控制核记录累计硬件启动次数，随后才允许下一次调用覆盖临时 SRAM。加载前先按 `csr=3` 复位并停核，使用 MMIO 读回来确认本次写入。现有模型的重新取指行为由 `copy → add7 → copy` 的数值回归检验。移植到有独立指令缓存的硬件时，要按该硬件定义做指令同步。

### 读一次提交的状态变化

1. `emit_case()` 根据 kernel 和 `DELTA` 选定 ELF。`Segment` 保存局部地址、字数与数据；`Job` 另带本次帧和初始输入。`S1.reload` 的首尾共享同一个打包镜像，但各自有输入和运行记录。
2. `run_job()` 先写输入、输出初值和保护字，并清空 `done`。非法 ABI 在复位、装载和启动前返回。正例在停核时按 32 位写入并读回所有段，然后写入口和参数帧。
3. `coral_start_mask(1)` 选择物理 core0。`coral_wait_mask(1,100000)` 等待该核的完成字和 WFI，也检查总线故障、trap 与超时。完成后 `SYS_LAUNCHES` 应只增加一，才能把结果写入观测区。负例的计数维持原值。
4. testbench 在控制固件报告结束后才读共享 SRAM 观测区。保护字来自设备实际内存，适合发现拷贝范围错误。行里的 `done` 来自当前提交；清除它能防止沿用上一提交的成功。

## 4. 给现有 testbench 增加只读模式

编辑 `experiments/multicore/die/smoke_die.cc`，改三处。

1. 在 `unsigned scenario=0,rows=7;` 后声明 `unsigned scalar_jobs = 0;`。
2. 在数值参数解析链中，紧接 `--elements` 的分支插入 `else if(name=="--scalar-jobs" && n>=1 && n<=8)scalar_jobs=unsigned(n);`。
3. 在已存在的 `io_finish != 0x600d0001` 错误检查之后、`if(scenario>=5)` 前插入下面的代码。沿用原有超时、控制 CPU trap 和全局失败检查。

```cpp
    if (scalar_jobs) {
      const unsigned mask = tb.model.io_started;
      const unsigned launches = tb.model.io_launches;
      if (mask != (launches ? 1u : 0u) ||
          (launches && !(tb.model.io_coralWfi & 1u)) ||
          tb.model.io_coralFault || tb.model.io_busError ||
          tb.model.io_trapMask || tb.model.io_decodeErrors)
        throw std::runtime_error("incorrect Triton scalar completion state");

      std::cout << "{\"core_mask\":" << mask << ",\"launches\":" << launches
                << ",\"rows\":[";
      for (unsigned i = 0; i < scalar_jobs; ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        for (unsigned j = 0; j < 8; ++j) {
          if (j) std::cout << ',';
          std::cout << tb.InspectWord(0x1000 + 32 * i + 4 * j);
        }
        std::cout << ']';
      }
      std::cout << "]}\n";
      tb.model.final();
      return 0;
    }
```

结果从 RTL 共享 SRAM 的 inspect 口读回。每行列顺序为 `[seq, launches, status, X, Y, 前保护字, 后保护字, done]`，32 位数据以无符号位模式写入 JSON。

## 5. 构建模拟器与运行用例

在修改芯片仓库的 testbench 后重建一次。以下使用 WSL 的基础模型。已有支持本节参数的 VME 模拟器也可用，只需把 `sim` 指向对应可执行文件。

```bash
chip=/home/kaikai/work/coral/coralnpu
(
  cd "$chip"
  python3 experiments/multicore/tools/ncoral.py build-sim --jobs 4
)
sim="$chip/bazel-bin/experiments/multicore/smoke_die"
test -x "$sim"
```

回到 Triton 仓库根目录。在已有 2.3–2.6 的 shell 中执行。脚本参数依次是工作目录、用例 ID、芯片仓库、模拟器、SDK、标准用例目录。

```bash
cat > "$out/run_scalar_case.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
out=$1
case_id=$2
chip=$3
sim=$4
sdk=$5
examples=$6
case_dir="$out/runs/$case_id"
die="$chip/experiments/multicore/die"
mkdir -p "$case_dir"

PYTHONPATH="$examples${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python \
  third_party/coral/tools/build_scalar_boot.py "$case_id" "$out/compiled" "$case_dir"
"$sdk/bin/clang" --target=riscv32-unknown-elf -march=rv32im -mabi=ilp32 \
  -O2 -mno-relax -ffreestanding -fno-stack-protector -nostdlib \
  -ffunction-sections -fdata-sections --ld-path="$sdk/bin/ld.lld" \
  -Wl,--gc-sections,--no-undefined,-T,"$die/firmware/link.ld" \
  -I"$die/firmware" -I"$case_dir" "$die/firmware/start.S" \
  "$die/firmware/runtime.c" "$die/firmware/triton_scalar.c" \
  -o "$case_dir/controller.elf"
"$sdk/bin/llvm-objcopy" -O binary "$case_dir/controller.elf" "$case_dir/controller.bin"
count=$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["count"])' \
  "$case_dir/jobs.json")
"$sim" --boot "$case_dir/controller.bin" --scalar-jobs "$count" \
  --max-cycles 2000000 >"$case_dir/readback.json"
cat "$case_dir/readback.json"
SH

bash "$out/run_scalar_case.sh" "$out" S1.copy "$chip" "$sim" "$sdk" "$examples"
bash "$out/run_scalar_case.sh" "$out" S1.reload "$chip" "$sim" "$sdk" "$examples"
```

## 6. 通过标准

- `S1.copy` 报告 `core_mask=1` 和 `launches=1`。结果行的 X 和 Y 都是 `4294967259`，即 i32 的 −37，`done=1`。
- `S1.reload` 只启动一个控制固件，三行累计启动次数分别是 `1、2、3`。Y 依次解码为 `19、−22、43`，每次的输入和保护字保持正确。
- 若出现运行超时或控制核报告错误，保留 `SYS_PHASE`、fault、trap、mask 和该次镜像。先定位失败阶段，再开始新会话。通过后进入 [2.8 数值回归与报告](08-scalar-report.md)。
