# 2.5 节：生成可检查的静态 RV32 ELF

## 1. 这节课做什么

把 2.4 的启动入口和 2.3 的 LLVM IR 接入 Triton 正常编译流水线。`triton.compile()` 返回的 `compiled.asm["elf"]` 是已经静态链接的 RV32 可执行文件。这节对应 `S1-03`。

## 2. 添加 `third_party/coral/backend/runtime/link.ld`

沿用 Coral 核的局部地址。前 `256 B` DTCM 给 ABI 帧，`0x17000–0x18000` 留给栈。文本预取填充算入 ITCM 容量。RV32 `nop`（`addi x0, x0, 0`）的小端机器码为 `0x00000013`（字节序 `13 00 00 00`）；因 LLD/GNU ld 按大端字节序解释 `FILL(...)` 字面量，脚本中写作 `FILL(0x13000000)`。`ALIGN(256)` 仅对齐到 256 字节边界（已对齐时不追加；若具体 RTL 要求末条指令后强制留出 256B 安全垫，可在 `ALIGN(256)` 前加 `. += 256;`）。保留 `.riscv.attributes`，便于检查目标 ISA。 [现有设备链接脚本](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/device/link.ld)

```ld
OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY {
  ITCM (rx) : ORIGIN = 0x00000000, LENGTH = 8K
  DATA (rw) : ORIGIN = 0x00010100, LENGTH = 0x6f00
}
PHDRS {
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
}
SECTIONS {
  .text : {
    /* 保留 2.4 定义的 _start，链接器用它设置 ELF 入口。 */
    KEEP(*(.text.start))
    *(.text .text.*)
    FILL(0x13000000)
    . = ALIGN(256);
  } > ITCM :text
  .data : {
    *(.rodata .rodata.* .srodata .srodata.*)
    *(.data .data.* .sdata .sdata.*)
    . = ALIGN(4);
  } > DATA :data
  /* BSS 占用目标内存，打包时按加载段的内存大小补零。 */
  .bss (NOLOAD) : {
    *(.bss .bss.* .sbss .sbss.*) *(COMMON)
    . = ALIGN(4);
  } > DATA :data
  .riscv.attributes 0 : { KEEP(*(.riscv.attributes)) } :NONE
  /DISCARD/ : { *(.comment .note.* .eh_frame) }
}
```

## 3. 改 `third_party/coral/backend/compiler.py`

### A. 导入并声明工具路径

在文件顶部的 import 区增加下面的四项，在 import 后加常量和 `_sdk_tool()`。以 1.1 的 LLVM 锁定版本为准，在命令里显式传入 `CORAL_LLVM_ROOT`。普通 clang 即使也能生成 RV32，在这里也需要由构建者核对 SDK 来源。

```python
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

_RUNTIME = Path(__file__).resolve().parent / "runtime"
_RUNTIME_FILES = ("start.S", "entry.c", "task_abi.h", "link.ld")
_CORAL_TARGET = "--target=riscv32-unknown-elf"
_CORAL_FLAGS = ("-march=rv32imf", "-mabi=ilp32", "-mno-relax")


def _aot_opt():
    level = os.environ.get("CORAL_AOT_OPT", "2")
    if level not in ("0", "2"):
        raise ValueError("CORAL_AOT_OPT must be 0 or 2")
    return f"-O{level}"


def _sdk_tool(name):
    root = os.environ.get("CORAL_LLVM_ROOT")
    if not root:
        raise RuntimeError("set CORAL_LLVM_ROOT to the pinned Coral LLVM SDK")
    tool = Path(root).resolve() / "bin" / name
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise RuntimeError(f"Coral LLVM tool unavailable: {tool}")
    return tool
```

### B. 替换 `CoralBackend.hash()` 和 `make_elf()`

`hash()` 把入口源码、链接脚本和工具标识纳入 Triton 缓存键，避免换了脚本却命中旧 ELF。`make_elf()` 直接处理 2.1 已经导出的文本 LLVM IR，三个对象用同一目标 ABI。默认用 O2 编译 kernel，2.8 会额外用 O0 复跑。链接保留 `_start`，未定义符号让链接失败。

```python
  def hash(self) -> str:
    digest = hashlib.sha256(repr((self.target, _CORAL_TARGET, _CORAL_FLAGS, _aot_opt())).encode())
    # 入口、ABI 头文件或链接脚本有改动时，生成新的 ELF 缓存键。
    for name in _RUNTIME_FILES:
      digest.update(name.encode())
      digest.update(hashlib.sha256((_RUNTIME / name).read_bytes()).digest())
    for name in ("clang", "ld.lld"):
      tool = _sdk_tool(name)
      stat = tool.stat()
      digest.update(repr((str(tool), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()

  @staticmethod
  def make_elf(src, metadata, options):
    name = metadata["name"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
      raise ValueError(f"invalid Coral kernel symbol: {name!r}")

    clang = str(_sdk_tool("clang"))
    linker = str(_sdk_tool("ld.lld"))

    def run(*command):
      result = subprocess.run(command, capture_output=True, text=True)
      if result.returncode:
        raise RuntimeError(f"Coral ELF build failed for {name}:\n{result.stderr}")

    with TemporaryDirectory(prefix="triton-coral-elf-") as directory:
      work = Path(directory)
      llir = work / "kernel.ll"
      llir.write_text(src, encoding="utf-8")
      target = (_CORAL_TARGET, *_CORAL_FLAGS)
      kernel = work / "kernel.o"
      start = work / "start.o"
      entry = work / "entry.o"
      elf = work / "kernel.elf"
      # kernel、启动代码和 ABI 包装层使用同一套 RV32 目标参数。
      run(clang, *target, _aot_opt(), "-c", str(llir), "-o", str(kernel))
      run(clang, *target, "-c", str(_RUNTIME / "start.S"), "-o", str(start))
      run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
          "-c", str(_RUNTIME / "entry.c"), "-o", str(entry))
      # 将 wrapper 中的 coral_kernel 引用绑定到实际的 Triton 符号。
      run(linker, "-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined",
          f"--defsym=coral_kernel={name}", "-T", str(_RUNTIME / "link.ld"), str(start), str(entry), str(kernel),
          "-o", str(elf))
      return elf.read_bytes()
```

保持 `add_stages()` 的 `ttir → llir → elf` 顺序和 `self.binary_ext = "elf"`。本章从源码树加载 Coral backend。以后构建 wheel 时，已有的这四个 runtime 文件也要作为包资源一同安装。

### 从三个可重定位对象读链接结果

| 对象 | 定义的符号 | 链接前仍需要谁 |
| --- | --- | --- |
| `start.o` | `_start` | 调用 `kernel_entry`。 |
| `entry.o` | `kernel_entry` | 调用 `coral_kernel`。LLD 用 `--defsym` 把它绑定到 `metadata["name"]` 对应的 Triton 函数。 |
| `kernel.o` | 当次编译的 kernel，例如 `scalar_copy` | 标量样例只有自己的算术与访存。出现未定义辅助符号时查看 LLD 诊断。 |

链接脚本的 `KEEP` 留住 `.text.start`，`ENTRY(_start)` 选择 ELF 的启动地址。`PHDRS` 决定加载器会看到的 RX/RW 段，`.riscv.attributes` 供工具检查 ISA。`FILL` 配合 `ALIGN(256)` 将 `.text` 尾端对齐到 256 字节边界，已对齐时不额外追加。这部分同样占 ITCM。`.bss (NOLOAD)` 的内存范围随 RW 段登记，需要 2.6 的加载镜像补零。

如果只改 Python、`start.S` 或 `link.ld`，在新 Python 进程里重新调用 `triton.compile()` 就会重新走本课目标编译。若改了 C++ lowering，先执行 `scripts/build-coral.sh`。`llvm-readelf -l` 检查装载段，`llvm-nm -u` 检查是否仍有未解析符号。

## 4. 在仓库根目录执行

### 保存编译器生成的 ELF

回到 2.2 的 `/tmp/coral-ch02/scalar_copy.py`。保留 `scalar_copy.py` 里的 `Path` 导入，在末尾加三行保存同一次编译返回的 ELF。

```python
elf = compiled.asm["elf"]
assert elf.startswith(b"\x7fELF")
Path("/tmp/coral-ch02/copy.elf").write_bytes(elf)
```

```bash
CORAL_LLVM_ROOT=../coralnpu-compiler/out/llvm-zvt/install \
  TRITON_BACKENDS_IN_TREE=1 TRITON_ALWAYS_COMPILE=1 .venv/bin/python /tmp/coral-ch02/scalar_copy.py
```

### 核对 ELF 格式、入口和符号

```bash
../coralnpu-compiler/out/llvm-zvt/install/bin/llvm-readelf -h -l /tmp/coral-ch02/copy.elf
../coralnpu-compiler/out/llvm-zvt/install/bin/llvm-nm -n /tmp/coral-ch02/copy.elf
```

用本章的拷贝样例，ELF 头和符号表里的关键行如下。编译选项变化时符号的具体地址可能不同。

```text
Class:                             ELF32
Type:                              EXEC (Executable file)
Machine:                           RISC-V
Entry point address:               0x0

00000000 T _start
00000018 T kernel_entry
00000074 T coral_kernel
00000074 T scalar_copy
```

`_start` 是装载后要执行的入口。`coral_kernel` 和 `scalar_copy` 地址相同，说明 2.4 的调用符号已由链接器绑定。保留这份 `copy.elf`，下一节用 `LOAD` 的范围核对打包结果。

想先在独立单核 RTL 上跑一遍生成的函数，可以用 [2.7 的直接 ELF 路径](07-core0-execution.md#先用独立-rtl-仿真器执行-elf)。

## 5. 通过标准

- 头是 `ELF32`、小端、`RISC-V`、`EXEC`。入口是 `0x0` 并与 `_start` 一致。`ilp32` 使用软浮点调用 ABI，`rv32imf` 表示允许的指令集。两者各自独立。
- 代码 `PT_LOAD` 为 `R E`，位于 `0x00000000–0x00002000`。有静态数据时，`RW` 段位于 `0x00010100–0x00017000`。本章的标量 copy 通常只有 RX 加载段。
- `_start`、`kernel_entry`、`scalar_copy` 在同一文件里。没有动态链接、未定义符号或保留重定位。2.8 回归生成 `add7.elf` 后，还可以用 `llvm-objdump -d` 查看加常量的指令。
- LLD 若报告 undefined symbol，核对 `kernel.o` 的实际符号名与 `--defsym` 右侧的名字。通过后继续 [2.6 AOT 镜像](06-aot-packager.md)。

如果 ELF 魔数断言失败，先检查 Python 实际加载的是哪一份 Coral backend，再确认 `make_elf()` 已替换。上面的 `TRITON_ALWAYS_COMPILE=1` 会强制重编。
