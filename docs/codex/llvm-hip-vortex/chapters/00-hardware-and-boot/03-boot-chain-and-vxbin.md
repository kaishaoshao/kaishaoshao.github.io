# L00.3 引导链源码解剖：vx_start.S、每线程栈与 .vxbin 格式

LLVM 生成的 `.o` 文件距离能在 Vortex SimX 上运行，中间隔着三件关键基础设施：**`vx_start.S` 启动代码**、**`link64.ld` 链接脚本**、**`vxbin.py` 二进制打包器**。不把这三份源码看透，后面做 kernel ABI、非内联设备函数栈帧、多 kernel 打包和原生 runtime 时就会处处碰壁。

## 一、`vx_start.S` 源码解剖：每线程栈与 20 字节 KMU 重入窗口

核对本机 `vortex/sw/kernel/src/vx_start.S`（KMU 模式，第 65–140 行），硬件派发一个 CTA 到空闲 warp slot 后，从 `_start`（即 `__vx_cta_entry`）开始执行四步：

### 1. 每硬件线程独立栈（Per-Hart Private Stack）

```asm
# vortex/sw/kernel/src/vx_start.S
LOAD_IMMEDIATE64(sp, VX_MEM_STACK_BASE_ADDR)
csrr  t0, VX_CSR_MHARTID
sll   t1, t0, VX_MEM_STACK_LOG2_SIZE
sub   sp, sp, t1
```

**对 LLVM 后端的直接含义**：
- Vortex 上的**每一个硬件 lane（不同 `MHARTID`）都拥有自己独立的私有栈帧**，大小为 $2^{\text{VX\_MEM\_STACK\_LOG2\_SIZE}}$ 字节，从 `VX_MEM_STACK_BASE_ADDR` 向下切片分配！
- 因此，LLVM 后端在执行寄存器溢出（spill）、`alloca` 局部数组、以及非内联 `__device__` 函数调用时，**可以直接复用标准 RISC-V `sp` 栈帧机制**，无需像早期无栈 GPU 那样强制展开所有私有内存——但必须注意：
  1. 单个线程的栈深度受 `2^VX_MEM_STACK_LOG2_SIZE` 硬限制，大数组应尽量放 shared/global；
  2. 每 lane 私有栈的地址（`alloca`、`sp + offset`）是 **divergent** 的，在 `UniformityAnalysis` 中从私有栈 load 出来的值默认按 divergent 处理！

### 2. 每 hart TLS 与全局构造

紧接着按 `MHARTID * __tls_block_size` 设置 `tp` 指针并调用 `__init_tls` 与 `__libc_init_array`。注意因为 RV64 `medany` 下 `la` 无法加载小绝对符号，源码显式用 `lui + addi` 读 `__tls_block_size`。

### 3. 20 字节 KMU 重入派发窗口（极易忽视的硬件契约）

```asm
  # Per-CTA dispatch window: 硬件调度器为同一 warp slot 派发下一个 CTA 时，
  # 直接把 PC 倒回这精确的 5 条指令（20 字节）重新执行！
  csrr  s11, VX_CSR_CTA_ENTRY      # 4B: 读本次 launch 的 kernel wrapper PC
  csrr  a0,  VX_CSR_MSCRATCH       # 4B: 读本次 launch 的参数区设备地址放进 a0
  .option push
  .option norvc                    # 必须禁用 RVC！保证 jalr 占 4 字节而非 2 字节 c.jalr
  jalr  ra,  s11                   # 4B: 跳入 __vx_kentry_<name>(a0)
  .option pop
  .insn r RISCV_CUSTOM0, 7, 0, x0, x0, x0  # 4B: wsync 排空在途指令
  .insn r RISCV_CUSTOM0, 0, 0, x0, x0, x0  # 4B: tmc x0 退役本 warp
```

**对 LLVM 后端的直接含义**：
- 进入任何 kernel wrapper 时，`a0` 必然指向本次 launch 的参数区设备地址，且 `sp`/`gp`/`tp`/`ra` 均已由 `__vx_cta_entry` 建好；
- kernel 返回时必须满足两条铁律：① **恢复所有 callee-saved 寄存器与 `sp`**（标准 `lp64d` ABI）；② **活跃掩码 `tmask` 与 IPDOM 栈必须完全恢复干净**（否则返回后 `wsync`/`tmc x0` 或下一个重入的 CTA 会直接错乱）。

## 二、`link64.ld` 链接布局解剖

核对 `vortex/sw/kernel/scripts/link64.ld`，重点看 4 个与编译器和打包器强耦合的符号：

1. **`. = STARTUP_ADDR;`**：通过 `--defsym=STARTUP_ADDR=0x180000000` 把代码段基址放在 6GB 位置（超过 RV64 `medlow` 的 ±2GB 寻址范围，因此编译与链接**必须**加 `-mcmodel=medany`）；
2. **`ENTRY(_start)`**：ELF 入口固定指向 `__vx_cta_entry`；
3. **`_edata` 64 字节对齐**：`. = ALIGN(64); _edata = .;`。这是因为设备镜像上传按 64B cache line 对齐，`_edata - min_vma` 精确划分“需要从文件加载的已初始化数据”和“运行时清零的 BSS 区”；
4. **`_end` 标定运行期上界**：`max_vma = max(PT_LOAD end, _end)`，确保运行时分配的内存覆盖全部 `.bss` 和 `.sbss`，再往后则是 `vx_start.S` 使用的每 hart TLS 区域。

## 三、`.vxbin` 逐字节二进制格式（核对自 `sw/kernel/scripts/vxbin.py`）

`vxbin.py` 不是神秘黑盒，它只做三件事：① `readelf -l -W` 算 `min_vma`/`max_vma`，`readelf -s -W` 找 `_edata`/`_end` 和所有 `__vx_kentry_*`；② `llvm-objcopy -O binary` 抽平二进制并补零到 `_edata - min_vma`；③ 拼接头部与 `VXSYMTAB` 尾部：

```text
Offset                 Size          Field
──────────────────────────────────────────────────────────────────────────
0x00                   8 bytes       min_vma (uint64 LE, 如 0x180000000)
0x08                   8 bytes       max_vma (uint64 LE, max(LOAD_end, _end))
0x10                   bin_size      raw binary payload (补零至 _edata - min_vma)
0x10 + bin_size        ...           [可选 VXSYMTAB Footer，供多 kernel 查找]:
                                       1. string_blob: 所有 kernel 名连续 UTF-8 字节
                                       2. N × Entry (每项 16 字节, struct '<IHHQ'):
                                          { name_off:u32, name_len:u16, pad:u16, pc:u64 }
                                       3. n_symbols: uint32 LE
                                       4. magic: 8 字节 ASCII "VXSYMTAB"
```

**符号名映射规则**（`vxbin.py` 第 77–90 行）：
- 扫描 ELF 符号表中所有以 `__vx_kentry_` 开头的符号，剥去前缀得到导出名；
- **特例**：`__vx_kentry_kernel_main` 会被映射为公开名 `"main"`；
- **多 kernel 支持**：如果一个 `.hip` 文件里有两个 `__global__` 函数 `k1` 和 `k2`，第 3 章的自动 wrapper Pass 只需导出 `__vx_kentry_k1` 和 `__vx_kentry_k2`（并挂入 `llvm.used`），`vxbin.py` 就会把两者全部写进 `VXSYMTAB`，runtime 通过 `vx_module_get_kernel(mod, "k1")` / `("k2")` 就能精准取到各自入口 PC！

## 常见反例

| 反例 | 现象 | 根因 |
|---|---|---|
| 编译设备对象漏了 `-mcmodel=medany` | 链接 `STARTUP_ADDR=0x180000000` 时重定位溢出 | 超过 `medlow` ±2GB 范围 |
| 忘记给 `__vx_kentry_*` 加 `used`/`retain` 或 `llvm.used` | `vxbin.py` 产出的报告显示 `kernels: []` | `--gc-sections` 看到没人直接调用该符号就回收掉了 |
| 开启 C 扩展时把 `vx_start.S` 的 `jalr` 压缩成 `c.jalr` | KMU 重入下一个 CTA 时 PC 错位崩溃 | 破坏了 20 字节（5×4B）固定重入窗口 |
| 把 `program_pc`（`min_vma` / `_start`）与 `kernel_pc`（`VXSYMTAB` 中某个入口）混用 | 参数 `a0` 未初始化或跳过 `sp` 设置 | 启动时硬件跑 `program_pc`，再由 `VX_CSR_CTA_ENTRY` 调 `kernel_pc` |

## 这一节的产出

- 能画出完整引导链：`host vx_enqueue_launch` → `KMU` → `program_pc (__vx_cta_entry)` → 按 `MHARTID` 切 `sp` → 读 `VX_CSR_CTA_ENTRY` & `MSCRATCH` → `jalr` 进入 `__vx_kentry_<name>(a0)` → 解包调 kernel → `ret` → `wsync` → `tmc x0`。
- 掌握 `.vxbin` 逐字节布局与多 kernel `VXSYMTAB` 机制，为第 3 章自动 Wrapper Pass 与第 7 章原生 runtime 的 fatbin 加载打下基础。

---

[上一节 · L00.2](02-isa-csr-and-ipdom.md) · [本章目录](README.md) · [下一节 · L00.4](04-llvm-backend-primer.md)
