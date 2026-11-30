#ifndef CORAL_ABI_V4_TABLE_H
#define CORAL_ABI_V4_TABLE_H

#include <stddef.h>
#include <stdint.h>

/* ABI v4（可扩展参数表协议）：
 * 解决 FlagGems / 官方教程中超过 v3 容量上限（8 指针 + 12 标量）的多参数算子
 * （例如 05-layer-norm.py 锁式反向需要 9 个指针形参）。
 *
 * 布局兼容约定：
 * - word 0..7 (byte 0..31)：与 ABI v2/v3 完全一致！
 *     abi (0), size (4), program_id[0..2] (8..16), grid[0..2] (20..28)
 *   因此 Ch03 的 ContextFieldLowering（offset word 2 / word 5）零修改直接复用！
 * - bindings_ptr / scalars_ptr 指向紧随其后（例如 DTCM 0x10040 起）或共享 SRAM 中的
 *   连续 uint32_t 数组，支持任意数量的指针与标量形参。
 */
#define NC_KERNEL_ABI_V4 4u

typedef struct {
  uint32_t abi;           /* 固定为 NC_KERNEL_ABI_V4 (4) */
  uint32_t size;          /* 固定为 sizeof(NcKernelArgsV4) == 56 */
  uint32_t program_id[3]; /* byte 8..16（与 v2/v3 偏移完全一致） */
  uint32_t grid[3];       /* byte 20..28（与 v2/v3 偏移完全一致） */
  uint32_t core_id;       /* byte 32 */
  uint32_t binding_count; /* byte 36：实际指针参数个数（无 8 上限） */
  uint32_t scalar_count;  /* byte 40：实际 32 位标量参数个数（无 12 上限） */
  uint32_t done;          /* byte 44：完成槽设备地址（与 v3 偏移一致） */
  uint32_t bindings_ptr;  /* byte 48：uint32_t[binding_count] 设备地址 */
  uint32_t scalars_ptr;   /* byte 52：uint32_t[scalar_count] 设备地址 */
} NcKernelArgsV4;

_Static_assert(sizeof(NcKernelArgsV4) == 56, "unexpected v4 header size");
_Static_assert(offsetof(NcKernelArgsV4, program_id) == 8, "v4 program_id offset drift");
_Static_assert(offsetof(NcKernelArgsV4, grid) == 20, "v4 grid offset drift");
_Static_assert(offsetof(NcKernelArgsV4, done) == 44, "v4 done offset drift");

/* 辅助读取函数：供 entry_codegen.py 在 ABI v4 下生成的 kernel_entry() 使用。 */
static inline uint32_t coral_v4_binding(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->bindings_ptr;
  return table[index];
}

static inline uint32_t coral_v4_scalar(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->scalars_ptr;
  return table[index];
}

#endif /* CORAL_ABI_V4_TABLE_H */
