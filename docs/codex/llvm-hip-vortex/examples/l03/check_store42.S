#include "VX_types.h"
.section .text
.option norelax
.globl _start
.type _start, @function
_start:
    la sp, .Lstack_top
    la a0, .Lresult
    li t0, -1
    sw t0, 0(a0)
    call _Z7store42Pi
    la t0, .Lresult
    lw t1, 0(t0)
    li t2, EXPECTED_STORE
    xor a0, t1, t2
    snez a0, a0
    li t0, VX_MEM_IO_EXIT_CODE
    sw a0, 0(t0)
    .insn r 0x0b, 7, 0, x0, x0, x0
    .insn r 0x0b, 0, 0, x0, x0, x0
.size _start, .-_start

.section .bss
.p2align 4
.Lresult:
    .zero 4
.p2align 4
.Lstack:
    .zero 4096
.Lstack_top:
