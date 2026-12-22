.section .text.start,"ax",@progbits
.globl _start
.type _start,@function
_start:
  lui sp, 0x18
  lui a0, 0x10
  # Enable FP state and select RNE with cleared flags for this bare-metal entry.
  li t0, 0x6000
  csrs mstatus, t0
  fscsr zero
  call kernel_entry
1:
  wfi
  j 1b
.size _start, .-_start
