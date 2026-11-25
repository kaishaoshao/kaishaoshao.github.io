.section .text.start,"ax",@progbits
.globl _start
.type _start,@function
_start:
  lui sp, 0x18
  lui a0, 0x10
  call kernel_entry
1:
  wfi
  j 1b
.size _start, .-_start
