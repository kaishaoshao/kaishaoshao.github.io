.section .text.start,"ax",@progbits
.globl _start
_start:
  # Linux already set sp. Run the exact ABI wrapper, then exit using Linux ecall.
  call run_fixture
  li a7, 93
  ecall
