# Companion MC lit template for L02.2 (copy to llvm/test/MC/RISCV/xvortex-valid.s)
# RUN: llvm-mc %s -triple=riscv64 -mattr=+xvortex -show-encoding \
# RUN:   | FileCheck -check-prefixes=CHECK-ASM %s
# RUN: llvm-mc -filetype=obj -triple=riscv64 -mattr=+xvortex < %s \
# RUN:   | llvm-objdump --mattr=+xvortex -d - \
# RUN:   | FileCheck -check-prefixes=CHECK-DIS %s

# funct7 = 0: warp control & barrier
vx_tmc a0
# CHECK-ASM: vx_tmc a0 # encoding: [0x0b,0x00,0x05,0x00]
# CHECK-DIS: vx_tmc a0

vx_split t0, a0
# CHECK-ASM: vx_split t0, a0 # encoding: [0x8b,0x22,0x05,0x00]
# CHECK-DIS: vx_split t0, a0

vx_split_n t0, a0
# CHECK-ASM: vx_split_n t0, a0
# CHECK-DIS: vx_split_n t0, a0

vx_join t0
# CHECK-ASM: vx_join t0 # encoding: [0x0b,0xb0,0x02,0x00]
# CHECK-DIS: vx_join t0

vx_bar a0, a1
# CHECK-ASM: vx_bar a0, a1
# CHECK-DIS: vx_bar a0, a1

vx_pred a0, a1
# CHECK-ASM: vx_pred a0, a1
# CHECK-DIS: vx_pred a0, a1

vx_pred_n a0, a1
# CHECK-ASM: vx_pred_n a0, a1
# CHECK-DIS: vx_pred_n a0, a1

vx_wsync
# CHECK-ASM: vx_wsync
# CHECK-DIS: vx_wsync

# funct7 = 1: warp vote (funct3 = 0..3) & shuffle (funct3 = 4..7)
vx_vote_all a0, a1
# CHECK-ASM: vx_vote_all a0, a1 # encoding: [0x0b,0x85,0x05,0x02]
# CHECK-DIS: vx_vote_all a0, a1

vx_vote_any a0, a1
# CHECK-ASM: vx_vote_any a0, a1
# CHECK-DIS: vx_vote_any a0, a1

vx_vote_uni a0, a1
# CHECK-ASM: vx_vote_uni a0, a1
# CHECK-DIS: vx_vote_uni a0, a1

vx_vote_ballot a0, a1
# CHECK-ASM: vx_vote_ballot a0, a1
# CHECK-DIS: vx_vote_ballot a0, a1

vx_shfl_up a0, a1, a2
# CHECK-ASM: vx_shfl_up a0, a1, a2
# CHECK-DIS: vx_shfl_up a0, a1, a2

vx_shfl_down a0, a1, a2
# CHECK-ASM: vx_shfl_down a0, a1, a2
# CHECK-DIS: vx_shfl_down a0, a1, a2

vx_shfl_bfly a0, a1, a2
# CHECK-ASM: vx_shfl_bfly a0, a1, a2
# CHECK-DIS: vx_shfl_bfly a0, a1, a2

vx_shfl_idx a0, a1, a2
# CHECK-ASM: vx_shfl_idx a0, a1, a2
# CHECK-DIS: vx_shfl_idx a0, a1, a2
