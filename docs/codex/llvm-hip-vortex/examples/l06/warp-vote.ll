; Companion IR lit template for L06.4 (Warp VX_VOTE_* & VX_SHFL_*)
; RUN: llc -mtriple=riscv64 -mcpu=vortex -verify-machineinstrs < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.vote.ballot(i64)
declare i64 @llvm.riscv.vortex.shfl.down(i64, i64)

define i64 @test_ballot_and_shfl(i64 %pred, i64 %val) "vortex-hip-kernel" {
; CHECK-LABEL: test_ballot_and_shfl:
; CHECK:       vx_vote_ballot
; CHECK:       vx_shfl_down
; CHECK:       ret
  %b = call i64 @llvm.riscv.vortex.vote.ballot(i64 %pred)
  %s = call i64 @llvm.riscv.vortex.shfl.down(i64 %val, i64 193)
  %r = add i64 %b, %s
  ret i64 %r
}
