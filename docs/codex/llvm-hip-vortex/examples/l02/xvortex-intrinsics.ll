; Companion ISel lit template for L02.3 (copy to llvm/test/CodeGen/RISCV/xvortex-intrinsics.ll)
; RUN: llc -mtriple=riscv64 -mcpu=vortex -verify-machineinstrs < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.vote.all.i64(i64)
declare i64 @llvm.riscv.vortex.shfl.down(i64, i64)
declare i64 @llvm.riscv.vortex.cta.tid.x()

define i64 @test_vote_all(i64 %pred) {
; CHECK-LABEL: test_vote_all:
; CHECK:       vx_vote_all a0, a0
; CHECK-NEXT:  ret
  %r = call i64 @llvm.riscv.vortex.vote.all.i64(i64 %pred)
  ret i64 %r
}

define i64 @test_shfl_down(i64 %val, i64 %bc) {
; CHECK-LABEL: test_shfl_down:
; CHECK:       vx_shfl_down a0, a0, a1
; CHECK-NEXT:  ret
  %r = call i64 @llvm.riscv.vortex.shfl.down(i64 %val, i64 %bc)
  ret i64 %r
}

define i64 @test_tid_x() {
; CHECK-LABEL: test_tid_x:
; CHECK:       csrr a0, 3283
; CHECK-NEXT:  ret
  %r = call i64 @llvm.riscv.vortex.cta.tid.x()
  ret i64 %r
}
