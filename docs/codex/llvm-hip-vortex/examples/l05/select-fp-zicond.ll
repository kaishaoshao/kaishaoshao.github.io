; Companion IR lit template for L05.3 (integer & FP select -> branchless Zicond)
; Verifies NO unprotected conditional branch (beq/bne) is emitted for either i64 or float select!
; RUN: llc -mtriple=riscv64 -mcpu=vortex -O2 -verify-machineinstrs < %s | FileCheck %s

define i64 @select_i64(i1 %cond, i64 %a, i64 %b) "vortex-hip-kernel" {
; CHECK-LABEL: select_i64:
; CHECK-NOT:   beq
; CHECK-NOT:   bne
; CHECK:       czero.eqz
; CHECK:       czero.nez
; CHECK:       or
; CHECK:       ret
  %r = select i1 %cond, i64 %a, i64 %b
  ret i64 %r
}

define float @select_f32(i1 %cond, float %a, float %b) "vortex-hip-kernel" {
; CHECK-LABEL: select_f32:
; CHECK-NOT:   beq
; CHECK-NOT:   bne
; CHECK:       fmv.x.w
; CHECK:       czero.eqz
; CHECK:       czero.nez
; CHECK:       fmv.w.x
; CHECK:       ret
  %r = select i1 %cond, float %a, float %b
  ret float %r
}
