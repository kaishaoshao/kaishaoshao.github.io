; Companion IR lit template for L04.3 (divergent loop with per-lane early break)
; Verifies zero-IPDOM-stack lowering:
;   1) LoopPreheader saves active mask via llvm.riscv.vortex.active.threads (0xCC4)
;   2) Latch votes all-exit via llvm.riscv.vortex.vote.all BEFORE restoring tmask
;   3) Continue path narrows tmask via llvm.riscv.vortex.pred.n
;   4) Exit restore path restores orig_tmask via llvm.riscv.vortex.tmc
; RUN: llc -mtriple=riscv64 -mcpu=vortex -stop-after=riscv-vortex-divergence < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.cta.tid.x()

define void @divergent_loop_break(ptr %out) "vortex-hip-kernel" {
entry:
  %tid = call i64 @llvm.riscv.vortex.cta.tid.x()
  %limit = add i64 %tid, 1
  br label %loop.header

; CHECK-LABEL: entry:
; CHECK:       %vx.loop.tmask = call i64 @llvm.riscv.vortex.active.threads()
; CHECK:       br label %loop.header

loop.header:
  %i = phi i64 [ 0, %entry ], [ %next, %loop.header ]
  %acc = phi i64 [ 0, %entry ], [ %acc.next, %loop.header ]
  %acc.next = add i64 %acc, %i
  %next = add i64 %i, 1
  %done = icmp sge i64 %next, %limit
  br i1 %done, label %loop.exit, label %loop.header

; CHECK-LABEL: loop.header:
; CHECK:       %vx.all.exit = call i64 @llvm.riscv.vortex.vote.all.i64(i64 %vx.exit.i64)
; CHECK:       br i1 %vx.all.exit.i1, label %loop.header.vx.restore, label %loop.header.vx.cont
; CHECK-LABEL: loop.header.vx.cont:
; CHECK:       call void @llvm.riscv.vortex.pred.n(i64 %vx.exit.i64, i64 %vx.loop.tmask)
; CHECK:       br label %loop.header
; CHECK-LABEL: loop.header.vx.restore:
; CHECK:       call void @llvm.riscv.vortex.tmc(i64 %vx.loop.tmask)
; CHECK:       br label %loop.exit

loop.exit:
  %p = getelementptr inbounds i64, ptr %out, i64 %tid
  store i64 %acc.next, ptr %p, align 8
  ret void
}
