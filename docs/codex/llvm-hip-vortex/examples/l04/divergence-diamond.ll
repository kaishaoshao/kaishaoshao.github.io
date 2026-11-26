; Companion IR lit template for L04.3 (diamond divergent branch)
; RUN: llc -mtriple=riscv64 -mcpu=vortex -stop-after=riscv-vortex-divergence < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.cta.tid.x()

define void @diamond_branch(ptr %out, i64 %n) "vortex-hip-kernel" {
entry:
  %tid = call i64 @llvm.riscv.vortex.cta.tid.x()
  %cmp = icmp slt i64 %tid, %n
  br i1 %cmp, label %then, label %else

then:
  %p1 = getelementptr inbounds i32, ptr %out, i64 %tid
  store i32 10, ptr %p1, align 4
  br label %exit

else:
  %p2 = getelementptr inbounds i32, ptr %out, i64 %tid
  store i32 20, ptr %p2, align 4
  br label %exit

exit:
; CHECK-LABEL: exit:
; CHECK:       call void @llvm.riscv.vortex.join(i64 %{{.*}})
; CHECK-NEXT:  ret void
  ret void
}
