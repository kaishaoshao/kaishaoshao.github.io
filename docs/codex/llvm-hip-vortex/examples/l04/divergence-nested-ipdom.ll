; Companion IR lit template for L04.3 (two-level nested divergence sharing %exit IPDOM)
; Verifies LIFO order: inner token MUST be joined before outer token!
; RUN: llc -mtriple=riscv64 -mcpu=vortex -stop-after=riscv-vortex-divergence < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.cta.tid.x()

define void @nested_shared_ipdom(ptr %out, i64 %n, i64 %m) "vortex-hip-kernel" {
entry:
  %tid = call i64 @llvm.riscv.vortex.cta.tid.x()
  %c1 = icmp slt i64 %tid, %n
  br i1 %c1, label %inner, label %exit

inner:
  %c2 = icmp slt i64 %tid, %m
  br i1 %c2, label %body, label %exit

body:
  %p = getelementptr inbounds i32, ptr %out, i64 %tid
  store i32 99, ptr %p, align 4
  br label %exit

exit:
; CHECK-LABEL: exit:
; CHECK:       call void @llvm.riscv.vortex.join(i64 %vx.tok1)
; CHECK-NEXT:  call void @llvm.riscv.vortex.join(i64 %vx.tok)
; CHECK-NEXT:  ret void
  ret void
}
