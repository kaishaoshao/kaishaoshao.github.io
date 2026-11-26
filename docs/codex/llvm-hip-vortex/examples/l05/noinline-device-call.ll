; Companion IR lit template for L05.2 (-O0 non-inlined __device__ helper inside divergent branch)
; Verifies SIMT Pass transforms BOTH caller (__global__) AND branchy_helper (__device__ noinline)!
; RUN: llc -mtriple=riscv64 -mcpu=vortex -O0 -verify-machineinstrs < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.cta.tid.x()

define dso_local i32 @branchy_helper(i32 %x) noinline {
; CHECK-LABEL: branchy_helper:
; CHECK:       vx_split
; CHECK:       vx_join
; CHECK:       ret
entry:
  %cmp = icmp sgt i32 %x, 3
  br i1 %cmp, label %then, label %else

then:
  %m = mul nsw i32 %x, 2
  ret i32 %m

else:
  %a = add nsw i32 %x, 1
  ret i32 %a
}

define dso_local void @caller(ptr %out, i64 %n) "vortex-hip-kernel" {
; CHECK-LABEL: caller:
; CHECK:       vx_split
; CHECK:       call branchy_helper
; CHECK:       vx_join
; CHECK:       ret
entry:
  %tid = call i64 @llvm.riscv.vortex.cta.tid.x()
  %cmp = icmp slt i64 %tid, %n
  br i1 %cmp, label %then, label %exit

then:
  %x = trunc i64 %tid to i32
  %v = call i32 @branchy_helper(i32 %x)
  %p = getelementptr inbounds i32, ptr %out, i64 %tid
  store i32 %v, ptr %p, align 4
  br label %exit

exit:
  ret void
}
