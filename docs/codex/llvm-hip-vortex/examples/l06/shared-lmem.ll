; Companion IR lit template for L06.1 (static + dynamic addrspace(3) -> VX_CSR_CTA_LMEM_ADDR)
; RUN: llc -mtriple=riscv64 -mcpu=vortex -stop-after=riscv-vortex-lower-shared < %s | FileCheck %s

@static_buf = internal addrspace(3) global [16 x i32] undef, align 16
@dyn_buf    = external addrspace(3) global [0 x i8], align 16

define i32 @shared_access(i64 %idx) "vortex-hip-kernel" {
; CHECK-LABEL: define i32 @shared_access
; CHECK:       %[[BASE:.*]] = call i64 @llvm.riscv.vortex.cta.lmem.addr()
; CHECK-NOT:   addrspace(3)
entry:
  %p_static = getelementptr inbounds [16 x i32], ptr addrspace(3) @static_buf, i64 0, i64 %idx
  store i32 7, ptr addrspace(3) %p_static, align 4
  %p_dyn = getelementptr inbounds [0 x i8], ptr addrspace(3) @dyn_buf, i64 0, i64 %idx
  %b = load i8, ptr addrspace(3) %p_dyn, align 1
  %v = load i32, ptr addrspace(3) %p_static, align 4
  %z = zext i8 %b to i32
  %r = add i32 %v, %z
  ret i32 %r
}
