; Companion IR lit template for L06.2 (-O2 barrier non-reordering)
; RUN: opt -mtriple=riscv64 -mcpu=vortex -passes='default<O2>' -S < %s \
; RUN:   | llc -mtriple=riscv64 -mcpu=vortex -O2 | FileCheck %s

declare i64 @llvm.riscv.vortex.cta.id()
declare i64 @llvm.riscv.vortex.cta.size()
declare void @llvm.riscv.vortex.barrier(i64, i64)

define i32 @no_reorder_across_bar(ptr %lmem, i32 %val) "vortex-hip-kernel" {
; CHECK-LABEL: no_reorder_across_bar:
; CHECK:       sw a1, 0(a0)
; CHECK-DAG:   csrr [[ID:[a-z0-9]+]], 3280
; CHECK-DAG:   csrr [[SZ:[a-z0-9]+]], 3282
; CHECK:       vx_bar [[ID]], [[SZ]]
; CHECK:       lw a0, 4(a0)
  store i32 %val, ptr %lmem, align 4
  %id = call i64 @llvm.riscv.vortex.cta.id()
  %sz = call i64 @llvm.riscv.vortex.cta.size()
  call void @llvm.riscv.vortex.barrier(i64 %id, i64 %sz)
  %p1 = getelementptr inbounds i32, ptr %lmem, i64 1
  %r = load i32, ptr %p1, align 4
  ret i32 %r
}
