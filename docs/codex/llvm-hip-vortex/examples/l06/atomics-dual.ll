; Companion IR lit template for L06.3 (dual-track A-enabled vs default no-A atomics)
; RUN: llc -mtriple=riscv64 -mcpu=vortex -mattr=+a < %s | FileCheck %s --check-prefix=WITH-A
; RUN: llc -mtriple=riscv64 -mcpu=vortex < %s | FileCheck %s --check-prefix=NO-A

define i32 @hist_add(ptr %bin) "vortex-hip-kernel" {
; WITH-A-LABEL: hist_add:
; WITH-A:       amoadd.w a0, a1, (a0)
; NO-A-LABEL:   hist_add:
; NO-A:         call __atomic_fetch_add_4
  %old = atomicrmw add ptr %bin, i32 1 monotonic, align 4
  ret i32 %old
}

define i32 @release_publish(ptr %flag) "vortex-hip-kernel" {
; WITH-A-LABEL: release_publish:
; WITH-A:       amoadd.w.rl a0, a1, (a0)
  %old = atomicrmw add ptr %flag, i32 1 release, align 4
  ret i32 %old
}

define i32 @cas_word(ptr %p, i32 %cmp, i32 %val) "vortex-hip-kernel" {
; WITH-A-LABEL: cas_word:
; WITH-A:       lr.w.aqrl
; WITH-A:       sc.w.rl
  %res = cmpxchg ptr %p, i32 %cmp, i32 %val acq_rel monotonic
  %old = extractvalue { i32, i1 } %res, 0
  ret i32 %old
}
