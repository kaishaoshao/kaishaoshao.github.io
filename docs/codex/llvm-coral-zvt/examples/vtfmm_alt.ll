declare void @llvm.riscv.zvt.vtfmm.alt.tvv.i32.nxv8i8.nxv8i8(i32 immarg, <vscale x 8 x i8>, <vscale x 8 x i8>)
declare void @llvm.riscv.zvt.vtfmm.alt.tvv.i32.nxv8f16.nxv8f16(i32 immarg, <vscale x 8 x half>, <vscale x 8 x half>)

define void @test_alt_fp8(<vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  call void @llvm.riscv.zvt.vtfmm.alt.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
  ret void
}

define void @test_alt_fp16(<vscale x 8 x half> %a, <vscale x 8 x half> %b) {
  call void @llvm.riscv.zvt.vtfmm.alt.tvv.i32.nxv8f16.nxv8f16(i32 1, <vscale x 8 x half> %a, <vscale x 8 x half> %b)
  ret void
}
