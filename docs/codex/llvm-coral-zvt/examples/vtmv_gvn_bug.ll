declare void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 immarg, <vscale x 8 x i8>, <vscale x 8 x i8>)
declare <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32)

define <vscale x 8 x i8> @gvn_hazard(i32 %tidx, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  %before = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 %tidx)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
  %after = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 %tidx)
  %diff = sub <vscale x 8 x i8> %after, %before
  ret <vscale x 8 x i8> %diff
}
