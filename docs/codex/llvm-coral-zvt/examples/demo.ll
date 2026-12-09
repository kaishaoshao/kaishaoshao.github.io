declare void @llvm.riscv.zvt.msetmtype.i32(i32, i32)
declare void @llvm.riscv.zvt.vtzero.i32(i32 immarg)
declare void @llvm.riscv.zvt.vtle8.i32(i32, ptr)
declare void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 immarg, <vscale x 8 x i8>, <vscale x 8 x i8>)
declare <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32)

define <vscale x 8 x i8> @demo(i32 %mtype, i32 %vtype, i32 %tidx, ptr %p, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  call void @llvm.riscv.zvt.msetmtype.i32(i32 %mtype, i32 %vtype)
  call void @llvm.riscv.zvt.vtzero.i32(i32 0)
  call void @llvm.riscv.zvt.vtle8.i32(i32 %tidx, ptr %p)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
  %res = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 %tidx)
  ret <vscale x 8 x i8> %res
}
