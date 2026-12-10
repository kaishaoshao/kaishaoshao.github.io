declare void @llvm.riscv.zvt.msetmtype.i32(i32, i32)
declare <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32)
declare void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 immarg, <vscale x 8 x i8>, <vscale x 8 x i8>)

define void @mixed_vadd_zvt(i32 %mtype, i32 %vtype, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  call void @llvm.riscv.zvt.msetmtype.i32(i32 %mtype, i32 %vtype)
  %t = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 0)
  %c = add <vscale x 8 x i8> %t, %a
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %c, <vscale x 8 x i8> %b)
  ret void
}
