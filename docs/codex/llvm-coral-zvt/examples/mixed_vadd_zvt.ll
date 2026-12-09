declare void @llvm.riscv.zvt.msetmtype.i32(i32, i32)
declare void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 immarg, <vscale x 8 x i8>, <vscale x 8 x i8>)

define <vscale x 8 x i8> @mixed_vadd_zvt(i32 %mtype, i32 %vtype, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  %c = add <vscale x 8 x i8> %a, %b
  call void @llvm.riscv.zvt.msetmtype.i32(i32 %mtype, i32 %vtype)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %c, <vscale x 8 x i8> %b)
  %d = add <vscale x 8 x i8> %c, %a
  ret <vscale x 8 x i8> %d
}
