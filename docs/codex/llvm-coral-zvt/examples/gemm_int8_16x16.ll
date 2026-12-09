declare void @llvm.riscv.zvt.msetmtype.i32(i32, i32)
declare i32 @llvm.riscv.zvt.msettm.i32(i32)
declare i32 @llvm.riscv.zvt.msettn.i32(i32)
declare i32 @llvm.riscv.zvt.msettk.i32(i32)
declare void @llvm.riscv.zvt.vtzero.i32(i32 immarg)
declare void @llvm.riscv.zvt.vtle8.i32(i32, ptr)
declare void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 immarg, <vscale x 8 x i8>, <vscale x 8 x i8>)
declare void @llvm.riscv.zvt.vtse8.i32(i32, ptr)
declare void @llvm.riscv.zvt.vtdiscard()

define void @gemm_int8_kloop(i32 %mtype, i32 %vtype, i32 %K, ptr %a_ptr, ptr %b_ptr, ptr %c_ptr, <vscale x 8 x i8> %va, <vscale x 8 x i8> %vb) {
entry:
  call void @llvm.riscv.zvt.msetmtype.i32(i32 %mtype, i32 %vtype)
  %tm = call i32 @llvm.riscv.zvt.msettm.i32(i32 16)
  %tn = call i32 @llvm.riscv.zvt.msettn.i32(i32 16)
  %tk = call i32 @llvm.riscv.zvt.msettk.i32(i32 4)
  call void @llvm.riscv.zvt.vtzero.i32(i32 0)
  call void @llvm.riscv.zvt.vtzero.i32(i32 1)
  br label %loop

loop:
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %pA = getelementptr inbounds i8, ptr %a_ptr, i32 %k
  %pB = getelementptr inbounds i8, ptr %b_ptr, i32 %k
  call void @llvm.riscv.zvt.vtle8.i32(i32 2, ptr %pA)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %va, <vscale x 8 x i8> %vb)
  call void @llvm.riscv.zvt.vtle8.i32(i32 3, ptr %pB)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 1, <vscale x 8 x i8> %va, <vscale x 8 x i8> %vb)
  %k.next = add nuw nsw i32 %k, 4
  %cond = icmp slt i32 %k.next, %K
  br i1 %cond, label %loop, label %exit

exit:
  call void @llvm.riscv.zvt.vtse8.i32(i32 0, ptr %c_ptr)
  call void @llvm.riscv.zvt.vtdiscard()
  ret void
}
