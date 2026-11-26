// Isolate the call ABI selected by SelectDeviceMatmul.cpp.
module attributes {llvm.target_triple = "riscv32-unknown-unknown-elf",
                   llvm.data_layout = "e-m:e-p:32:32-i64:64-n32-S128"} {
  func.func private @coral_zvt_accumulate_i8(memref<16x32xi8>, memref<32x16xi8>,
      memref<16x16xi32>) attributes {llvm.emit_c_interface}
  func.func private @coral_accumulate_f16(memref<16x16xf16>, memref<16x16xf16>,
      memref<16x16xf32>) attributes {llvm.emit_c_interface}

  func.func @integer_tile(%a: memref<16x32xi8>, %b: memref<32x16xi8>,
      %c: memref<16x16xi32>) {
    func.call @coral_zvt_accumulate_i8(%a, %b, %c)
        : (memref<16x32xi8>, memref<32x16xi8>, memref<16x16xi32>) -> ()
    return
  }

  func.func @half_tile(%a: memref<16x16xf16>, %b: memref<16x16xf16>,
      %c: memref<16x16xf32>) {
    func.call @coral_accumulate_f16(%a, %b, %c)
        : (memref<16x16xf16>, memref<16x16xf16>, memref<16x16xf32>) -> ()
    return
  }
}
