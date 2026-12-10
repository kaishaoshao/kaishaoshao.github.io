#ifndef CORAL_MEM_TD
#define CORAL_MEM_TD
include "CoralRT.td"

def CoralMem_Dialect : Dialect {
  let name = "coral_mem";
  let cppNamespace = "::mlir::coral::mem";
  let dependentDialects = ["::mlir::coral::rt::CoralRTDialect"];
}

def CoralMem_CopyOp : Op<CoralMem_Dialect, "copy"> {
  let arguments = (ins I32:$source, I32:$target, I32Attr:$bytes,
                       StrAttr:$from_region, StrAttr:$to_region,
                       OptionalAttr<I32Attr>:$owner, Variadic<CoralRT_Event>:$dependencies);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}
#endif
