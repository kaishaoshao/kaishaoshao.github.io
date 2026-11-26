#ifndef CORAL_RT_TD
#define CORAL_RT_TD
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

def CoralRT_Dialect : Dialect {
  let name = "coral_rt";
  let cppNamespace = "::mlir::coral::rt";
  let useDefaultTypePrinterParser = 1;
}

def CoralRT_Event : TypeDef<CoralRT_Dialect, "Event"> {
  let mnemonic = "event";
  let assemblyFormat = "";
}

class CoralRT_Op<string mnemonic, list<Trait> traits = []>
    : Op<CoralRT_Dialect, mnemonic, traits>;

def CoralRT_LaunchOp : CoralRT_Op<"launch", [AttrSizedOperandSegments]> {
  let arguments = (ins FlatSymbolRefAttr:$kernel, DenseI32ArrayAttr:$grid,
                       I32Attr:$core_mask, Variadic<I32>:$args,
                       Variadic<CoralRT_Event>:$dependencies);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}

def CoralRT_WaitOp : CoralRT_Op<"wait"> {
  let arguments = (ins CoralRT_Event:$event);
}

def CoralRT_JoinOp : CoralRT_Op<"join"> {
  let arguments = (ins CoralRT_Event:$left, CoralRT_Event:$right);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}
#endif
