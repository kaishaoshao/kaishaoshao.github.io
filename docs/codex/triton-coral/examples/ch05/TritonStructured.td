#ifndef CORAL_TRITON_STRUCTURED_TD
#define CORAL_TRITON_STRUCTURED_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def TritonStructured_Dialect : Dialect {
  let name = "tts";
  let cppNamespace = "::mlir::tts";
  let summary = "Complete structured pointer & load/store dialect for Coral (triton-shared aligned)";
  let description = [{
    Complete 6-Op structured dialect bridging Triton pointer arithmetic (tt.addptr /
    tt.make_range / tt.splat / tt.make_tensor_ptr / scf.for iter_args) to standard
    MLIR MemRef + Tensor + Linalg + Bufferization:
      1. tts.make_tptr           - structured tensor pointer with base/sizes/strides/offsets/shape/order
      2. tts.load                - structured masked load with per-dim valid sizes & other fill
      3. tts.store               - structured masked store with per-dim valid sizes
      4. tts.get_structured_state - loop-carried pointer + dynamic offsets/strides state handoff
      5. tts.gather              - irregular indirect indexed load fallback
      6. tts.scatter             - irregular indirect indexed store fallback
  }];
}

class TTS_Op<string mnemonic, list<Trait> traits = []>
    : Op<TritonStructured_Dialect, mnemonic, traits>;

def TTS_MakeTensorPtrOp : TTS_Op<"make_tptr", [Pure, AttrSizedOperandSegments]> {
  let summary = "Construct a structured tensor pointer view with explicit sizes, strides, offsets, and shape";
  let arguments = (ins
    AnyMemRef:$base,
    Variadic<Index>:$sizes,
    Variadic<Index>:$strides,
    Variadic<Index>:$offsets,
    Variadic<Index>:$shape,
    DenseI64ArrayAttr:$static_sizes,
    DenseI64ArrayAttr:$static_strides,
    DenseI64ArrayAttr:$static_offsets,
    DenseI32ArrayAttr:$order
  );
  let results = (outs AnyMemRef:$result);
  let hasVerifier = 1;
}

def TTS_LoadOp : TTS_Op<"load", [MemoryEffects<[MemRead]>, AttrSizedOperandSegments]> {
  let summary = "Structured load from a tts.make_tptr view with optional per-dimension mask bounds and other value";
  let arguments = (ins
    AnyMemRef:$ptr,
    Variadic<Index>:$mask_dims,
    DenseI64ArrayAttr:$static_mask_dims,
    Optional<AnyType>:$other
  );
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def TTS_StoreOp : TTS_Op<"store", [MemoryEffects<[MemWrite]>]> {
  let summary = "Structured store of a ranked tensor to a tts.make_tptr view with optional per-dimension mask bounds";
  let arguments = (ins
    AnyMemRef:$ptr,
    AnyRankedTensor:$value,
    Variadic<Index>:$mask_dims,
    DenseI64ArrayAttr:$static_mask_dims
  );
  let hasVerifier = 1;
}

def TTS_GetStructuredStateOp : TTS_Op<"get_structured_state", [Pure, AttrSizedResultSegments]> {
  let summary = "Placeholder carrying structured pointer, offsets, and strides across SCF loop boundaries";
  let arguments = (ins AnyType:$input);
  let results = (outs
    AnyType:$structured,
    Variadic<Index>:$offsets,
    Variadic<Index>:$strides
  );
  let hasVerifier = 1;
}

def TTS_GatherOp : TTS_Op<"gather", [MemoryEffects<[MemRead]>, AttrSizedOperandSegments]> {
  let summary = "Irregular indirect indexed load (fallback when PtrAnalysis cannot prove affine stride)";
  let arguments = (ins
    AnyMemRef:$ptr,
    AnyRankedTensor:$offsets,
    Optional<AnyRankedTensor>:$mask,
    Optional<AnyType>:$other
  );
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def TTS_ScatterOp : TTS_Op<"scatter", [MemoryEffects<[MemWrite]>]> {
  let summary = "Irregular indirect indexed store (fallback when PtrAnalysis cannot prove affine stride)";
  let arguments = (ins
    AnyMemRef:$ptr,
    AnyRankedTensor:$offsets,
    AnyRankedTensor:$value,
    Optional<AnyRankedTensor>:$mask
  );
  let hasVerifier = 1;
}

#endif // CORAL_TRITON_STRUCTURED_TD
