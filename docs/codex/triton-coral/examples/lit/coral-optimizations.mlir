// RUN: %mlir_opt %s --split-input-file --linalg-generalize-named-ops --linalg-fuse-elementwise-ops --canonicalize --cse | %coral_filecheck %s --check-prefix=FUSE
// RUN: %mlir_opt %s --split-input-file --loop-invariant-code-motion --canonicalize | %coral_filecheck %s --check-prefix=LICM

// -----
// Test 1: Softmax 链 sub -> exp -> mul 融合为单个 linalg.generic
// FUSE-LABEL: func.func @lit_softmax_fusion
// FUSE: linalg.generic
// FUSE: arith.subf
// FUSE: math.exp
// FUSE: arith.mulf
// FUSE-NOT: linalg.generic
#map1d = affine_map<(d0) -> (d0)>
func.func @lit_softmax_fusion(%x: tensor<256xf32>, %m: f32, %inv: f32) -> tensor<256xf32> {
  %e0 = tensor.empty() : tensor<256xf32>
  %sub = linalg.generic {indexing_maps = [#map1d, #map1d], iterator_types = ["parallel"]}
    ins(%x : tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %d = arith.subf %in, %m : f32
    linalg.yield %d : f32
  } -> tensor<256xf32>
  %e1 = tensor.empty() : tensor<256xf32>
  %ex = linalg.generic {indexing_maps = [#map1d, #map1d], iterator_types = ["parallel"]}
    ins(%sub : tensor<256xf32>) outs(%e1 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = math.exp %in : f32
    linalg.yield %v : f32
  } -> tensor<256xf32>
  %e2 = tensor.empty() : tensor<256xf32>
  %res = linalg.generic {indexing_maps = [#map1d, #map1d], iterator_types = ["parallel"]}
    ins(%ex : tensor<256xf32>) outs(%e2 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %r = arith.mulf %in, %inv : f32
    linalg.yield %r : f32
  } -> tensor<256xf32>
  return %res : tensor<256xf32>
}

// -----
// Test 2: Transpose 折叠进下游 indexing_maps（消除显式 linalg.transpose）
// FUSE: #[[TRANS_MAP:.*]] = affine_map<(d0, d1) -> (d1, d0)>
// FUSE-LABEL: func.func @lit_transpose_fold
// FUSE-NOT: linalg.transpose
// FUSE: linalg.generic {indexing_maps = [#[[TRANS_MAP]]
#map2d = affine_map<(d0, d1) -> (d0, d1)>
func.func @lit_transpose_fold(%A: tensor<32x32xf32>, %B: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %e0 = tensor.empty() : tensor<32x32xf32>
  %At = linalg.transpose ins(%A : tensor<32x32xf32>) outs(%e0 : tensor<32x32xf32>) permutation = [1, 0]
  %e1 = tensor.empty() : tensor<32x32xf32>
  %C = linalg.generic {indexing_maps = [#map2d, #map2d, #map2d], iterator_types = ["parallel", "parallel"]}
    ins(%At, %B : tensor<32x32xf32>, tensor<32x32xf32>) outs(%e1 : tensor<32x32xf32>) {
  ^bb0(%x: f32, %y: f32, %z: f32):
    %s = arith.addf %x, %y : f32
    linalg.yield %s : f32
  } -> tensor<32x32xf32>
  return %C : tensor<32x32xf32>
}

// -----
// Test 3: Zvt 权重 B 的 linalg.pack 经 LICM 自动外提到 scf.for 之前
// LICM-LABEL: func.func @lit_zvt_pack_hoist
// LICM: linalg.pack %arg1
// LICM: scf.for
// LICM: linalg.pack %extracted_slice
func.func private @coral_zvt_matmul_packed(
    tensor<1x16x16x4xi8>, tensor<16x4x4x16xi8>, tensor<16x64xi32>) -> tensor<16x64xi32>

func.func @lit_zvt_pack_hoist(%A: tensor<64x64xi8>, %B: tensor<64x64xi8>, %C: tensor<64x64xi32>)
    -> tensor<64x64xi32> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %res = scf.for %m = %c0 to %c64 step %c16 iter_args(%acc = %C) -> (tensor<64x64xi32>) {
    %eb = tensor.empty() : tensor<16x4x4x16xi8>
    %bp = linalg.pack %B inner_dims_pos = [0, 1] inner_tiles = [4, 16] into %eb
        : tensor<64x64xi8> -> tensor<16x4x4x16xi8>
    %as = tensor.extract_slice %A[%m, 0] [16, 64] [1, 1] : tensor<64x64xi8> to tensor<16x64xi8>
    %ea = tensor.empty() : tensor<1x16x16x4xi8>
    %ap = linalg.pack %as inner_dims_pos = [0, 1] inner_tiles = [16, 4] into %ea
        : tensor<16x64xi8> -> tensor<1x16x16x4xi8>
    %cs = tensor.extract_slice %acc[%m, 0] [16, 64] [1, 1] : tensor<64x64xi32> to tensor<16x64xi32>
    %out = func.call @coral_zvt_matmul_packed(%ap, %bp, %cs)
        : (tensor<1x16x16x4xi8>, tensor<16x4x4x16xi8>, tensor<16x64xi32>) -> tensor<16x64xi32>
    %next = tensor.insert_slice %out into %acc[%m, 0] [16, 64] [1, 1]
        : tensor<16x64xi32> into tensor<64x64xi32>
    scf.yield %next : tensor<64x64xi32>
  }
  return %res : tensor<64x64xi32>
}
