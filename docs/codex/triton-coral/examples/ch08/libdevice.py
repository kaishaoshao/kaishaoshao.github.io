"""Coral NPU frontend mapping for triton.language.extra.libdevice.

放置位置（triton-coral 工程）：
  third_party/coral/language/coral/libdevice.py
并在 CoralBackend.get_module_map() 中注册：
  {"triton.language.extra.libdevice": libdevice}

符号命名策略：
- 凡 C99 libm 已有标准单精度函数（expf/exp2f/logf/tanhf/erff/sinf/cosf/asinf/floorf/ceilf），
  直接映射到同一套 C99 符号，从而与 MLIR `ConvertMathToLibmPass`（处理 `tl.exp`/`tl.log` 等）
  以及 LLVM intrinsic 回退共享同一份 `libcoral_math.a`（或 `coral_libm.bc`），不维护两套库！
- C99 未定义的扩展函数（如 rsqrt），使用 `__coral_*` 前缀并在同一库中实现。
"""
from triton.language import core


@core.extern
def exp(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("expf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def exp2(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("exp2f", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def log(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("logf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def log2(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("log2f", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def tanh(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("tanhf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def erf(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("erff", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def sin(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("sinf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def cos(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("cosf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def asin(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("asinf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def floor(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("floorf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def ceil(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("ceilf", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def rsqrt(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_rsqrt_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)
