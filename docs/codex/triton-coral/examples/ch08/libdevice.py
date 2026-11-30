"""Coral NPU frontend mapping for triton.language.extra.libdevice.

放置位置（triton-coral 工程）：
  third_party/coral/language/coral/libdevice.py
并在 CoralBackend.get_module_map() 中注册：
  {"triton.language.extra.libdevice": libdevice}
"""
from triton.language import core


@core.extern
def exp(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_exp_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def exp2(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_exp2_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def log(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_log_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def rsqrt(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_rsqrt_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def tanh(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_tanh_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def asin(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_asin_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def floor(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_floor_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def ceil(arg0, _semantic=None):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): ("__coral_ceil_f32", core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)
