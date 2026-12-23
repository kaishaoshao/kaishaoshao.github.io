"""Coral NPU frontend mapping for triton.language.extra.libdevice.

Maps standard C99 single-precision math functions onto runtime/coral_libm.c
(compiled with -ffunction-sections and linked with --gc-sections so unused
functions consume 0 B of CoralNPU's 8 KiB ITCM).
"""
from triton.language import core


def _unary(name, sym, arg0, _semantic):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): (sym, core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


def _binary(sym, arg0, arg1, _semantic):
    return core.extern_elementwise(
        "coral_libm", "", [arg0, arg1], {
            (core.dtype("fp32"), core.dtype("fp32")): (sym, core.dtype("fp32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def exp(arg0, _semantic=None): return _unary("exp", "expf", arg0, _semantic)
@core.extern
def exp2(arg0, _semantic=None): return _unary("exp2", "exp2f", arg0, _semantic)
@core.extern
def expm1(arg0, _semantic=None): return _unary("expm1", "expm1f", arg0, _semantic)
@core.extern
def log(arg0, _semantic=None): return _unary("log", "logf", arg0, _semantic)
@core.extern
def log2(arg0, _semantic=None): return _unary("log2", "log2f", arg0, _semantic)
@core.extern
def log10(arg0, _semantic=None): return _unary("log10", "log10f", arg0, _semantic)
@core.extern
def log1p(arg0, _semantic=None): return _unary("log1p", "log1pf", arg0, _semantic)
@core.extern
def tanh(arg0, _semantic=None): return _unary("tanh", "tanhf", arg0, _semantic)
@core.extern
def sinh(arg0, _semantic=None): return _unary("sinh", "sinhf", arg0, _semantic)
@core.extern
def cosh(arg0, _semantic=None): return _unary("cosh", "coshf", arg0, _semantic)
@core.extern
def erf(arg0, _semantic=None): return _unary("erf", "erff", arg0, _semantic)
@core.extern
def erfc(arg0, _semantic=None): return _unary("erfc", "erfcf", arg0, _semantic)
@core.extern
def sin(arg0, _semantic=None): return _unary("sin", "sinf", arg0, _semantic)
@core.extern
def cos(arg0, _semantic=None): return _unary("cos", "cosf", arg0, _semantic)
@core.extern
def tan(arg0, _semantic=None): return _unary("tan", "tanf", arg0, _semantic)
@core.extern
def asin(arg0, _semantic=None): return _unary("asin", "asinf", arg0, _semantic)
@core.extern
def acos(arg0, _semantic=None): return _unary("acos", "acosf", arg0, _semantic)
@core.extern
def atan(arg0, _semantic=None): return _unary("atan", "atanf", arg0, _semantic)
@core.extern
def asinh(arg0, _semantic=None): return _unary("asinh", "asinhf", arg0, _semantic)
@core.extern
def acosh(arg0, _semantic=None): return _unary("acosh", "acoshf", arg0, _semantic)
@core.extern
def atanh(arg0, _semantic=None): return _unary("atanh", "atanhf", arg0, _semantic)
@core.extern
def floor(arg0, _semantic=None): return _unary("floor", "floorf", arg0, _semantic)
@core.extern
def ceil(arg0, _semantic=None): return _unary("ceil", "ceilf", arg0, _semantic)
@core.extern
def trunc(arg0, _semantic=None): return _unary("trunc", "truncf", arg0, _semantic)
@core.extern
def round(arg0, _semantic=None): return _unary("round", "roundf", arg0, _semantic)
@core.extern
def rint(arg0, _semantic=None): return _unary("rint", "rintf", arg0, _semantic)
@core.extern
def fabs(arg0, _semantic=None): return _unary("fabs", "fabsf", arg0, _semantic)
@core.extern
def sqrt(arg0, _semantic=None): return _unary("sqrt", "sqrtf", arg0, _semantic)
@core.extern
def rsqrt(arg0, _semantic=None): return _unary("rsqrt", "__coral_rsqrt_f32", arg0, _semantic)
@core.extern
def cbrt(arg0, _semantic=None): return _unary("cbrt", "cbrtf", arg0, _semantic)
@core.extern
def pow(arg0, arg1, _semantic=None): return _binary("powf", arg0, arg1, _semantic)
@core.extern
def atan2(arg0, arg1, _semantic=None): return _binary("atan2f", arg0, arg1, _semantic)
@core.extern
def hypot(arg0, arg1, _semantic=None): return _binary("hypotf", arg0, arg1, _semantic)
@core.extern
def fmod(arg0, arg1, _semantic=None): return _binary("fmodf", arg0, arg1, _semantic)
@core.extern
def copysign(arg0, arg1, _semantic=None): return _binary("copysignf", arg0, arg1, _semantic)


def _unary_i32(sym, arg0, _semantic):
    return core.extern_elementwise(
        "coral_libm", "", [arg0], {
            (core.dtype("fp32"),): (sym, core.dtype("int32")),
        }, is_pure=True, _semantic=_semantic)


@core.extern
def isnan(arg0, _semantic=None): return _unary_i32("__coral_isnan_f32", arg0, _semantic)
@core.extern
def isinf(arg0, _semantic=None): return _unary_i32("__coral_isinf_f32", arg0, _semantic)
@core.extern
def erfcx(arg0, _semantic=None): return _unary("erfcx", "erfcxf", arg0, _semantic)
@core.extern
def nextafter(arg0, arg1, _semantic=None): return _binary("nextafterf", arg0, arg1, _semantic)
