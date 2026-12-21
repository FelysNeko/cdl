"""Triton ordinal helpers for the supported quantization formats."""

import triton
import triton.language as tl


@triton.jit
def e2m1_single_zero_triton_ordinal(v, n):
    sgn = (tl.cast(v, tl.uint32, bitcast=True) >> 31) != 0
    av = tl.minimum(tl.abs(v), 6.0)
    mag = (
        (av > 0.25).to(tl.int32)
        + (av > 0.75).to(tl.int32)
        + (av > 1.25).to(tl.int32)
        + (av > 1.75).to(tl.int32)
        + (av > 2.5).to(tl.int32)
        + (av > 3.5).to(tl.int32)
        + (av > 5.0).to(tl.int32)
    )
    return tl.where(sgn & (mag > 0), 7 - mag, 7 + mag)


@triton.jit
def e4m3_byte_to_fp32(b):
    """Decode an IEEE/OCP E4M3FN byte (0..255, excluding NaN) to fp32."""
    b_u32 = b.to(tl.uint32) & 0xFF
    s = (b_u32 & 0x80) << 24
    e = (b_u32 >> 3) & 0xF
    m = b_u32 & 0x7
    norm = tl.cast(s | ((e + 120) << 23) | (m << 20), tl.float32, bitcast=True)
    sgn = tl.where((b_u32 & 0x80) != 0, -1.0, 1.0)
    sub = (m.to(tl.float32) * (1.0 / 512.0)) * sgn
    return tl.where(e == 0, sub, norm)


@triton.jit
def ue4m3_triton_ordinal(v, n):
    # Software RTNE FP32 -> UE4M3FN so sm_86 works without tl.float8e4nv.
    x = tl.minimum(tl.maximum(v, 2.0**-9), 448.0).to(tl.float32)
    bits = tl.cast(x, tl.uint32, bitcast=True)
    e32 = ((bits >> 23) & 0xFF).to(tl.int32)
    m32 = (bits & 0x7FFFFF).to(tl.int32)
    lsb = (m32 >> 20) & 1
    rem = m32 & 0xFFFFF
    inc = ((rem + 0x7FFFF + lsb) >= 0x100000).to(tl.int32)
    norm_u8 = ((e32 - 120) << 3) + (m32 >> 20) + inc
    sub_u8 = (tl.cast(x * 512.0 + 8388608.0, tl.uint32, bitcast=True) & 0xF).to(
        tl.int32
    )
    key = tl.where(e32 < 121, sub_u8, norm_u8) - 1
    return tl.minimum(tl.maximum(key, 0), n - 1)


@triton.jit
def e8m0_triton_ordinal(v, n):
    v = tl.minimum(tl.maximum(v, 2.0**-127), 2.0**127).to(tl.float32)
    bits = tl.cast(v, tl.uint32, bitcast=True)
    exp8 = (bits >> 23).to(tl.int32)
    mant = (bits & 0x7FFFFF).to(tl.int32)
    return tl.where(
        exp8 == 0,
        (mant > 4194304).to(tl.int32),
        tl.minimum(exp8 + (mant >= 4194304).to(tl.int32), n - 1),
    )


@triton.jit
def e4m3_triton_ordinal(v, n):
    u8 = tl.cast(tl.minimum(tl.maximum(v, -448.0), 448.0).to(tl.float32), tl.float8e4nv)
    b = tl.cast(u8, tl.uint8, bitcast=True).to(tl.int32)
    return tl.minimum(tl.maximum(tl.where(b < 128, b + 127, 254 - b), 0), n - 1)
