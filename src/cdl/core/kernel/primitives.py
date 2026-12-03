"""Shape-agnostic Triton device functions for dynamic-window CDL quantization.

Everything here operates on register tensors of arbitrary shape and never
touches ``program_id``.  The kernels in ``ccdl`` / ``ecdl`` are responsible for
memory layout, masks and program ids.

Host code computes the CDL window width ``WIDTH`` from ``kappa`` and
passes it as a ``tl.constexpr``, letting Triton fully unroll the window loops
with zero runtime ``sqrt`` or branching.
"""

import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def cdl_window(
    v,
    level_ptr,
    gap_ptr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    ordinal,
):
    """Companded continuous position ``c``, clamped window start, and gap."""

    key = ordinal(v, N)
    klev = tl.load(level_ptr + key)
    left = tl.maximum(key - 1, 0)
    kgap = tl.where(
        v >= klev,
        tl.load(gap_ptr + key),
        tl.load(gap_ptr + left),
    )
    c = key.to(tl.float32) + (v - klev) / kgap
    t_near = tl.minimum(
        tl.maximum(tl.floor(c + 0.5), 0.0),
        float(N - 1),
    ).to(tl.int32)
    start = tl.minimum(tl.maximum(t_near - WIDTH // 2, 0), N - WIDTH)
    return c, start, t_near, kgap


@triton.jit
def cdl_weight(c, t, t_near, m, kappa):
    """Unnormalised CDL weight of level ``t`` (1.0 at the nearest level)."""

    d = c - t
    return tl.where(
        t == t_near,
        1.0,
        tl.math.exp2(tl.minimum(-kappa * d * d - m, 0.0) * LOG2E),
    )


@triton.jit
def cdl_sample(
    v,
    level_ptr,
    gap_ptr,
    kappa,
    u,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    ordinal,
):
    """Sample an index from the statically unrolled CDL window."""

    c, start, t_near, _ = cdl_window(v, level_ptr, gap_ptr, N, WIDTH, ordinal)
    m = -kappa * (t_near - c) * (t_near - c)

    z = tl.zeros_like(c)
    for j in tl.static_range(0, WIDTH):
        t = (start + j).to(tl.float32)
        z += cdl_weight(c, t, t_near, m, kappa)

    d_left = (start - 1).to(tl.float32) - c
    e_left = tl.math.exp2(tl.minimum(-kappa * d_left * d_left - m, 0.0) * LOG2E)
    off = tl.where(u * z >= e_left * start.to(tl.float32), start, 0)

    acc = tl.zeros_like(c)
    cnt = tl.zeros_like(c).to(tl.int32)
    uz = u * z
    for j in tl.static_range(0, WIDTH):
        t = (start + j).to(tl.float32)
        acc += cdl_weight(c, t, t_near, m, kappa)
        cnt += (acc <= uz).to(tl.int32)
    return tl.minimum(off + cnt, start + WIDTH - 1)


@triton.jit
def cdl_proxy_coeffs(
    v,
    level_ptr,
    gap_ptr,
    kappa,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    ordinal,
):
    """Gradient coefficients of the CDL proxy over the statically unrolled window.

    Returns ``(dth_coeff, ds_coeff)`` such that, for upstream gradient ``g``::

        dtheta = g * dth_coeff
        ds     = g * ds_coeff
    """

    dth_coeff, ds_coeff, _ = cdl_proxy_value_coeffs(
        v, level_ptr, gap_ptr, kappa, N, WIDTH, ordinal
    )
    return dth_coeff, ds_coeff


@triton.jit
def cdl_proxy_value_coeffs(
    v,
    level_ptr,
    gap_ptr,
    kappa,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    ordinal,
):
    """Like ``cdl_proxy_coeffs`` but also returns the proxy value.

    Returns ``(dth_coeff, ds_coeff, p)`` where ``p = E[level | v]`` is the
    unit-scale CDL proxy (``formulae.q_d`` with ``q = 1``).
    """

    c, start, t_near, kgap = cdl_window(v, level_ptr, gap_ptr, N, WIDTH, ordinal)
    m = -kappa * (t_near - c) * (t_near - c)

    z = tl.zeros_like(c)
    sl = tl.zeros_like(c)
    sa = tl.zeros_like(c)
    sal = tl.zeros_like(c)
    for j in tl.static_range(0, WIDTH):
        t = (start + j).to(tl.float32)
        d = c - t
        e = cdl_weight(c, t, t_near, m, kappa)
        lv = tl.load(level_ptr + (start + j)).to(tl.float32)
        a = -2.0 * kappa * d
        z += e
        sl += e * lv
        sa += e * a
        sal += e * a * lv

    inv_z = 1.0 / z
    p_lt = sl * inv_z
    dth_coeff = (sal * inv_z - p_lt * (sa * inv_z)) / kgap
    ds_coeff = p_lt - v * dth_coeff
    return dth_coeff, ds_coeff, p_lt
