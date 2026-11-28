import triton
import triton.language as tl

from cdl.core.kernel.primitives import (
    cdl_proxy_coeffs,
    cdl_sample,
)


def _ccdl_fwd_configs() -> list[triton.Config]:
    return [
        triton.Config({"BB": 1}, num_warps=1),
        triton.Config({"BB": 1}, num_warps=2),
        triton.Config({"BB": 2}, num_warps=2),
        triton.Config({"BB": 2}, num_warps=4),
        triton.Config({"BB": 4}, num_warps=4, num_stages=2),
        triton.Config({"BB": 4}, num_warps=4, num_stages=3),
        triton.Config({"BB": 8}, num_warps=4, num_stages=2),
        triton.Config({"BB": 8}, num_warps=8),
        triton.Config({"BB": 16}, num_warps=8, num_stages=2),
    ]


def _ccdl_bwd_configs() -> list[triton.Config]:
    return [
        triton.Config({"BB": 1}, num_warps=1),
        triton.Config({"BB": 1}, num_warps=2),
        triton.Config({"BB": 2}, num_warps=2),
        triton.Config({"BB": 2}, num_warps=4),
        triton.Config({"BB": 4}, num_warps=2, num_stages=2),
        triton.Config({"BB": 4}, num_warps=4),
        triton.Config({"BB": 8}, num_warps=4, num_stages=2),
        triton.Config({"BB": 16}, num_warps=8, num_stages=2),
    ]


@triton.autotune(
    configs=_ccdl_fwd_configs(),
    key=["M_BUCKET", "NB_BUCKET", "TPB", "TN", "TW", "QN", "QW", "SCALE_BIAS"],
    cache_results=True,
)
@triton.jit
def _ccdl_fwd(
    th_ptr,
    thl_ptr,
    thg_ptr,
    kt,
    t_ordinal,
    q_ptr,
    QS,
    ql_ptr,
    qg_ptr,
    kq,
    q_ordinal,
    al_ptr,
    seed_ptr,
    pt_ptr,
    ps_ptr,
    M,
    K,
    NB,
    M_BUCKET: tl.constexpr,
    NB_BUCKET: tl.constexpr,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    TW: tl.constexpr,
    QN: tl.constexpr,
    QW: tl.constexpr,
    BB: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
):
    r = tl.program_id(0)
    gb = tl.program_id(1)
    al = tl.load(al_ptr)

    b0 = gb * BB
    offs_b = b0 + tl.arange(0, BB)
    bmask = offs_b < NB

    qv = tl.load(q_ptr + r * QS + offs_b, mask=bmask, other=0.0).to(tl.float32)
    seed = tl.load(seed_ptr).to(tl.int32)
    uq = tl.rand(seed, M * K + r * QS + offs_b)
    q_indices = cdl_sample(qv, ql_ptr, qg_ptr, kq, uq, QN, QW, q_ordinal)
    q_hat = tl.load(ql_ptr + q_indices, mask=bmask, other=0.0).to(tl.float32)
    s = q_hat * al
    # Packed scale byte: SCALE_BIAS=1 for UE4M3 (excludes zero), 0 for E8M0.
    tl.store(
        ps_ptr + r * NB + offs_b, (q_indices + SCALE_BIAS).to(tl.uint8), mask=bmask
    )

    ar_t = tl.arange(0, TPB)
    idx = (offs_b[:, None] * TPB + ar_t[None, :]).to(tl.int32)
    lmask = bmask[:, None]
    raw = tl.load(th_ptr + r * K + idx, mask=lmask, other=0.0)
    v = raw.to(tl.float32) / s[:, None]
    u_t = tl.rand(seed, r * K + idx)
    theta_indices = cdl_sample(v, thl_ptr, thg_ptr, kt, u_t, TN, TW, t_ordinal)
    if TN == 15:
        code = tl.where(theta_indices < 7, 15 - theta_indices, theta_indices - 7)
        lo, hi = tl.split(tl.reshape(code, (BB, TPB // 2, 2)))
        packed = (lo | (hi << 4)).to(tl.uint8)
        pidx = (offs_b[:, None] * (TPB // 2) + tl.arange(0, TPB // 2)[None, :]).to(
            tl.int32
        )
        tl.store(pt_ptr + r * (K // 2) + pidx, packed, mask=lmask)
    else:
        packed = tl.where(
            theta_indices < 127, 254 - theta_indices, theta_indices - 127
        ).to(tl.uint8)
        tl.store(pt_ptr + r * K + idx, packed, mask=lmask)


@triton.autotune(
    configs=_ccdl_bwd_configs(),
    key=[
        "M_BUCKET",
        "NB_BUCKET",
        "TPB",
        "TN",
        "TW",
        "QN",
        "QW",
        "SCALE_BIAS",
        "NEED_DQ",
        "NEED_DAL",
    ],
    reset_to_zero=["part_ptr"],
    cache_results=True,
)
@triton.jit
def _ccdl_bwd(
    g_ptr,
    th_ptr,
    thl_ptr,
    thg_ptr,
    kt,
    t_ordinal,
    q_ptr,
    QS,
    ql_ptr,
    qg_ptr,
    kq,
    q_ordinal,
    ps_ptr,
    PSS,
    al_ptr,
    dth_ptr,
    dq_ptr,
    part_ptr,
    K,
    NB,
    GS,
    M_BUCKET: tl.constexpr,
    NB_BUCKET: tl.constexpr,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    TW: tl.constexpr,
    QN: tl.constexpr,
    QW: tl.constexpr,
    BB: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DAL: tl.constexpr,
):
    r = tl.program_id(0)
    gb = tl.program_id(1)
    al = tl.load(al_ptr)

    b0 = gb * BB
    offs_b = b0 + tl.arange(0, BB)
    bmask = offs_b < NB

    # The block scale is rebuilt from the stored scale byte (PSS == 0 means one
    # scale row is shared by every theta row).  Masked lanes use s = 1 so v
    # stays finite; their q_hat is 0 so the zero gradient cannot poison the
    # d(alpha) partial with 0 * inf NaNs.
    qi = tl.load(ps_ptr + r * PSS + offs_b, mask=bmask, other=0).to(tl.int32)
    if SCALE_BIAS != 0:
        qi = tl.maximum(qi - SCALE_BIAS, 0)
    q_hat = tl.load(ql_ptr + qi, mask=bmask, other=0.0).to(tl.float32)
    s = tl.where(bmask, q_hat * al, 1.0)
    q_hat = tl.where(bmask, q_hat, 0.0)

    ar_t = tl.arange(0, TPB)
    idx = (offs_b[:, None] * TPB + ar_t[None, :]).to(tl.int32)
    lmask = bmask[:, None]
    g = tl.load(g_ptr + r * GS + idx, mask=lmask, other=0.0).to(tl.float32)
    raw = tl.load(th_ptr + r * K + idx, mask=lmask, other=0.0)
    v = raw.to(tl.float32) / s[:, None]

    dth_coeff, ds_coeff = cdl_proxy_coeffs(v, thl_ptr, thg_ptr, kt, TN, TW, t_ordinal)
    dth = g * dth_coeff
    tl.store(dth_ptr + r * K + idx, dth.to(dth_ptr.dtype.element_ty), mask=lmask)

    ds = g * ds_coeff

    if NEED_DQ:
        qv = tl.load(q_ptr + r * QS + offs_b, mask=bmask, other=0.0).to(tl.float32)
        dq_coeff, _ = cdl_proxy_coeffs(qv, ql_ptr, qg_ptr, kq, QN, QW, q_ordinal)
        gq = al * tl.sum(tl.where(lmask, ds, 0.0), 1)
        tl.store(dq_ptr + r * NB + offs_b, gq * dq_coeff, mask=bmask)

    if NEED_DAL:
        dal = tl.sum(tl.sum(ds * q_hat[:, None], 1), 0)
        slot = (r * 17 + gb) & 255
        tl.atomic_add(part_ptr + slot, dal)


@triton.jit
def _ccdl_fwd_2d(
    th_ptr,
    thl_ptr,
    thg_ptr,
    kt,
    t_ordinal,
    q_ptr,
    QS,
    ql_ptr,
    qg_ptr,
    kq,
    q_ordinal,
    al_ptr,
    seed_ptr,
    pt_ptr,
    ps_ptr,
    M,
    H,
    K,
    NB_R,
    NB_C,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    TW: tl.constexpr,
    QN: tl.constexpr,
    QW: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
):
    tid = tl.program_id(0)
    tiles_per_m = NB_R * NB_C
    m_idx = (tid // tiles_per_m).to(tl.int64)
    rem = tid % tiles_per_m
    br = (rem // NB_C).to(tl.int64)
    bc = (rem % NB_C).to(tl.int64)

    al = tl.load(al_ptr)

    q_offs = m_idx * QS + br * NB_C + bc
    qv = tl.load(q_ptr + q_offs).to(tl.float32)
    seed = tl.load(seed_ptr).to(tl.int32)
    uq = tl.rand(seed, (M * H * K + q_offs).to(tl.int32))
    q_indices = cdl_sample(qv, ql_ptr, qg_ptr, kq, uq, QN, QW, q_ordinal)
    q_hat = tl.load(ql_ptr + q_indices).to(tl.float32)
    s = q_hat * al
    tl.store(ps_ptr + tid, (q_indices + SCALE_BIAS).to(tl.uint8))

    row_offs = m_idx * H + br * TPB + tl.arange(0, TPB)
    col_offs = bc * TPB + tl.arange(0, TPB)
    offs = row_offs[:, None] * K + col_offs[None, :]
    raw = tl.load(th_ptr + offs)
    v = raw.to(tl.float32) / s
    u_t = tl.rand(seed, offs.to(tl.int32))
    theta_indices = cdl_sample(v, thl_ptr, thg_ptr, kt, u_t, TN, TW, t_ordinal)
    if TN == 15:
        code = tl.where(theta_indices < 7, 15 - theta_indices, theta_indices - 7)
        lo, hi = tl.split(tl.reshape(code, (TPB, TPB // 2, 2)))
        packed = (lo | (hi << 4)).to(tl.uint8)
        pcol_offs = bc * (TPB // 2) + tl.arange(0, TPB // 2)
        tl.store(pt_ptr + row_offs[:, None] * (K // 2) + pcol_offs[None, :], packed)
    else:
        packed = tl.where(
            theta_indices < 127, 254 - theta_indices, theta_indices - 127
        ).to(tl.uint8)
        tl.store(pt_ptr + offs, packed)


@triton.jit
def _ccdl_bwd_2d(
    g_ptr,
    th_ptr,
    thl_ptr,
    thg_ptr,
    kt,
    t_ordinal,
    q_ptr,
    QS,
    ql_ptr,
    qg_ptr,
    kq,
    q_ordinal,
    ps_ptr,
    PSS,
    al_ptr,
    dth_ptr,
    dq_ptr,
    part_ptr,
    H,
    K,
    NB_R,
    NB_C,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    TW: tl.constexpr,
    QN: tl.constexpr,
    QW: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DAL: tl.constexpr,
):
    tid = tl.program_id(0)
    tiles_per_m = NB_R * NB_C
    m_idx = (tid // tiles_per_m).to(tl.int64)
    rem = tid % tiles_per_m
    br = (rem // NB_C).to(tl.int64)
    bc = (rem % NB_C).to(tl.int64)

    al = tl.load(al_ptr)

    qi = tl.load(ps_ptr + m_idx * PSS + br * NB_C + bc).to(tl.int32)
    if SCALE_BIAS != 0:
        qi = tl.maximum(qi - SCALE_BIAS, 0)
    q_hat = tl.load(ql_ptr + qi).to(tl.float32)
    s = q_hat * al

    row_offs = m_idx * H + br * TPB + tl.arange(0, TPB)
    col_offs = bc * TPB + tl.arange(0, TPB)
    offs = row_offs[:, None] * K + col_offs[None, :]
    g = tl.load(g_ptr + offs).to(tl.float32)
    raw = tl.load(th_ptr + offs)
    v = raw.to(tl.float32) / s

    dth_coeff, ds_coeff = cdl_proxy_coeffs(v, thl_ptr, thg_ptr, kt, TN, TW, t_ordinal)
    dth = g * dth_coeff
    tl.store(dth_ptr + offs, dth.to(dth_ptr.dtype.element_ty))

    ds = g * ds_coeff

    if NEED_DQ:
        qv = tl.load(q_ptr + m_idx * QS + br * NB_C + bc).to(tl.float32)
        dq_coeff, _ = cdl_proxy_coeffs(qv, ql_ptr, qg_ptr, kq, QN, QW, q_ordinal)
        gq = al * tl.sum(ds)
        tl.store(dq_ptr + tid, gq * dq_coeff)

    if NEED_DAL:
        tl.store(part_ptr + tid.to(tl.int64), tl.sum(ds * q_hat))
