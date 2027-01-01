import triton
import triton.language as tl

FP32_TINY = tl.constexpr(1.1754943508222875e-38)


@triton.jit
def _quest_absmax(
    values_ptr,
    block_absmax_ptr,
    global_absmax_u32_ptr,
    ROWS,
    K,
    NB,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    BB: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    rows = pid_r * BM + tl.arange(0, BM)
    blocks = pid_b * BB + tl.arange(0, BB)
    rmask = rows < ROWS
    bmask = blocks < NB
    rbmask = rmask[:, None] & bmask[None, :]
    cols = blocks[:, None] * TPB + tl.arange(0, TPB)[None, :]
    offs = rows[:, None, None].to(tl.int64) * K + cols[None, :, :]
    raw = tl.load(values_ptr + offs, mask=rbmask[:, :, None], other=0.0)
    block_absmax = tl.max(tl.abs(raw.to(tl.float32)), axis=2)
    tl.store(
        block_absmax_ptr + rows[:, None].to(tl.int64) * NB + blocks[None, :],
        block_absmax,
        mask=rbmask,
    )
    tl.atomic_max(
        global_absmax_u32_ptr, tl.cast(tl.max(block_absmax), tl.uint32, bitcast=True)
    )


@triton.jit
def _quest_scale(
    block_absmax,
    global_absmax_ptr,
    scale_max,
    f_max,
    scale_level_ptr,
    global_scale_ptr,
    scale_ordinal,
    bmask,
    QN: tl.constexpr,
    MODE: tl.constexpr,
    EMAX: tl.constexpr,
):
    g_scale = tl.load(global_scale_ptr).to(tl.float32)
    if MODE == 1:
        # OCP MX scales: byte = floor(log2(block_absmax)) - emax + 127.
        # Load block_scale from the level table so byte 0 (2**-127) is not
        # flushed to zero by tl.exp2.
        clamped = tl.maximum(block_absmax, FP32_TINY)
        bits = tl.cast(clamped, tl.uint32, bitcast=True)
        floor_log2 = (bits >> 23).to(tl.int32) - 127
        scale_idx = tl.minimum(tl.maximum(floor_log2 - EMAX + 127, 0), 254)
        block_scale = tl.load(scale_level_ptr + scale_idx, mask=bmask, other=0.0).to(
            tl.float32
        )
        return scale_idx, block_scale * g_scale
    if MODE == 0:
        global_absmax = tl.maximum(tl.load(global_absmax_ptr).to(tl.float32), FP32_TINY)
        block_scale_val = tl.div_rn(block_absmax * scale_max, global_absmax)
    else:
        g_scale = tl.maximum(g_scale, FP32_TINY)
        block_scale_val = tl.div_rn(block_absmax * scale_max, g_scale * f_max)
    scale_idx = scale_ordinal(block_scale_val, QN)
    block_scale = tl.load(scale_level_ptr + scale_idx, mask=bmask, other=0.0).to(
        tl.float32
    )
    return scale_idx, block_scale * g_scale


def _quest_fwd_configs() -> list[triton.Config]:
    return [
        triton.Config({"BM": 2, "BB": 1}, num_warps=2),
        triton.Config({"BM": 4, "BB": 1}, num_warps=2),
        triton.Config({"BM": 4, "BB": 2}, num_warps=4),
        triton.Config({"BM": 8, "BB": 1}, num_warps=2),
        triton.Config({"BM": 8, "BB": 2}, num_warps=4, num_stages=2),
        triton.Config({"BM": 8, "BB": 2}, num_warps=4, num_stages=3),
        triton.Config({"BM": 8, "BB": 4}, num_warps=4),
        triton.Config({"BM": 16, "BB": 2}, num_warps=4),
        triton.Config({"BM": 16, "BB": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 16, "BB": 4}, num_warps=4, num_stages=3),
        triton.Config({"BM": 16, "BB": 4}, num_warps=8),
        triton.Config({"BM": 16, "BB": 8}, num_warps=4, num_stages=2),
        triton.Config({"BM": 32, "BB": 4}, num_warps=8, num_stages=2),
        triton.Config({"BM": 32, "BB": 8}, num_warps=8, num_stages=2),
    ]


def _quest_bwd_configs() -> list[triton.Config]:
    return [
        triton.Config({"BM": 2, "BB": 1}, num_warps=2),
        triton.Config({"BM": 2, "BB": 2}, num_warps=2),
        triton.Config({"BM": 4, "BB": 1}, num_warps=2),
        triton.Config({"BM": 4, "BB": 2}, num_warps=2),
        triton.Config({"BM": 4, "BB": 4}, num_warps=2, num_stages=2),
        triton.Config({"BM": 4, "BB": 4}, num_warps=2, num_stages=3),
        triton.Config({"BM": 4, "BB": 4}, num_warps=4),
        triton.Config({"BM": 8, "BB": 2}, num_warps=4),
        triton.Config({"BM": 8, "BB": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 16, "BB": 2}, num_warps=4),
        triton.Config({"BM": 16, "BB": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 16, "BB": 4}, num_warps=8, num_stages=2),
        triton.Config({"BM": 32, "BB": 4}, num_warps=8, num_stages=2),
    ]


@triton.autotune(
    configs=_quest_fwd_configs(),
    key=[
        "ROWS_BUCKET",
        "NB_BUCKET",
        "TPB",
        "TN",
        "QN",
        "MODE",
        "EMAX",
        "SCALE_BIAS",
    ],
    cache_results=True,
)
@triton.jit
def _quest_fwd(
    values_ptr,
    block_absmax_ptr,
    global_absmax_ptr,
    scale_max,
    f_max,
    scale_level_ptr,
    global_scale_ptr,
    packed_values_ptr,
    packed_scale_ptr,
    ROWS,
    K,
    NB,
    scale_ordinal,
    value_ordinal,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    QN: tl.constexpr,
    ROWS_BUCKET: tl.constexpr,
    NB_BUCKET: tl.constexpr,
    BM: tl.constexpr,
    BB: tl.constexpr,
    MODE: tl.constexpr,
    EMAX: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    rows = pid_r * BM + tl.arange(0, BM)
    blocks = pid_b * BB + tl.arange(0, BB)
    rmask = rows < ROWS
    bmask = blocks < NB
    rbmask = rmask[:, None] & bmask[None, :]
    cols = blocks[:, None] * TPB + tl.arange(0, TPB)[None, :]
    offs = rows[:, None, None].to(tl.int64) * K + cols[None, :, :]
    lmask = rbmask[:, :, None]
    raw = tl.load(values_ptr + offs, mask=lmask, other=0.0)

    if MODE == 0:
        block_absmax = tl.load(
            block_absmax_ptr + rows[:, None].to(tl.int64) * NB + blocks[None, :],
            mask=rbmask,
            other=0.0,
        ).to(tl.float32)
    else:
        block_absmax = tl.max(tl.abs(raw.to(tl.float32)), axis=2)

    scale_idx, scale = _quest_scale(
        block_absmax,
        global_absmax_ptr,
        scale_max,
        f_max,
        scale_level_ptr,
        global_scale_ptr,
        scale_ordinal,
        rbmask,
        QN,
        MODE,
        EMAX,
    )
    tl.store(
        packed_scale_ptr + rows[:, None].to(tl.int64) * NB + blocks[None, :],
        (scale_idx + SCALE_BIAS).to(tl.uint8),
        mask=rbmask,
    )

    normalized = tl.div_rn(raw.to(tl.float32), scale[:, :, None])
    value_idx = value_ordinal(normalized, TN)
    if TN == 15:
        code = tl.where(value_idx < 7, 15 - value_idx, value_idx - 7)
        lo, hi = tl.split(tl.reshape(code, (BM, BB, TPB // 2, 2)))
        packed = (lo | (hi << 4)).to(tl.uint8)
        pcols = blocks[:, None] * (TPB // 2) + tl.arange(0, TPB // 2)[None, :]
        poffs = rows[:, None, None].to(tl.int64) * (K // 2) + pcols[None, :, :]
        tl.store(packed_values_ptr + poffs, packed, mask=lmask)
    else:
        packed = tl.where(value_idx < 127, 254 - value_idx, value_idx - 127).to(
            tl.uint8
        )
        tl.store(packed_values_ptr + offs, packed, mask=lmask)


@triton.autotune(
    configs=_quest_bwd_configs(),
    key=[
        "ROWS_BUCKET",
        "NB_BUCKET",
        "TPB",
        "TN",
        "SCALE_BIAS",
        "THRESHOLD",
    ],
    cache_results=True,
)
@triton.jit
def _quest_bwd(
    grad_proxy_ptr,
    values_ptr,
    packed_scale_ptr,
    scale_level_ptr,
    value_level_ptr,
    global_scale_ptr,
    d_values_ptr,
    ROWS,
    K,
    NB,
    GRAD_STRIDE,
    value_ordinal,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    ROWS_BUCKET: tl.constexpr,
    NB_BUCKET: tl.constexpr,
    BM: tl.constexpr,
    BB: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
    THRESHOLD: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    g_scale = tl.load(global_scale_ptr).to(tl.float32)

    rows = pid_r * BM + tl.arange(0, BM)
    blocks = pid_b * BB + tl.arange(0, BB)
    rmask = rows < ROWS
    bmask = blocks < NB
    rbmask = rmask[:, None] & bmask[None, :]

    scale_idx = tl.load(
        packed_scale_ptr + rows[:, None].to(tl.int64) * NB + blocks[None, :],
        mask=rbmask,
        other=0,
    ).to(tl.int32)
    if SCALE_BIAS != 0:
        scale_idx = tl.maximum(scale_idx - SCALE_BIAS, 0)
    block_scale = tl.load(scale_level_ptr + scale_idx, mask=rbmask, other=0.0).to(
        tl.float32
    )
    # Masked lanes use scale = 1 so normalized stays finite.
    scale = tl.where(rbmask, tl.maximum(block_scale * g_scale, FP32_TINY), 1.0)

    cols = blocks[:, None] * TPB + tl.arange(0, TPB)[None, :]
    offs = rows[:, None, None].to(tl.int64) * K + cols[None, :, :]
    goffs = rows[:, None, None].to(tl.int64) * GRAD_STRIDE + cols[None, :, :]
    lmask = rbmask[:, :, None]
    grad = tl.load(grad_proxy_ptr + goffs, mask=lmask, other=0.0).to(tl.float32)
    raw = tl.load(values_ptr + offs, mask=lmask, other=0.0)
    normalized = raw.to(tl.float32) / scale[:, :, None]
    value_idx = value_ordinal(normalized, TN)
    quantized = tl.load(value_level_ptr + value_idx).to(tl.float32)
    trust = tl.abs(normalized - quantized) <= THRESHOLD
    d_values = tl.where(trust, grad, 0.0)
    tl.store(
        d_values_ptr + offs,
        d_values.to(d_values_ptr.dtype.element_ty),
        mask=lmask,
    )


@triton.jit
def _quest_absmax_2d(
    values_ptr,
    block_absmax_ptr,
    global_absmax_u32_ptr,
    H,
    K,
    NB_R,
    NB_C,
    TPB: tl.constexpr,
):
    tid = tl.program_id(0)
    tiles_per_m = NB_R * NB_C
    m_idx = (tid // tiles_per_m).to(tl.int64)
    rem = tid % tiles_per_m
    br = (rem // NB_C).to(tl.int64)
    bc = (rem % NB_C).to(tl.int64)

    row_offs = m_idx * H + br * TPB + tl.arange(0, TPB)
    col_offs = bc * TPB + tl.arange(0, TPB)
    raw = tl.load(values_ptr + row_offs[:, None] * K + col_offs[None, :])
    block_absmax = tl.max(tl.abs(raw.to(tl.float32)))
    tl.store(block_absmax_ptr + tid, block_absmax)
    tl.atomic_max(global_absmax_u32_ptr, tl.cast(block_absmax, tl.uint32, bitcast=True))


@triton.jit
def _quest_fwd_2d(
    values_ptr,
    block_absmax_ptr,
    global_absmax_ptr,
    scale_max,
    f_max,
    scale_level_ptr,
    global_scale_ptr,
    packed_values_ptr,
    packed_scale_ptr,
    H,
    K,
    NB_R,
    NB_C,
    scale_ordinal,
    value_ordinal,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    QN: tl.constexpr,
    MODE: tl.constexpr,
    EMAX: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
):
    tid = tl.program_id(0)
    tiles_per_m = NB_R * NB_C
    m_idx = (tid // tiles_per_m).to(tl.int64)
    rem = tid % tiles_per_m
    br = (rem // NB_C).to(tl.int64)
    bc = (rem % NB_C).to(tl.int64)

    g_scale = tl.load(global_scale_ptr).to(tl.float32)

    row_offs = m_idx * H + br * TPB + tl.arange(0, TPB)
    col_offs = bc * TPB + tl.arange(0, TPB)
    offs = row_offs[:, None] * K + col_offs[None, :]
    raw = tl.load(values_ptr + offs)

    if MODE == 1:
        block_absmax = tl.max(tl.abs(raw.to(tl.float32)))
        clamped = tl.maximum(block_absmax, FP32_TINY)
        bits = tl.cast(clamped, tl.uint32, bitcast=True)
        floor_log2 = (bits >> 23).to(tl.int32) - 127
        scale_idx = tl.minimum(tl.maximum(floor_log2 - EMAX + 127, 0), 254)
        block_scale = tl.load(scale_level_ptr + scale_idx).to(tl.float32)
        scale = block_scale * g_scale
    elif MODE == 0:
        block_absmax = tl.load(block_absmax_ptr + tid).to(tl.float32)
        global_absmax = tl.maximum(tl.load(global_absmax_ptr).to(tl.float32), FP32_TINY)
        block_scale_val = tl.div_rn(block_absmax * scale_max, global_absmax)
        scale_idx = scale_ordinal(block_scale_val, QN)
        block_scale = tl.load(scale_level_ptr + scale_idx).to(tl.float32)
        scale = block_scale * g_scale
    else:
        block_absmax = tl.max(tl.abs(raw.to(tl.float32)))
        g_scale = tl.maximum(g_scale, FP32_TINY)
        block_scale_val = tl.div_rn(block_absmax * scale_max, g_scale * f_max)
        scale_idx = scale_ordinal(block_scale_val, QN)
        block_scale = tl.load(scale_level_ptr + scale_idx).to(tl.float32)
        scale = block_scale * g_scale

    tl.store(packed_scale_ptr + tid, (scale_idx + SCALE_BIAS).to(tl.uint8))

    normalized = tl.div_rn(raw.to(tl.float32), scale)
    value_idx = value_ordinal(normalized, TN)
    if TN == 15:
        code = tl.where(value_idx < 7, 15 - value_idx, value_idx - 7)
        lo, hi = tl.split(tl.reshape(code, (TPB, TPB // 2, 2)))
        packed = (lo | (hi << 4)).to(tl.uint8)
        pcol_offs = bc * (TPB // 2) + tl.arange(0, TPB // 2)
        tl.store(
            packed_values_ptr + row_offs[:, None] * (K // 2) + pcol_offs[None, :],
            packed,
        )
    else:
        packed = tl.where(value_idx < 127, 254 - value_idx, value_idx - 127).to(
            tl.uint8
        )
        tl.store(packed_values_ptr + offs, packed)


@triton.jit
def _quest_bwd_2d(
    grad_proxy_ptr,
    values_ptr,
    packed_scale_ptr,
    scale_level_ptr,
    value_level_ptr,
    global_scale_ptr,
    d_values_ptr,
    H,
    K,
    NB_R,
    NB_C,
    value_ordinal,
    TPB: tl.constexpr,
    TN: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
    THRESHOLD: tl.constexpr,
):
    tid = tl.program_id(0)
    tiles_per_m = NB_R * NB_C
    m_idx = (tid // tiles_per_m).to(tl.int64)
    rem = tid % tiles_per_m
    br = (rem // NB_C).to(tl.int64)
    bc = (rem % NB_C).to(tl.int64)

    g_scale = tl.load(global_scale_ptr).to(tl.float32)
    scale_idx = tl.load(packed_scale_ptr + tid).to(tl.int32)
    if SCALE_BIAS != 0:
        scale_idx = tl.maximum(scale_idx - SCALE_BIAS, 0)
    block_scale = tl.load(scale_level_ptr + scale_idx).to(tl.float32)
    scale = tl.maximum(block_scale * g_scale, FP32_TINY)

    row_offs = m_idx * H + br * TPB + tl.arange(0, TPB)
    col_offs = bc * TPB + tl.arange(0, TPB)
    offs = row_offs[:, None] * K + col_offs[None, :]
    grad = tl.load(grad_proxy_ptr + offs).to(tl.float32)
    raw = tl.load(values_ptr + offs)
    normalized = raw.to(tl.float32) / scale
    value_idx = value_ordinal(normalized, TN)
    quantized = tl.load(value_level_ptr + value_idx).to(tl.float32)
    trust = tl.abs(normalized - quantized) <= THRESHOLD
    d_values = tl.where(trust, grad, 0.0)
    tl.store(d_values_ptr + offs, d_values.to(d_values_ptr.dtype.element_ty))
