import triton
import triton.language as tl

FP32_TINY = tl.constexpr(1.1754943508222875e-38)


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
