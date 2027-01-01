import torch
import triton

from cdl.core.kernel.ecdl2.launch import launch_ecdl2_fwd
from cdl.core.kernel.formats.spec import FormatSpec
from cdl.core.kernel.layout import flatten_theta, flatten_theta_2d
from cdl.core.kernel.quest.kernel import _quest_bwd, _quest_bwd_2d


def _1d_buckets(m: int, nb: int) -> tuple[int, int]:
    return (0 if m <= 512 else (1 if m <= 2048 else 2)), (
        0 if nb <= 1 else (1 if nb <= 4 else 2)
    )


def launch_quest_fwd(
    values: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return launch_ecdl2_fwd(values, global_scale, fmt, scale_mode, block_2d)


def _launch_quest_bwd_2d(
    grad_proxy: torch.Tensor,
    values: torch.Tensor,
    threshold: float,
    packed_scale: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
) -> torch.Tensor:
    flat, _lead, m, nb_r, nb_c, tpb = flatten_theta_2d(values)
    h = nb_r * tpb
    k = nb_c * tpb
    grad = grad_proxy.reshape(m, h, k).contiguous()
    ps_flat = packed_scale.reshape(m, nb_r, nb_c).contiguous()

    d_values = values.new_empty((m, h, k), dtype=values.dtype)
    ntiles = m * nb_r * nb_c
    if ntiles > 0:
        _quest_bwd_2d[(ntiles,)](
            grad,
            flat,
            ps_flat,
            fmt.q_level,
            fmt.theta_level,
            global_scale,
            d_values,
            h,
            k,
            nb_r,
            nb_c,
            fmt.theta_ordinal,
            TPB=tpb,
            TN=fmt.tn,
            SCALE_BIAS=fmt.scale_bias,
            THRESHOLD=float(threshold),
            num_warps=4,
        )
    return d_values


def launch_quest_bwd(
    grad_proxy: torch.Tensor,
    values: torch.Tensor,
    threshold: float,
    packed_scale: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
    block_2d: bool,
) -> torch.Tensor:
    if block_2d:
        return _launch_quest_bwd_2d(
            grad_proxy, values, threshold, packed_scale, global_scale, fmt
        )

    flat, _lead, m, nb, tpb = flatten_theta(values)
    k = nb * tpb
    grad = grad_proxy.reshape(m, k).contiguous()
    ps_flat = packed_scale.reshape(m, nb).contiguous()

    d_values = values.new_empty((m, k), dtype=values.dtype)
    if m > 0 and nb > 0:
        rows_bucket, nb_bucket = _1d_buckets(m, nb)
        _quest_bwd[
            lambda meta: (triton.cdiv(m, meta["BM"]), triton.cdiv(nb, meta["BB"]))
        ](
            grad,
            flat,
            ps_flat,
            fmt.q_level,
            fmt.theta_level,
            global_scale,
            d_values,
            m,
            k,
            nb,
            k,
            fmt.theta_ordinal,
            TPB=tpb,
            TN=fmt.tn,
            ROWS_BUCKET=rows_bucket,
            NB_BUCKET=nb_bucket,
            SCALE_BIAS=fmt.scale_bias,
            THRESHOLD=float(threshold),
        )
    return d_values
