import torch
import triton

from cdl.core.kernel.ecdl2.kernel import (
    _ecdl2_absmax,
    _ecdl2_absmax_2d,
    _ecdl2_bwd,
    _ecdl2_bwd_2d,
    _ecdl2_fwd,
    _ecdl2_fwd_2d,
)
from cdl.core.kernel.formats.spec import FormatSpec
from cdl.core.kernel.layout import flatten_theta, flatten_theta_2d


def _scale_mode_id(scale_mode: str) -> int:
    if scale_mode == "nvidia":
        return 0
    if scale_mode == "ocp":
        return 1
    if scale_mode == "nvidia-given-global-scale":
        return 2
    raise ValueError(f"unknown scale mode {scale_mode!r}")


def _1d_buckets(m: int, nb: int) -> tuple[int, int]:
    return (0 if m <= 512 else (1 if m <= 2048 else 2)), (
        0 if nb <= 1 else (1 if nb <= 4 else 2)
    )


def _prepare_global_scale(
    flat: torch.Tensor,
    block_absmax: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
    mode: int,
    h: int,
    k: int,
    nb_r: int,
    nb_c: int,
    tpb: int,
    ntiles: int,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    if mode == 0:
        global_absmax_u32 = torch.full(
            (), 0x00800000, dtype=torch.uint32, device=flat.device
        )
        if ntiles > 0:
            _ecdl2_absmax_2d[(ntiles,)](
                flat,
                block_absmax,
                global_absmax_u32,
                h,
                k,
                nb_r,
                nb_c,
                TPB=tpb,
                num_warps=1,
            )
        global_absmax = global_absmax_u32.view(torch.float32)
        return global_absmax, block_absmax, fmt.q_max, global_absmax / fmt.f_max
    if mode == 1:
        return flat, flat, 0.0, flat.new_ones((), dtype=torch.float32)
    g_scale = global_scale.detach().float().clamp_min(torch.finfo(torch.float32).tiny)
    return flat, flat, fmt.q_max, g_scale.reshape(()).clone()


def _launch_ecdl2_fwd_2d(
    values: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
    scale_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat, lead, m, nb_r, nb_c, tpb = flatten_theta_2d(values)
    h = nb_r * tpb
    k = nb_c * tpb
    ntiles = m * nb_r * nb_c
    mode = _scale_mode_id(scale_mode)

    block_absmax = (
        torch.empty((m, nb_r, nb_c), dtype=torch.float32, device=values.device)
        if mode == 0
        else flat
    )
    global_absmax, block_absmax, scale_max, global_scale_out = _prepare_global_scale(
        flat,
        block_absmax,
        global_scale,
        fmt,
        mode,
        h,
        k,
        nb_r,
        nb_c,
        tpb,
        ntiles,
    )

    is_fp4 = fmt.tn <= 16
    packed_cols = tpb // 2 if is_fp4 else tpb
    packed_values = torch.empty(
        (m, h, nb_c * packed_cols), dtype=torch.uint8, device=values.device
    )
    packed_scale = torch.empty((m, nb_r, nb_c), dtype=torch.uint8, device=values.device)
    if ntiles > 0:
        _ecdl2_fwd_2d[(ntiles,)](
            flat,
            block_absmax,
            global_absmax,
            scale_max,
            fmt.f_max,
            fmt.q_level,
            global_scale_out,
            packed_values,
            packed_scale,
            h,
            k,
            nb_r,
            nb_c,
            fmt.q_ordinal,
            fmt.theta_ordinal,
            TPB=tpb,
            TN=fmt.tn,
            QN=fmt.qn,
            MODE=mode,
            EMAX=fmt.theta_emax,
            SCALE_BIAS=fmt.scale_bias,
            num_warps=4,
        )

    packed_values = packed_values.reshape(*lead, nb_r, tpb, nb_c, packed_cols)
    if not is_fp4:
        packed_values = packed_values.view(torch.float8_e4m3fn)
    packed_scale = packed_scale.reshape(*lead, nb_r, 1, nb_c, 1)
    return packed_values, packed_scale, global_scale_out


def launch_ecdl2_fwd(
    values: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if block_2d:
        return _launch_ecdl2_fwd_2d(values, global_scale, fmt, scale_mode)

    flat, lead, m, nb, tpb = flatten_theta(values)
    k = nb * tpb
    mode = _scale_mode_id(scale_mode)

    if mode == 0:
        block_absmax = torch.empty((m, nb), dtype=torch.float32, device=values.device)
        global_absmax_u32 = torch.full(
            (), 0x00800000, dtype=torch.uint32, device=values.device
        )
        if m > 0 and nb > 0:
            bm_abs = 16 if tpb == 16 else 8
            bb_abs = 1 if nb <= 1 else (2 if nb == 2 else 4)
            _ecdl2_absmax[(triton.cdiv(m, bm_abs), triton.cdiv(nb, bb_abs))](
                flat,
                block_absmax,
                global_absmax_u32,
                m,
                k,
                nb,
                TPB=tpb,
                BM=bm_abs,
                BB=bb_abs,
                num_warps=4,
            )
        global_absmax = global_absmax_u32.view(torch.float32)
        scale_max = fmt.q_max
        global_scale_out = global_absmax / fmt.f_max
    elif mode == 1:
        block_absmax = flat
        global_absmax = flat
        scale_max = 0.0
        global_scale_out = values.new_ones((), dtype=torch.float32)
    else:
        block_absmax = flat
        global_absmax = flat
        scale_max = fmt.q_max
        global_scale_out = (
            global_scale.detach()
            .float()
            .clamp_min(torch.finfo(torch.float32).tiny)
            .reshape(())
            .clone()
        )

    is_fp4 = fmt.tn <= 16
    packed_cols = tpb // 2 if is_fp4 else tpb
    packed_values = torch.empty(
        (m, nb * packed_cols), dtype=torch.uint8, device=values.device
    )
    packed_scale = torch.empty((m, nb), dtype=torch.uint8, device=values.device)
    if m > 0 and nb > 0:
        rows_bucket, nb_bucket = _1d_buckets(m, nb)
        _ecdl2_fwd[
            lambda meta: (triton.cdiv(m, meta["BM"]), triton.cdiv(nb, meta["BB"]))
        ](
            flat,
            block_absmax,
            global_absmax,
            scale_max,
            fmt.f_max,
            fmt.q_level,
            global_scale_out,
            packed_values,
            packed_scale,
            m,
            k,
            nb,
            fmt.q_ordinal,
            fmt.theta_ordinal,
            TPB=tpb,
            TN=fmt.tn,
            QN=fmt.qn,
            ROWS_BUCKET=rows_bucket,
            NB_BUCKET=nb_bucket,
            MODE=mode,
            EMAX=fmt.theta_emax,
            SCALE_BIAS=fmt.scale_bias,
        )

    packed_values = packed_values.reshape(*lead, nb, packed_cols)
    if not is_fp4:
        packed_values = packed_values.view(torch.float8_e4m3fn)
    packed_scale = packed_scale.reshape(*lead, nb, 1)
    return packed_values, packed_scale, global_scale_out


def _launch_ecdl2_bwd_2d(
    grad_proxy: torch.Tensor,
    values: torch.Tensor,
    softness_factor: float,
    width: int,
    packed_scale: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
    need_dval: bool,
    need_dgs: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat, _lead, m, nb_r, nb_c, tpb = flatten_theta_2d(values)
    h = nb_r * tpb
    k = nb_c * tpb
    grad = grad_proxy.reshape(m, h, k).contiguous()
    ps_flat = packed_scale.reshape(m, nb_r, nb_c).contiguous()

    d_values = (
        values.new_empty((m, h, k), dtype=values.dtype)
        if need_dval
        else values.new_empty((0,), dtype=values.dtype)
    )
    ntiles = m * nb_r * nb_c
    d_gscale_parts = (
        torch.empty((ntiles,), dtype=torch.float32, device=values.device)
        if need_dgs
        else torch.empty(1, dtype=torch.float32, device=values.device)
    )
    if ntiles > 0 and (need_dval or need_dgs):
        _ecdl2_bwd_2d[(ntiles,)](
            grad,
            flat,
            ps_flat,
            fmt.q_level,
            fmt.theta_level,
            fmt.theta_gap,
            softness_factor,
            global_scale,
            d_values if need_dval else flat,
            d_gscale_parts,
            h,
            k,
            nb_r,
            nb_c,
            fmt.theta_ordinal,
            WIDTH=width,
            TPB=tpb,
            TN=fmt.tn,
            SCALE_BIAS=fmt.scale_bias,
            NEED_DVAL=need_dval,
            NEED_DGS=need_dgs,
            num_warps=4,
        )
    d_gscale = (
        d_gscale_parts.sum() if need_dgs else values.new_empty((), dtype=torch.float32)
    )
    return d_values, d_gscale


def launch_ecdl2_bwd(
    grad_proxy: torch.Tensor,
    values: torch.Tensor,
    softness_factor: float,
    width: int,
    packed_scale: torch.Tensor,
    global_scale: torch.Tensor,
    fmt: FormatSpec,
    need_dval: bool,
    need_dgs: bool,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if block_2d:
        return _launch_ecdl2_bwd_2d(
            grad_proxy,
            values,
            softness_factor,
            width,
            packed_scale,
            global_scale,
            fmt,
            need_dval,
            need_dgs,
        )

    flat, _lead, m, nb, tpb = flatten_theta(values)
    k = nb * tpb
    grad = grad_proxy.reshape(m, k)
    ps_flat = packed_scale.reshape(m, nb)

    d_values = (
        values.new_empty((m, k), dtype=values.dtype)
        if need_dval
        else values.new_empty((0,), dtype=values.dtype)
    )
    d_gscale_parts = (
        torch.zeros((256,), dtype=torch.float32, device=values.device)
        if need_dgs
        else torch.empty(1, dtype=torch.float32, device=values.device)
    )
    if m > 0 and nb > 0 and (need_dval or need_dgs):
        rows_bucket, nb_bucket = _1d_buckets(m, nb)
        _ecdl2_bwd[
            lambda meta: (triton.cdiv(m, meta["BM"]), triton.cdiv(nb, meta["BB"]))
        ](
            grad,
            flat,
            ps_flat,
            fmt.q_level,
            fmt.theta_level,
            fmt.theta_gap,
            softness_factor,
            global_scale,
            d_values if need_dval else flat,
            d_gscale_parts,
            m,
            k,
            nb,
            k,
            fmt.theta_ordinal,
            WIDTH=width,
            TPB=tpb,
            TN=fmt.tn,
            ROWS_BUCKET=rows_bucket,
            NB_BUCKET=nb_bucket,
            SCALE_BIAS=fmt.scale_bias,
            NEED_DVAL=need_dval,
            NEED_DGS=need_dgs,
        )
    d_gscale = (
        d_gscale_parts.sum() if need_dgs else values.new_empty((), dtype=torch.float32)
    )
    return d_values, d_gscale
