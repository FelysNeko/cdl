import math

import torch

from cdl.core.formulae import cdl_window_width
from cdl.core.kernel.ecdl2.launch import launch_ecdl2_bwd, launch_ecdl2_fwd
from cdl.core.kernel.formats.spec import FormatId, format_num_levels, get_format


@torch.library.custom_op("cdl::ecdl2_quant_fwd", mutates_args=())
def ecdl2_quant_fwd(
    values: torch.Tensor,
    global_scale: torch.Tensor,
    format_id: int,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fmt = get_format(format_id, values.device)
    return launch_ecdl2_fwd(values, global_scale, fmt, scale_mode, block_2d)


@ecdl2_quant_fwd.register_fake
def _ecdl2_quant_fwd_fake(
    values,
    global_scale,
    format_id,
    scale_mode,
    block_2d,
):
    is_fp4 = format_id in (FormatId.NVFP4, FormatId.MXFP4)
    packed_dtype = torch.uint8 if is_fp4 else torch.float8_e4m3fn
    if block_2d:
        lead = values.shape[:-4]
        nb_r, tpb, nb_c, _ = values.shape[-4:]
        packed_cols = tpb // 2 if is_fp4 else tpb
        return (
            values.new_empty((*lead, nb_r, tpb, nb_c, packed_cols), dtype=packed_dtype),
            values.new_empty((*lead, nb_r, 1, nb_c, 1), dtype=torch.uint8),
            values.new_empty((), dtype=torch.float32),
        )
    lead = values.shape[:-2]
    nb, tpb = values.shape[-2:]
    packed_cols = tpb // 2 if is_fp4 else tpb
    return (
        values.new_empty((*lead, nb, packed_cols), dtype=packed_dtype),
        values.new_empty((*lead, nb, 1), dtype=torch.uint8),
        values.new_empty((), dtype=torch.float32),
    )


@torch.library.custom_op("cdl::ecdl2_quant_bwd", mutates_args=())
def ecdl2_quant_bwd(
    grad_proxy: torch.Tensor,
    values: torch.Tensor,
    softness_factor: float,
    width: int,
    packed_scale: torch.Tensor,
    global_scale: torch.Tensor,
    format_id: int,
    need_dval: bool,
    need_dgs: bool,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    fmt = get_format(format_id, values.device)
    return launch_ecdl2_bwd(
        grad_proxy,
        values,
        softness_factor,
        width,
        packed_scale,
        global_scale,
        fmt,
        need_dval,
        need_dgs,
        block_2d,
    )


@ecdl2_quant_bwd.register_fake
def _ecdl2_quant_bwd_fake(
    grad_proxy,
    values,
    softness_factor,
    width,
    packed_scale,
    global_scale,
    format_id,
    need_dval,
    need_dgs,
    block_2d,
):
    if not need_dval:
        d_values = values.new_empty((0,), dtype=values.dtype)
    elif block_2d:
        m = math.prod(values.shape[:-4])
        nb_r, tpb, nb_c, _ = values.shape[-4:]
        d_values = values.new_empty((m, nb_r * tpb, nb_c * tpb), dtype=values.dtype)
    else:
        m = math.prod(values.shape[:-2])
        nb, tpb = values.shape[-2:]
        d_values = values.new_empty((m, nb * tpb), dtype=values.dtype)
    return d_values, values.new_empty((), dtype=torch.float32)


class Ecdl2QuantFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        values: torch.Tensor,
        global_scale: torch.Tensor | None,
        softness_factor: float,
        format_id: int,
        scale_mode: str,
        block_2d: bool,
    ):
        tn, _ = format_num_levels(format_id)
        width = cdl_window_width(softness_factor, tn)
        gscale_arg = (
            global_scale
            if global_scale is not None
            else values.new_ones((), dtype=torch.float32)
        )
        packed_values, packed_scale, global_scale_eff = ecdl2_quant_fwd(
            values,
            gscale_arg,
            format_id,
            scale_mode,
            block_2d,
        )
        ctx.save_for_backward(values, packed_scale, global_scale_eff)
        ctx.softness_factor = softness_factor
        ctx.width = width
        ctx.format_id = format_id
        ctx.scale_mode = scale_mode
        ctx.block_2d = block_2d
        carrier = values.new_zeros(()).expand(values.shape)
        ctx.mark_non_differentiable(global_scale_eff)
        return packed_values, packed_scale, carrier, global_scale_eff

    @staticmethod
    def backward(ctx, g_packed_values, g_packed_scale, g_proxy, g_global_scale):
        values, packed_scale, global_scale_eff = ctx.saved_tensors
        need_dval = ctx.needs_input_grad[0]
        need_dgs = (
            ctx.scale_mode == "nvidia-given-global-scale" and ctx.needs_input_grad[1]
        )
        d_values, d_gscale = ecdl2_quant_bwd(
            g_proxy.contiguous(),
            values,
            ctx.softness_factor,
            ctx.width,
            packed_scale,
            global_scale_eff,
            ctx.format_id,
            need_dval,
            need_dgs,
            ctx.block_2d,
        )
        return (
            d_values.reshape(values.shape) if need_dval else None,
            d_gscale if need_dgs else None,
            None,
            None,
            None,
            None,
        )


def ecdl2_quant(
    values: torch.Tensor,
    global_scale: torch.Tensor | None,
    softness_factor: float,
    format_id: int,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if global_scale is not None:
        g_scale = (
            global_scale.float().clamp_min(torch.finfo(torch.float32).tiny).reshape(())
        )
    else:
        g_scale = None
    return Ecdl2QuantFn.apply(
        values,
        g_scale,
        float(softness_factor),
        int(format_id),
        scale_mode,
        block_2d,
    )
