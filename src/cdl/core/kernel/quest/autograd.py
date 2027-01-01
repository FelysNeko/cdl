import math

import torch

from cdl.core.kernel.formats.spec import FormatId, get_format
from cdl.core.kernel.quest.launch import launch_quest_bwd, launch_quest_fwd


@torch.library.custom_op("cdl::quest_quant_fwd", mutates_args=())
def quest_quant_fwd(
    values: torch.Tensor,
    global_scale: torch.Tensor,
    format_id: int,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fmt = get_format(format_id, values.device)
    return launch_quest_fwd(values, global_scale, fmt, scale_mode, block_2d)


@quest_quant_fwd.register_fake
def _quest_quant_fwd_fake(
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


@torch.library.custom_op("cdl::quest_quant_bwd", mutates_args=())
def quest_quant_bwd(
    grad_proxy: torch.Tensor,
    values: torch.Tensor,
    threshold: float,
    packed_scale: torch.Tensor,
    global_scale: torch.Tensor,
    format_id: int,
    block_2d: bool,
) -> torch.Tensor:
    fmt = get_format(format_id, values.device)
    return launch_quest_bwd(
        grad_proxy, values, threshold, packed_scale, global_scale, fmt, block_2d
    )


@quest_quant_bwd.register_fake
def _quest_quant_bwd_fake(
    grad_proxy,
    values,
    threshold,
    packed_scale,
    global_scale,
    format_id,
    block_2d,
):
    if block_2d:
        m = math.prod(values.shape[:-4])
        nb_r, tpb, nb_c, _ = values.shape[-4:]
        return values.new_empty((m, nb_r * tpb, nb_c * tpb), dtype=values.dtype)
    m = math.prod(values.shape[:-2])
    nb, tpb = values.shape[-2:]
    return values.new_empty((m, nb * tpb), dtype=values.dtype)


class QuestQuantFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        values: torch.Tensor,
        global_scale: torch.Tensor | None,
        threshold: float,
        format_id: int,
        scale_mode: str,
        block_2d: bool,
    ):
        gscale_arg = (
            global_scale
            if global_scale is not None
            else values.new_ones((), dtype=torch.float32)
        )
        packed_values, packed_scale, global_scale_eff = quest_quant_fwd(
            values,
            gscale_arg,
            format_id,
            scale_mode,
            block_2d,
        )
        ctx.save_for_backward(values, packed_scale, global_scale_eff)
        ctx.threshold = threshold
        ctx.format_id = format_id
        ctx.block_2d = block_2d
        carrier = values.new_zeros(()).expand(values.shape)
        ctx.mark_non_differentiable(packed_values, packed_scale, global_scale_eff)
        return packed_values, packed_scale, carrier, global_scale_eff

    @staticmethod
    def backward(ctx, g_packed_values, g_packed_scale, g_proxy, g_global_scale):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        values, packed_scale, global_scale_eff = ctx.saved_tensors
        d_values = quest_quant_bwd(
            g_proxy.contiguous(),
            values,
            ctx.threshold,
            packed_scale,
            global_scale_eff,
            ctx.format_id,
            ctx.block_2d,
        )
        return d_values.reshape(values.shape), None, None, None, None, None


def quest_quant(
    values: torch.Tensor,
    global_scale: torch.Tensor | None,
    threshold: float,
    format_id: int,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0, got {threshold!r}")
    if global_scale is not None:
        g_scale = (
            global_scale.detach()
            .to(device=values.device, dtype=torch.float32)
            .reshape(())
        )
    else:
        g_scale = None
    return QuestQuantFn.apply(
        values,
        g_scale,
        float(threshold),
        int(format_id),
        scale_mode,
        block_2d,
    )
