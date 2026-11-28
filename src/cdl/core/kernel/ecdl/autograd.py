import math

import torch

from cdl.core.formulae import cdl_window_width
from cdl.core.kernel.ecdl.launch import launch_ecdl_bwd, launch_ecdl_fwd
from cdl.core.kernel.formats.spec import FormatId, format_num_levels, get_format


@torch.library.custom_op("cdl::ecdl_quant_fwd", mutates_args=())
def ecdl_quant_fwd(
    theta: torch.Tensor,
    theta_kappa: float,
    seed: torch.Tensor,
    format_id: int,
    width: int,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fmt = get_format(format_id, theta.device)
    return launch_ecdl_fwd(
        theta,
        theta_kappa,
        seed,
        fmt,
        width,
        block_2d,
        scale_mode,
    )


@ecdl_quant_fwd.register_fake
def _ecdl_quant_fwd_fake(
    theta,
    theta_kappa,
    seed,
    format_id,
    width,
    scale_mode,
    block_2d,
):
    is_fp4 = format_id in (FormatId.NVFP4, FormatId.MXFP4)
    packed_dtype = torch.uint8 if is_fp4 else torch.float8_e4m3fn
    if block_2d:
        lead = theta.shape[:-4]
        nb_r, tpb, nb_c, _ = theta.shape[-4:]
        packed_cols = tpb // 2 if is_fp4 else tpb
        return (
            theta.new_empty((*lead, nb_r, tpb, nb_c, packed_cols), dtype=packed_dtype),
            theta.new_empty((*lead, nb_r, 1, nb_c, 1), dtype=torch.uint8),
            theta.new_empty((), dtype=torch.float32),
        )
    lead = theta.shape[:-2]
    nb, tpb = theta.shape[-2:]
    packed_cols = tpb // 2 if is_fp4 else tpb
    return (
        theta.new_empty((*lead, nb, packed_cols), dtype=packed_dtype),
        theta.new_empty((*lead, nb, 1), dtype=torch.uint8),
        theta.new_empty((), dtype=torch.float32),
    )


@torch.library.custom_op("cdl::ecdl_quant_bwd", mutates_args=())
def ecdl_quant_bwd(
    grad_proxy: torch.Tensor,
    theta: torch.Tensor,
    packed_scale: torch.Tensor,
    kappa_backward: float,
    alpha: torch.Tensor,
    format_id: int,
    width: int,
    scale_mode: str,
    block_2d: bool,
) -> torch.Tensor:
    fmt = get_format(format_id, theta.device)
    return launch_ecdl_bwd(
        grad_proxy,
        theta,
        packed_scale,
        kappa_backward,
        alpha,
        fmt,
        width,
        block_2d,
        scale_mode,
    )


@ecdl_quant_bwd.register_fake
def _ecdl_quant_bwd_fake(
    grad_proxy,
    theta,
    packed_scale,
    kappa_backward,
    alpha,
    format_id,
    width,
    scale_mode,
    block_2d,
):
    if block_2d:
        m = math.prod(theta.shape[:-4])
        nb_r, tpb, nb_c, _ = theta.shape[-4:]
        return theta.new_empty((m, nb_r * tpb, nb_c * tpb), dtype=theta.dtype)
    m = math.prod(theta.shape[:-2])
    nb, tpb = theta.shape[-2:]
    return theta.new_empty((m, nb * tpb), dtype=theta.dtype)


class EcdlQuantFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        theta: torch.Tensor,
        kappa_forward: float,
        kappa_backward: float | None,
        seed: torch.Tensor,
        format_id: int,
        scale_mode: str,
        block_2d: bool,
    ):
        tn, _ = format_num_levels(format_id)
        kappa_bwd = kappa_forward if kappa_backward is None else kappa_backward
        width_fwd = cdl_window_width(kappa_forward, tn)
        width_bwd = cdl_window_width(kappa_bwd, tn)
        packed_theta, packed_scale, alpha_eff = ecdl_quant_fwd(
            theta,
            kappa_forward,
            seed,
            format_id,
            width_fwd,
            scale_mode,
            block_2d,
        )
        ctx.save_for_backward(theta, packed_scale, alpha_eff)
        ctx.kappa_bwd = kappa_bwd
        ctx.format_id = format_id
        ctx.width_bwd = width_bwd
        ctx.scale_mode = scale_mode
        ctx.block_2d = block_2d
        carrier = theta.new_zeros(()).expand(theta.shape)
        ctx.mark_non_differentiable(alpha_eff)
        return packed_theta, packed_scale, carrier, alpha_eff

    @staticmethod
    def backward(ctx, g_packed_theta, g_packed_scale, g_proxy, g_alpha_eff):
        theta, packed_scale, alpha_eff = ctx.saved_tensors
        dtheta = ecdl_quant_bwd(
            g_proxy.contiguous(),
            theta,
            packed_scale,
            ctx.kappa_bwd,
            alpha_eff,
            ctx.format_id,
            ctx.width_bwd,
            ctx.scale_mode,
            ctx.block_2d,
        )
        return (
            dtheta.reshape(theta.shape),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def ecdl_quant(
    theta: torch.Tensor,
    kappa_forward: float,
    kappa_backward: float | None,
    seed: torch.Tensor,
    format_id: int,
    scale_mode: str,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return EcdlQuantFn.apply(
        theta,
        float(kappa_forward),
        None if kappa_backward is None else float(kappa_backward),
        seed,
        int(format_id),
        scale_mode,
        block_2d,
    )
