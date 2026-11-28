import math

import torch

from cdl.core.formulae import cdl_window_width
from cdl.core.kernel.ccdl.launch import launch_ccdl_bwd, launch_ccdl_fwd
from cdl.core.kernel.formats.spec import FormatId, format_num_levels, get_format
from cdl.core.kernel.layout import (
    packed_scale_shape,
    packed_scale_shape_2d,
    reduce_q_grad,
)


@torch.library.custom_op("cdl::ccdl_quant_fwd", mutates_args=())
def ccdl_quant_fwd(
    theta: torch.Tensor,
    theta_kappa: float,
    theta_width: int,
    q: torch.Tensor,
    q_kappa: float,
    q_width: int,
    alpha: torch.Tensor,
    seed: torch.Tensor,
    format_id: int,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    fmt = get_format(format_id, theta.device)
    return launch_ccdl_fwd(
        theta,
        theta_kappa,
        theta_width,
        q,
        q_kappa,
        q_width,
        alpha,
        seed,
        fmt,
        block_2d,
    )


@ccdl_quant_fwd.register_fake
def _ccdl_quant_fwd_fake(
    theta,
    theta_kappa,
    theta_width,
    q,
    q_kappa,
    q_width,
    alpha,
    seed,
    format_id,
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
            theta.new_empty(
                packed_scale_shape_2d(lead, nb_r, nb_c, q), dtype=torch.uint8
            ),
        )
    lead = theta.shape[:-2]
    nb, tpb = theta.shape[-2:]
    packed_cols = tpb // 2 if is_fp4 else tpb
    return (
        theta.new_empty((*lead, nb, packed_cols), dtype=packed_dtype),
        theta.new_empty(packed_scale_shape(lead, nb, q), dtype=torch.uint8),
    )


@torch.library.custom_op("cdl::ccdl_quant_bwd", mutates_args=())
def ccdl_quant_bwd(
    grad_proxy: torch.Tensor,
    theta: torch.Tensor,
    theta_kappa: float,
    theta_width: int,
    q: torch.Tensor,
    q_kappa: float,
    q_width: int,
    packed_scale: torch.Tensor,
    alpha: torch.Tensor,
    format_id: int,
    need_dq: bool,
    need_dal: bool,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fmt = get_format(format_id, theta.device)
    return launch_ccdl_bwd(
        grad_proxy,
        theta,
        theta_kappa,
        theta_width,
        q,
        q_kappa,
        q_width,
        packed_scale,
        alpha,
        fmt,
        need_dq,
        need_dal,
        block_2d,
    )


@ccdl_quant_bwd.register_fake
def _ccdl_quant_bwd_fake(
    grad_proxy,
    theta,
    theta_kappa,
    theta_width,
    q,
    q_kappa,
    q_width,
    packed_scale,
    alpha,
    format_id,
    need_dq,
    need_dal,
    block_2d,
):
    if block_2d:
        m = math.prod(theta.shape[:-4])
        nb_r, tpb, nb_c, _ = theta.shape[-4:]
        dtheta = theta.new_empty((m, nb_r * tpb, nb_c * tpb), dtype=theta.dtype)
        dq_shape = (m, nb_r, nb_c) if need_dq else (0,)
    else:
        m = math.prod(theta.shape[:-2])
        nb, tpb = theta.shape[-2:]
        dtheta = theta.new_empty((m, nb * tpb), dtype=theta.dtype)
        dq_shape = (m, nb) if need_dq else (0,)
    return (
        dtheta,
        theta.new_empty(dq_shape, dtype=torch.float32),
        theta.new_empty((), dtype=torch.float32),
    )


class CcdlQuantFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        theta: torch.Tensor,
        theta_kappa_forward: float,
        theta_kappa_backward: float | None,
        q: torch.Tensor,
        q_kappa_forward: float,
        q_kappa_backward: float | None,
        alpha: torch.Tensor,
        seed: torch.Tensor,
        format_id: int,
        block_2d: bool,
    ):
        tn, qn = format_num_levels(format_id)
        theta_kappa_bwd = (
            theta_kappa_forward
            if theta_kappa_backward is None
            else theta_kappa_backward
        )
        q_kappa_bwd = q_kappa_forward if q_kappa_backward is None else q_kappa_backward
        theta_width_fwd = cdl_window_width(theta_kappa_forward, tn)
        theta_width_bwd = cdl_window_width(theta_kappa_bwd, tn)
        q_width_fwd = cdl_window_width(q_kappa_forward, qn)
        q_width_bwd = cdl_window_width(q_kappa_bwd, qn)
        packed_theta, packed_scale = ccdl_quant_fwd(
            theta,
            theta_kappa_forward,
            theta_width_fwd,
            q,
            q_kappa_forward,
            q_width_fwd,
            alpha,
            seed,
            format_id,
            block_2d,
        )
        # Only the u8 scale byte is kept for backward; the kernel rebuilds the
        # block scale from it (no fp32 ``s`` tensor).
        ctx.save_for_backward(theta, q, packed_scale, alpha)
        ctx.format_id = format_id
        ctx.kappas = (theta_kappa_bwd, q_kappa_bwd)
        ctx.widths = (theta_width_bwd, q_width_bwd)
        ctx.block_2d = block_2d
        carrier = theta.new_zeros(()).expand(theta.shape)
        return packed_theta, packed_scale, carrier

    @staticmethod
    def backward(ctx, g_packed_theta, g_packed_scale, g_proxy):
        theta, q, packed_scale, alpha = ctx.saved_tensors
        theta_kappa_bwd, q_kappa_bwd = ctx.kappas
        theta_width_bwd, q_width_bwd = ctx.widths
        need_dq = ctx.needs_input_grad[3]
        need_dal = ctx.needs_input_grad[6]
        dtheta, dq, dal = ccdl_quant_bwd(
            g_proxy.contiguous(),
            theta,
            theta_kappa_bwd,
            theta_width_bwd,
            q,
            q_kappa_bwd,
            q_width_bwd,
            packed_scale,
            alpha,
            ctx.format_id,
            need_dq,
            need_dal,
            ctx.block_2d,
        )
        return (
            dtheta.reshape(theta.shape),
            None,
            None,
            reduce_q_grad(dq, theta, q, ctx.block_2d) if need_dq else None,
            None,
            None,
            dal if need_dal else None,
            None,
            None,
            None,
        )


def ccdl_quant(
    theta: torch.Tensor,
    theta_kappa_forward: float,
    theta_kappa_backward: float | None,
    q: torch.Tensor,
    q_kappa_forward: float,
    q_kappa_backward: float | None,
    alpha: torch.Tensor,
    seed: torch.Tensor,
    format_id: int,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return CcdlQuantFn.apply(
        theta,
        float(theta_kappa_forward),
        None if theta_kappa_backward is None else float(theta_kappa_backward),
        q,
        float(q_kappa_forward),
        None if q_kappa_backward is None else float(q_kappa_backward),
        alpha,
        seed,
        int(format_id),
        block_2d,
    )
