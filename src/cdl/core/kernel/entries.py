"""Format-specialised entry points for the quantizer kernels."""

import torch

from cdl.core.kernel.ccdl.autograd import ccdl_quant
from cdl.core.kernel.ecdl.autograd import ecdl_quant
from cdl.core.kernel.ecdl2.autograd import ecdl2_quant
from cdl.core.kernel.formats.spec import FormatId
from cdl.core.kernel.quest.autograd import quest_quant


def nvfp4_ccdl_quant(
    theta: torch.Tensor,
    theta_kappa_forward: float,
    theta_kappa_backward: float | None,
    q: torch.Tensor,
    q_kappa_forward: float,
    q_kappa_backward: float | None,
    alpha: torch.Tensor,
    seed: torch.Tensor,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return ccdl_quant(
        theta,
        theta_kappa_forward,
        theta_kappa_backward,
        q,
        q_kappa_forward,
        q_kappa_backward,
        alpha,
        seed,
        FormatId.NVFP4,
        block_2d,
    )


def mxfp4_ccdl_quant(
    theta: torch.Tensor,
    theta_kappa_forward: float,
    theta_kappa_backward: float | None,
    q: torch.Tensor,
    q_kappa_forward: float,
    q_kappa_backward: float | None,
    alpha: torch.Tensor,
    seed: torch.Tensor,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return ccdl_quant(
        theta,
        theta_kappa_forward,
        theta_kappa_backward,
        q,
        q_kappa_forward,
        q_kappa_backward,
        alpha,
        seed,
        FormatId.MXFP4,
        block_2d,
    )


def mxfp8_ccdl_quant(
    theta: torch.Tensor,
    theta_kappa_forward: float,
    theta_kappa_backward: float | None,
    q: torch.Tensor,
    q_kappa_forward: float,
    q_kappa_backward: float | None,
    alpha: torch.Tensor,
    seed: torch.Tensor,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return ccdl_quant(
        theta,
        theta_kappa_forward,
        theta_kappa_backward,
        q,
        q_kappa_forward,
        q_kappa_backward,
        alpha,
        seed,
        FormatId.MXFP8,
        block_2d,
    )


def nvfp4_ecdl_quant(
    theta: torch.Tensor,
    kappa_forward: float,
    kappa_backward: float | None,
    seed: torch.Tensor,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return ecdl_quant(
        theta,
        kappa_forward,
        kappa_backward,
        seed,
        FormatId.NVFP4,
        "nvidia",
        block_2d,
    )


def mxfp4_ecdl_quant(
    theta: torch.Tensor,
    kappa_forward: float,
    kappa_backward: float | None,
    seed: torch.Tensor,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return ecdl_quant(
        theta,
        kappa_forward,
        kappa_backward,
        seed,
        FormatId.MXFP4,
        "ocp",
        block_2d,
    )


def mxfp8_ecdl_quant(
    theta: torch.Tensor,
    kappa_forward: float,
    kappa_backward: float | None,
    seed: torch.Tensor,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return ecdl_quant(
        theta,
        kappa_forward,
        kappa_backward,
        seed,
        FormatId.MXFP8,
        "ocp",
        block_2d,
    )


def nvfp4_ecdl2_quant(
    values: torch.Tensor,
    global_scale: torch.Tensor | None,
    softness_factor: float,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scale_mode = "nvidia" if global_scale is None else "nvidia-given-global-scale"
    return ecdl2_quant(
        values,
        global_scale,
        softness_factor,
        FormatId.NVFP4,
        scale_mode,
        block_2d,
    )


def mxfp4_ecdl2_quant(
    values: torch.Tensor,
    softness_factor: float,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return ecdl2_quant(
        values,
        None,
        softness_factor,
        FormatId.MXFP4,
        "ocp",
        block_2d,
    )


def nvfp4_quest_quant(
    values: torch.Tensor,
    global_scale: torch.Tensor | None,
    threshold: float,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scale_mode = "nvidia" if global_scale is None else "nvidia-given-global-scale"
    return quest_quant(
        values,
        global_scale,
        threshold,
        FormatId.NVFP4,
        scale_mode,
        block_2d,
    )


def mxfp4_quest_quant(
    values: torch.Tensor,
    threshold: float,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return quest_quant(
        values,
        None,
        threshold,
        FormatId.MXFP4,
        "ocp",
        block_2d,
    )


def mxfp8_quest_quant(
    values: torch.Tensor,
    threshold: float,
    block_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return quest_quant(
        values,
        None,
        threshold,
        FormatId.MXFP8,
        "ocp",
        block_2d,
    )
