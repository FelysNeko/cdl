import math
from collections.abc import Sequence
from typing import Literal

import torch

from cdl.api.format import Format
from cdl.core import formulae


@torch.no_grad()
def get_block_absmax(
    theta: torch.Tensor,
    block_mask: Sequence[bool],
) -> torch.Tensor:
    assert len(block_mask) == theta.ndim
    dims = tuple(i for i, is_block in enumerate(block_mask) if is_block)
    abs_theta = theta.float().abs()
    return abs_theta.amax(dim=dims, keepdim=True) if dims else abs_theta


@torch.no_grad()
def compute_nvidia_scale(
    theta: torch.Tensor,
    block_mask: Sequence[bool],
    theta_format: Format,
    block_scale_format: Format,
) -> tuple[torch.Tensor, torch.Tensor]:
    absmax = (
        theta.detach().float().abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
    )
    f_max = float(theta_format.level.amax() * block_scale_format.level.amax())
    block_absmax = get_block_absmax(theta, block_mask)
    block_scale = block_absmax * block_scale_format.level.amax().float() / absmax
    return block_scale_format.ordinal(block_scale), absmax / f_max


def compute_nvidia_scale_given_global_scale(
    theta: torch.Tensor,
    global_scale: torch.Tensor,
    block_mask: Sequence[bool],
    theta_format: Format,
    block_scale_format: Format,
) -> tuple[torch.Tensor, torch.Tensor]:
    f_max = float(theta_format.level.amax() * block_scale_format.level.amax())
    g_scale = global_scale.float().clamp_min(torch.finfo(torch.float32).tiny)
    with torch.no_grad():
        block_absmax = get_block_absmax(theta, block_mask)
        block_scale = (
            block_absmax
            * block_scale_format.level.amax().float()
            / (g_scale.detach() * f_max)
        )
        scale_idx = block_scale_format.ordinal(block_scale)
    return scale_idx, g_scale


@torch.no_grad()
def compute_ocp_scale(
    theta: torch.Tensor,
    block_mask: Sequence[bool],
    theta_format: Format,
) -> tuple[torch.Tensor, torch.Tensor]:
    emax = math.floor(math.log2(float(theta_format.level.amax())))
    block_abs_max = get_block_absmax(theta, block_mask).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    byte = (block_abs_max.log2().floor() - emax + 127).clamp(0, 254)
    ones = torch.ones((), device=theta.device, dtype=torch.float32)
    return byte.to(torch.uint8), ones


def compute_scale(
    theta: torch.Tensor,
    global_scale: torch.Tensor | None,
    block_mask: Sequence[bool],
    theta_format: Format,
    block_scale_format: Format,
    mode: Literal["ocp", "nvidia", "nvidia-given-global-scale"],
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "ocp":
        assert global_scale is None
        return compute_ocp_scale(theta, block_mask, theta_format)
    if mode == "nvidia":
        assert global_scale is None
        return compute_nvidia_scale(
            theta,
            block_mask,
            theta_format,
            block_scale_format,
        )
    if mode == "nvidia-given-global-scale":
        assert global_scale is not None
        return compute_nvidia_scale_given_global_scale(
            theta,
            global_scale,
            block_mask,
            theta_format,
            block_scale_format,
        )
    raise ValueError(f"unknown scale mode {mode!r}")


def extended_cdl_forward(
    theta: torch.Tensor,
    global_scale: torch.Tensor | None,
    block_mask: Sequence[bool],
    theta_format: Format,
    block_scale_format: Format,
    softness_factor: float,
    companded: bool,
    mode: Literal["ocp", "nvidia", "nvidia-given-global-scale"],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    block_scale_indices, global_scale = compute_scale(
        theta,
        global_scale,
        block_mask,
        theta_format,
        block_scale_format,
        mode,
    )
    block_scale = block_scale_format.level[block_scale_indices.long()]
    scale = block_scale * global_scale
    with torch.no_grad():
        theta_indices = theta_format.ordinal(theta / scale)
    pmf, indices = formulae.cpmf(
        theta,
        theta_format,
        scale,
        softness_factor,
        companded,
    )
    grad_proxy = formulae.q_d(theta_format.level, scale, pmf, indices).to(theta.dtype)

    return theta_indices, block_scale_indices, grad_proxy, global_scale


@torch.no_grad()
def extended_nearest_round(
    theta: torch.Tensor,
    global_scale: torch.Tensor | None,
    block_mask: Sequence[bool],
    theta_format: Format,
    block_scale_format: Format,
    mode: Literal["ocp", "nvidia", "nvidia-given-global-scale"],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block_scale_indices, global_scale = compute_scale(
        theta,
        global_scale,
        block_mask,
        theta_format,
        block_scale_format,
        mode,
    )
    block_scale = block_scale_format.level[block_scale_indices.long()]
    scale = block_scale * global_scale
    theta_indices = theta_format.ordinal(theta / scale)
    return theta_indices, block_scale_indices, global_scale
