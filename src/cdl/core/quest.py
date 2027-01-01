import math
from collections.abc import Sequence
from typing import Literal

import torch

from cdl.api.format import Format


@torch.no_grad()
def get_block_absmax(
    theta: torch.Tensor,
    block_mask: Sequence[bool],
) -> torch.Tensor:
    assert len(block_mask) == theta.ndim
    dims = tuple(i for i, is_block in enumerate(block_mask) if is_block)
    abs_theta = theta.float().abs()
    return abs_theta.amax(dim=dims, keepdim=True) if dims else abs_theta


def compute_nvidia_scale(
    theta: torch.Tensor,
    block_mask: Sequence[bool],
    theta_format: Format,
    block_scale_format: Format,
    global_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    f_max = float(theta_format.level.amax() * block_scale_format.level.amax())
    tiny = torch.finfo(torch.float32).tiny
    if global_scale is None:
        with torch.no_grad():
            denom = theta.detach().float().abs().amax().clamp_min(tiny)
            g_scale = denom / f_max
    else:
        g_scale = global_scale.float().clamp_min(tiny)
        denom = g_scale.detach() * f_max
    with torch.no_grad():
        block_absmax = get_block_absmax(theta, block_mask)
        block_scale = block_absmax * block_scale_format.level.amax() / denom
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
        return compute_nvidia_scale(
            theta,
            block_mask,
            theta_format,
            block_scale_format,
            global_scale,
        )
    raise ValueError(f"unknown scale mode {mode!r}")


def quest_forward(
    theta: torch.Tensor,
    global_scale: torch.Tensor | None,
    block_mask: Sequence[bool],
    theta_format: Format,
    block_scale_format: Format,
    threshold: float,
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
    scale = block_scale * global_scale.detach()
    with torch.no_grad():
        normalized = theta.float() / scale.clamp_min(torch.finfo(torch.float32).tiny)
        theta_indices = theta_format.ordinal(normalized)
        quantized = theta_format.level[theta_indices.long()]
        trust_mask = (normalized - quantized).abs() <= threshold
    # Pass gradient straight through where |v - v_q| <= threshold, else stop.
    grad_proxy = torch.where(trust_mask, theta, theta.detach())
    return theta_indices, block_scale_indices, grad_proxy, global_scale


@torch.no_grad()
def nearest_round(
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
