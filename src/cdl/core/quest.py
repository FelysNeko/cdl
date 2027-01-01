from collections.abc import Sequence
from typing import Literal

import torch

from cdl.api.format import Format
from cdl.core.ecdl2 import compute_scale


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
