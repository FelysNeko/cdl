import math

import torch

from cdl.api.format import Format

# Tail-truncation threshold in nats: keeping |t - t_near| <= h omits weights
# bounded by exp(-kappa * h * (h + 1)) <= exp(-CDL_TAIL_LOG_EPS) ~= 4.5e-5,
# well within bfloat16 training precision while tightening window widths.
CDL_TAIL_LOG_EPS = 10.0


def cdl_radius(kappa: float, num_levels: int) -> int:
    """Minimum integer window half-width around nearest level for fp32 accuracy."""
    clamped_kappa = max(kappa, 1e-6)
    radius = math.floor(math.sqrt(0.25 + CDL_TAIL_LOG_EPS / clamped_kappa) - 0.5) + 1
    return min(radius, num_levels - 1)


def cdl_window_width(kappa: float, num_levels: int) -> int:
    return min(2 * cdl_radius(kappa, num_levels) + 1, num_levels)


def cpmf_companded(
    theta: torch.Tensor,
    f: Format,
    q: torch.Tensor,
    kappa: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    scaled = theta / q
    continuous_pos = f.compand(scaled)

    radius = cdl_radius(kappa, f.n)
    nearest_index = torch.floor(continuous_pos + 0.5).clamp(0, f.n - 1).long()
    window_start = (nearest_index - radius).clamp(min=0)
    window_end = (nearest_index + radius).clamp(max=f.n - 1)

    width = min(2 * radius + 1, f.n)
    offsets = torch.arange(width, device=scaled.device, dtype=torch.long)
    candidate_indices = window_start.unsqueeze(-1) + offsets
    in_window = candidate_indices <= window_end.unsqueeze(-1)
    indices = candidate_indices.clamp(max=f.n - 1)

    squared_distance = (continuous_pos.unsqueeze(-1) - indices.float()) ** 2
    logits = torch.where(in_window, -kappa * squared_distance, -torch.inf)
    pmf = torch.softmax(logits, dim=-1)
    return pmf, indices


def cpmf_value(
    theta: torch.Tensor,
    a: torch.Tensor,
    q: torch.Tensor,
    kappa: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = -kappa * ((theta / q).unsqueeze(-1) - a) ** 2
    pmf = torch.softmax(logits, dim=-1)
    indices = torch.arange(a.numel(), device=theta.device, dtype=torch.long).expand(
        *theta.shape, a.numel()
    )
    return pmf, indices


def cpmf(
    theta: torch.Tensor,
    f: Format,
    q: torch.Tensor,
    kappa: float,
    companded: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if companded:
        return cpmf_companded(theta, f, q, kappa)
    return cpmf_value(theta, f.level, q, kappa)


@torch.no_grad()
def q_p_indices(
    pmf: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    width = pmf.shape[-1]
    cdf = pmf.cumsum(-1)
    quantile = torch.rand(pmf.shape[:-1], dtype=cdf.dtype, device=cdf.device)
    sub_indices = (cdf <= quantile.unsqueeze(-1)).sum(-1, keepdim=True)
    sub_indices.clamp_(max=width - 1)
    chosen = indices.gather(dim=-1, index=sub_indices).squeeze(-1)
    return chosen.long()


@torch.no_grad()
def q_p(
    f: Format,
    q: torch.Tensor,
    pmf: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    chosen = q_p_indices(pmf, indices)
    return f.level[chosen] * q


def q_d(
    a: torch.Tensor,
    q: torch.Tensor,
    pmf: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    index = indices.long()
    underflow = pmf <= torch.finfo(torch.float32).tiny
    contrib = torch.where(underflow, torch.zeros_like(pmf), pmf) * a[index]
    return contrib.sum(-1) * q


def mpmf_entropy(
    pmf: torch.Tensor,
    indices: torch.Tensor,
    num_slots: int,
    num_quantized_params: int,
) -> torch.Tensor:
    width = pmf.shape[-1]
    groups = pmf.numel() // (num_quantized_params * width)

    mpmf = pmf.new_zeros(groups, num_slots)
    mpmf.scatter_add_(
        1,
        indices.reshape(groups, -1).long(),
        pmf.reshape(groups, -1),
    )
    mpmf = mpmf / num_quantized_params

    tiny = torch.finfo(mpmf.dtype).tiny
    entropies = -(mpmf * mpmf.clamp_min(tiny).log2()).sum(-1).mean()
    return num_quantized_params * entropies
