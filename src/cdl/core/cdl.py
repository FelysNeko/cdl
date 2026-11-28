import torch

from cdl.api.format import Format
from cdl.core import formulae


def cdl_forward(
    theta: torch.Tensor,
    f: Format,
    q: torch.Tensor,
    kappa: float,
    companded: bool,
    relaxed: bool,
    num_quantized_params: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    pmf, indices = formulae.cpmf(theta, f, q, kappa, companded)

    entropies = None
    if num_quantized_params is not None:
        entropies = formulae.mpmf_entropy(
            pmf,
            indices,
            f.n,
            num_quantized_params,
        )

    q_d = formulae.q_d(f.level, q, pmf, indices).to(theta.dtype)

    if relaxed:
        return q_d, entropies

    q_p = formulae.q_p(f, q, pmf, indices).to(theta.dtype)

    return q_d + (q_p - q_d).detach(), entropies


@torch.no_grad()
def nearest_round(
    theta: torch.Tensor,
    f: Format,
    q: torch.Tensor,
) -> torch.Tensor:
    return f.quantize(theta, q).to(theta.dtype)
