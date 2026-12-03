import torch

from cdl.api.format import Format
from cdl.core import formulae


def cdl_forward(
    theta: torch.Tensor,
    f: Format,
    q: torch.Tensor,
    q_backward: torch.Tensor | None,
    kappa_forward: float,
    kappa_backward: float | None,
    companded: bool,
    num_quantized_params: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    pmf, indices = formulae.cpmf(theta, f, q, kappa_forward, companded)

    entropies = None
    if num_quantized_params is not None:
        entropies = formulae.mpmf_entropy(
            pmf,
            indices,
            f.n,
            num_quantized_params,
        )

    if kappa_backward is None and q_backward is None:
        proxy_pmf, proxy_indices = pmf, indices
        proxy_q = q
    else:
        proxy_q = q if q_backward is None else q_backward
        proxy_kappa = kappa_forward if kappa_backward is None else kappa_backward
        proxy_pmf, proxy_indices = formulae.cpmf(
            theta, f, proxy_q, proxy_kappa, companded
        )

    proxy = formulae.q_d(f.level, proxy_q, proxy_pmf, proxy_indices)
    chosen = formulae.q_p_indices(pmf, indices)

    return chosen, proxy.to(theta.dtype), entropies


def cascaded_cdl_forward(
    theta: torch.Tensor,
    theta_format: Format,
    theta_kappa_forward: float,
    theta_kappa_backward: float | None,
    theta_num_quantized_params: int | None,
    q: torch.Tensor,
    q_format: Format,
    q_kappa_forward: float,
    q_kappa_backward: float | None,
    q_num_quantized_params: int | None,
    alpha: torch.Tensor,
    companded: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    q_indices, q_proxy, q_entropies = cdl_forward(
        q,
        q_format,
        torch.ones(()),
        None,
        q_kappa_forward,
        q_kappa_backward,
        companded,
        q_num_quantized_params,
    )
    q_hat = q_format.level[q_indices]
    theta_indices, grad_proxy, theta_entropies = cdl_forward(
        theta,
        theta_format,
        q_hat * alpha.detach(),
        q_proxy.to(alpha.dtype) * alpha,
        theta_kappa_forward,
        theta_kappa_backward,
        companded,
        theta_num_quantized_params,
    )

    return theta_indices, q_indices, grad_proxy, theta_entropies, q_entropies


@torch.no_grad()
def cascaded_nearest_round(
    theta: torch.Tensor,
    theta_format: Format,
    q: torch.Tensor,
    q_format: Format,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_indices = q_format.ordinal(q)
    q_hat = q_format.level[q_indices.long()]
    scale = q_hat * alpha
    theta_indices = theta_format.ordinal(theta / scale)
    return theta_indices, q_indices
