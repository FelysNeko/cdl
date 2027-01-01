from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn

from cdl.api.quant import QTensor
from cdl.core.kernel.quant import nvfp4_quant
from cdl.model.components.quant.ste.generic import SteQuantForActivation, SteTensor


@dataclass
class Nvfp4SteTensor(SteTensor):
    global_scale: torch.Tensor

    def nvfp4(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            assert not self.block_2d
            lead = self.theta.shape[:-1]
            k = self.theta.shape[-1]
            packed, scale, alpha = nvfp4_quant(
                self.theta.reshape(-1, k),
                None,
                False,
                global_scale=self.global_scale,
            )
            packed = packed.reshape(*lead, packed.shape[-1])
            scale = scale.reshape(*lead, scale.shape[-1])
            return packed, scale, alpha


class Nvfp4SteQuantForActivation(SteQuantForActivation):
    def __init__(self, global_scale_momentum: float) -> None:
        if not (0.0 <= global_scale_momentum <= 1.0):
            raise ValueError(
                f"global_scale_momentum must be in [0, 1] for 'nvfp4' activation STE, got {global_scale_momentum!r}"
            )
        super().__init__("nvfp4")
        self.global_scale_momentum = global_scale_momentum
        self.register_buffer("global_scale", torch.ones((), dtype=torch.float32))

    @torch.no_grad()
    def update_global_scale(self, x: torch.Tensor) -> None:
        batch_scale = (
            x.detach().abs().amax().to(torch.float32) / (6.0 * 448.0)
        ).clamp_min(torch.finfo(torch.float32).tiny)
        self.global_scale.lerp_(batch_scale, self.global_scale_momentum)

    def forward(self, x: torch.Tensor) -> QTensor:
        # Capture previous-step global_scale before updating (strictly causal).
        g_scale = self.global_scale.detach().clone()
        if self.training:
            self.update_global_scale(x)
        return Nvfp4SteTensor(
            theta=x,
            simulation="nvfp4",
            block_2d=False,
            global_scale=g_scale,
        )


class Nvfp4SteQuantMixin(nn.Module):
    @torch.no_grad()
    def nvfp4_ste_sync_act_global_scale(self) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size() <= 1:
            return
        modules = [
            m for m in self.modules() if isinstance(m, Nvfp4SteQuantForActivation)
        ]
        if not modules:
            return
        packed = torch.stack([m.global_scale for m in modules])
        dist.all_reduce(packed, op=dist.ReduceOp.MAX)
        for m, synced in zip(modules, packed):
            m.global_scale.copy_(synced)
