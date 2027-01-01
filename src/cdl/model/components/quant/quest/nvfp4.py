from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist
from torch import nn

from cdl.api.quant import QTensor
from cdl.core.format.fp4 import E2M1SingleZero
from cdl.core.format.fp8 import UE4M3ExcludeZero
from cdl.core.kernel import nvfp4_quest_quant
from cdl.core.kernel.dequant import nvfp4_dequant
from cdl.core.kernel.quant import nvfp4_quant
from cdl.model.components.quant.block import (
    check_triton_block_dims,
    squeeze_block_scale,
    ungroup_blocks,
)
from cdl.model.components.quant.quest.generic import (
    QuestQuantForActivation,
    QuestQuantForWeight,
    QuestTensor,
)

# Max half-interval of E2M1 grid ([4, 6] -> 1.0).
DEFAULT_THRESHOLD = 1.0


class Nvfp4QuestTensor(QuestTensor):
    def nvfp4(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.value_indices.shape[-1] == 16
        packed = ungroup_blocks(
            self.value_format.pack(self.value_indices), self.block_mask
        )
        scale = squeeze_block_scale(
            self.block_scale_format.pack(self.block_scale_indices), self.block_mask
        )
        global_scale = self.global_scale.float().reshape(1)
        return packed, scale, global_scale


@dataclass
class PackedNvfp4QuestTensor(QTensor):
    packed_values: torch.Tensor
    packed_block_scale: torch.Tensor
    global_scale: torch.Tensor
    grad_proxy: torch.Tensor | None
    block_mask: Sequence[bool]
    orig_shape: Sequence[int]
    input_tensor: torch.Tensor

    @property
    def shape(self) -> Sequence[int]:
        return self.orig_shape

    def dequantize(self) -> torch.Tensor:
        packed, scale, global_scale = self.nvfp4()
        lead = packed.shape[:-1]
        out = nvfp4_dequant(
            packed.reshape(-1, packed.shape[-1]),
            scale.reshape(-1, scale.shape[-1]),
            global_scale,
        ).reshape(*lead, -1)
        if tuple(out.shape) != tuple(self.orig_shape):
            out = out[tuple(slice(None, d) for d in self.orig_shape)]
        return out.to(self.input_tensor.dtype)

    def nvfp4(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.packed_values.shape[-1] == 8
        return (
            ungroup_blocks(self.packed_values, self.block_mask),
            squeeze_block_scale(self.packed_block_scale, self.block_mask),
            self.global_scale.float().reshape(1),
        )

    def proxy(self) -> torch.Tensor | None:
        if self.grad_proxy is None:
            return None
        return ungroup_blocks(self.grad_proxy, self.block_mask, self.orig_shape)

    def source(self) -> torch.Tensor:
        return self.input_tensor


class Nvfp4QuestQuantForActivation(QuestQuantForActivation):
    tensor = Nvfp4QuestTensor

    def __init__(
        self,
        input_shape: Sequence[int],
        block_dims: Sequence[bool],
        global_scale_momentum: float,
        threshold: float | None = None,
        kernel: Literal["torch", "triton"] = "torch",
    ) -> None:
        if not (0.0 <= global_scale_momentum <= 1.0):
            raise ValueError(
                f"global_scale_momentum must be in [0, 1] for 'nvfp4_quest' activation, got {global_scale_momentum!r}"
            )
        super().__init__(
            input_shape,
            block_dims,
            E2M1SingleZero(),
            UE4M3ExcludeZero(),
            16,
            DEFAULT_THRESHOLD if threshold is None else threshold,
            scale_mode="nvidia-given-global-scale",
        )
        self.global_scale_momentum = global_scale_momentum
        self._f_max = float(
            self.value_format.level.amax() * self.block_scale_format.level.amax()
        )
        self.register_buffer("global_scale", torch.ones((), dtype=torch.float32))
        self.kernel = kernel
        if kernel == "triton" and (
            any(self.block_dims[:-1]) or not self.block_dims[-1]
        ):
            raise NotImplementedError(
                f"activation triton kernel only supports 1D trailing block scaling, got block_dims={self.block_dims}"
            )

    def _global_scale_arg(self) -> torch.Tensor | None:
        return self.global_scale

    @torch.no_grad()
    def update_global_scale(self, x: torch.Tensor) -> None:
        batch_scale = (
            x.detach().abs().amax().to(torch.float32) / self._f_max
        ).clamp_min(torch.finfo(torch.float32).tiny)
        self.global_scale.lerp_(batch_scale, self.global_scale_momentum)

    def eval_forward(self, x: torch.Tensor) -> QTensor:
        if self.kernel == "torch":
            return super().eval_forward(x)

        blocked_input, block_mask, orig_shape = self.group_tensor_into_blocks(x)
        lead = blocked_input.shape[:-2]
        nb, tpb = blocked_input.shape[-2:]
        packed, scale, global_scale = nvfp4_quant(
            blocked_input.reshape(-1, nb * tpb),
            None,
            False,
            global_scale=self.global_scale,
        )
        packed_values = packed.reshape(*lead, nb, 8)
        packed_block_scale = scale.reshape(*lead, nb, 1)
        return PackedNvfp4QuestTensor(
            packed_values=packed_values,
            packed_block_scale=packed_block_scale,
            global_scale=global_scale.detach(),
            grad_proxy=None,
            block_mask=block_mask,
            orig_shape=orig_shape,
            input_tensor=x,
        )

    def training_forward(self, x: torch.Tensor) -> QTensor:
        if self.kernel == "torch":
            out = super().training_forward(x)
            self.update_global_scale(x)
            return out

        blocked_input, block_mask, orig_shape = self.group_tensor_into_blocks(x)
        packed_values, packed_block_scale, grad_proxy, global_scale = nvfp4_quest_quant(
            blocked_input,
            self.global_scale,
            self.threshold,
            False,
        )
        self.update_global_scale(x)
        return PackedNvfp4QuestTensor(
            packed_values=packed_values,
            packed_block_scale=packed_block_scale,
            global_scale=global_scale.detach(),
            grad_proxy=grad_proxy,
            block_mask=block_mask,
            orig_shape=orig_shape,
            input_tensor=x,
        )


class Nvfp4QuestQuantForWeight(QuestQuantForWeight):
    tensor = Nvfp4QuestTensor

    def __init__(
        self,
        weight: torch.Tensor,
        block_dims: Sequence[bool],
        threshold: float | None = None,
        kernel: Literal["torch", "triton"] = "torch",
    ) -> None:
        super().__init__(
            weight,
            block_dims,
            E2M1SingleZero(),
            UE4M3ExcludeZero(),
            16,
            DEFAULT_THRESHOLD if threshold is None else threshold,
            scale_mode="nvidia",
        )
        self.kernel = kernel
        if kernel == "triton":
            self.triton_block_2d = check_triton_block_dims(self.block_dims)

    def eval_forward(self, x: torch.Tensor) -> QTensor:
        if self.kernel == "torch":
            return super().eval_forward(x)

        blocked_input, block_mask, orig_shape = self.group_tensor_into_blocks(x)
        if self.triton_block_2d:
            lead = blocked_input.shape[:-4]
            nb_r, tpb, nb_c, _ = blocked_input.shape[-4:]
            packed, scale, global_scale = nvfp4_quant(
                blocked_input.reshape(-1, nb_c * tpb), None, True
            )
            packed_values = packed.reshape(*lead, nb_r, tpb, nb_c, 8)
            packed_block_scale = scale.reshape(*lead, nb_r, 1, nb_c, 1)
        else:
            lead = blocked_input.shape[:-2]
            nb, tpb = blocked_input.shape[-2:]
            packed, scale, global_scale = nvfp4_quant(
                blocked_input.reshape(-1, nb * tpb), None, False
            )
            packed_values = packed.reshape(*lead, nb, 8)
            packed_block_scale = scale.reshape(*lead, nb, 1)
        return PackedNvfp4QuestTensor(
            packed_values=packed_values,
            packed_block_scale=packed_block_scale,
            global_scale=global_scale.detach(),
            grad_proxy=None,
            block_mask=block_mask,
            orig_shape=orig_shape,
            input_tensor=x,
        )

    def training_forward(self, x: torch.Tensor) -> QTensor:
        if self.kernel == "torch":
            return super().training_forward(x)

        blocked_input, block_mask, orig_shape = self.group_tensor_into_blocks(x)
        packed_values, packed_block_scale, grad_proxy, global_scale = nvfp4_quest_quant(
            blocked_input,
            None,
            self.threshold,
            self.triton_block_2d,
        )
        return PackedNvfp4QuestTensor(
            packed_values=packed_values,
            packed_block_scale=packed_block_scale,
            global_scale=global_scale.detach(),
            grad_proxy=grad_proxy,
            block_mask=block_mask,
            orig_shape=orig_shape,
            input_tensor=x,
        )


class Nvfp4QuestQuantMixin(nn.Module):
    @torch.no_grad()
    def nvfp4_quest_sync_act_global_scale(self) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size() <= 1:
            return
        modules = [
            m for m in self.modules() if isinstance(m, Nvfp4QuestQuantForActivation)
        ]
        if not modules:
            return
        packed = torch.stack([m.global_scale for m in modules])
        dist.all_reduce(packed, op=dist.ReduceOp.MAX)
        for m, synced in zip(modules, packed):
            m.global_scale.copy_(synced)
