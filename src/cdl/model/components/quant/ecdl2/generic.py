import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist
from torch import nn

from cdl.api.format import Format
from cdl.api.quant import QTensor, Quant
from cdl.core.ecdl2 import extended_cdl_forward, extended_nearest_round
from cdl.model.components.quant.block import (
    group_blocks_by_dims,
    ungroup_blocks,
)


@dataclass
class ExtendedCdl2Tensor(QTensor):
    value_format: Format
    value_indices: torch.Tensor
    block_scale_format: Format
    block_scale_indices: torch.Tensor
    global_scale: torch.Tensor
    grad_proxy: torch.Tensor | None
    block_mask: Sequence[bool]
    orig_shape: Sequence[int]
    input_tensor: torch.Tensor

    @property
    def shape(self) -> Sequence[int]:
        return self.orig_shape

    def dequantize(self) -> torch.Tensor:
        values = self.value_format.level[self.value_indices.long()]
        block_scale = self.block_scale_format.level[self.block_scale_indices.long()]
        global_scale = self.global_scale.to(values.dtype)
        return ungroup_blocks(
            values * block_scale * global_scale, self.block_mask, self.orig_shape
        ).to(self.input_tensor.dtype)

    def proxy(self) -> torch.Tensor | None:
        if self.grad_proxy is None:
            return None
        return ungroup_blocks(self.grad_proxy, self.block_mask, self.orig_shape)

    def source(self) -> torch.Tensor:
        return self.input_tensor


@dataclass
class ExtendedCdl2BypassTensor(QTensor):
    input_tensor: torch.Tensor

    @property
    def shape(self) -> Sequence[int]:
        return self.input_tensor.shape

    def dequantize(self) -> torch.Tensor:
        return self.input_tensor

    def proxy(self) -> torch.Tensor | None:
        return None

    def source(self) -> torch.Tensor:
        return self.input_tensor


class ExtendedCdl2Quant(Quant):
    tensor: type[ExtendedCdl2Tensor] = ExtendedCdl2Tensor

    def __init__(
        self,
        input_shape: Sequence[int],
        block_dims: Sequence[bool],
        value_format: Format,
        block_scale_format: Format,
        block_size: int,
        softness_factor: float,
        scale_mode: Literal["ocp", "nvidia", "nvidia-given-global-scale"],
    ):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.block_dims = tuple(block_dims)
        if len(self.block_dims) != len(input_shape):
            raise ValueError(
                f"expected block_dims of length {len(input_shape)}, got {len(self.block_dims)}"
            )
        self.value_format = value_format
        self.block_scale_format = block_scale_format
        self.block_size = block_size
        self.num_quantized_params = math.prod(input_shape)
        self.scale_mode = scale_mode
        self.softness_factor = softness_factor
        self.bypassing = False
        self.register_buffer("global_scale", None)

    def group_tensor_into_blocks(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[bool, ...], tuple[int, ...]]:
        return group_blocks_by_dims(x, self.block_dims, self.block_size)

    def eval_forward(self, x: torch.Tensor) -> QTensor:
        blocked_input, block_mask, orig_shape = self.group_tensor_into_blocks(x)
        value_indices, block_scale_indices, global_scale = extended_nearest_round(
            blocked_input,
            self.global_scale,
            block_mask,
            self.value_format,
            self.block_scale_format,
            self.scale_mode,
        )
        return self.tensor(
            self.value_format,
            value_indices,
            self.block_scale_format,
            block_scale_indices,
            global_scale.detach(),
            None,
            block_mask,
            orig_shape,
            x,
        )

    def training_forward(self, x: torch.Tensor) -> QTensor:
        blocked_input, block_mask, orig_shape = self.group_tensor_into_blocks(x)
        value_indices, block_scale_indices, grad_proxy, global_scale = (
            extended_cdl_forward(
                blocked_input,
                self.global_scale,
                block_mask,
                self.value_format,
                self.block_scale_format,
                self.softness_factor,
                True,
                self.scale_mode,
            )
        )
        return self.tensor(
            self.value_format,
            value_indices,
            self.block_scale_format,
            block_scale_indices,
            global_scale.detach(),
            grad_proxy,
            block_mask,
            orig_shape,
            x,
        )

    def forward(self, x: torch.Tensor) -> QTensor:
        if self.bypassing:
            return ExtendedCdl2BypassTensor(x)

        if x.ndim != len(self.input_shape):
            raise ValueError(
                f"expected input shaped like {self.input_shape}, got {tuple(x.shape)}"
            )
        for declared, actual in zip(self.input_shape, x.shape):
            if declared != 1 and declared != actual:
                raise ValueError(
                    f"expected input shaped like {self.input_shape}, got {tuple(x.shape)}"
                )

        if not self.training:
            return self.eval_forward(x)

        return self.training_forward(x)


class ExtendedCdl2QuantForActivation(ExtendedCdl2Quant):
    pass


class ExtendedCdl2QuantForWeight(ExtendedCdl2Quant):
    def __init__(
        self,
        weight: torch.Tensor,
        block_dims: Sequence[bool],
        value_format: Format,
        block_scale_format: Format,
        block_size: int,
        softness_factor: float,
        scale_mode: Literal["ocp", "nvidia"],
    ):
        if scale_mode not in ("ocp", "nvidia"):
            raise ValueError(
                f"weight quantizer only supports 'ocp' or 'nvidia' scale_mode, got {scale_mode!r}"
            )
        super().__init__(
            tuple(weight.shape),
            block_dims,
            value_format,
            block_scale_format,
            block_size,
            softness_factor,
            scale_mode,
        )


class ExtendedCdl2QuantMixin(nn.Module):
    def extended_cdl2_get_weight_quant_counts(self) -> int:
        return sum(
            m.num_quantized_params
            for m in self.modules()
            if isinstance(m, ExtendedCdl2QuantForWeight)
        )

    def extended_cdl2_get_activation_quant_counts(self) -> int:
        return sum(
            m.num_quantized_params
            for m in self.modules()
            if isinstance(m, ExtendedCdl2QuantForActivation)
        )

    @torch.no_grad()
    def extended_cdl2_sync_act_global_scale(self) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size() <= 1:
            return
        modules = [
            m
            for m in self.modules()
            if isinstance(m, ExtendedCdl2QuantForActivation)
            and m.global_scale is not None
        ]
        if not modules:
            return
        packed = torch.stack([m.global_scale for m in modules])
        dist.all_reduce(packed, op=dist.ReduceOp.MAX)
        for m, synced in zip(modules, packed):
            m.global_scale.copy_(synced)
