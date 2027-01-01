import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from cdl.api.format import Format
from cdl.api.quant import QTensor, Quant
from cdl.core.ecdl2 import extended_nearest_round
from cdl.core.quest import quest_forward
from cdl.model.components.quant.block import (
    group_blocks_by_dims,
    ungroup_blocks,
)


@dataclass
class QuestTensor(QTensor):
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
class QuestBypassTensor(QTensor):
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


class QuestQuant(Quant):
    tensor: type[QuestTensor] = QuestTensor

    def __init__(
        self,
        input_shape: Sequence[int],
        block_dims: Sequence[bool],
        value_format: Format,
        block_scale_format: Format,
        block_size: int,
        threshold: float,
        scale_mode: Literal["ocp", "nvidia", "nvidia-given-global-scale"],
    ):
        super().__init__()
        if threshold < 0.0:
            raise ValueError(f"threshold must be >= 0, got {threshold!r}")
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
        self.threshold = float(threshold)
        self.bypassing = False

    def _global_scale_arg(self) -> torch.Tensor | None:
        return None

    def group_tensor_into_blocks(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[bool, ...], tuple[int, ...]]:
        return group_blocks_by_dims(x, self.block_dims, self.block_size)

    def eval_forward(self, x: torch.Tensor) -> QTensor:
        blocked_input, block_mask, orig_shape = self.group_tensor_into_blocks(x)
        value_indices, block_scale_indices, global_scale = extended_nearest_round(
            blocked_input,
            self._global_scale_arg(),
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
        value_indices, block_scale_indices, grad_proxy, global_scale = quest_forward(
            blocked_input,
            self._global_scale_arg(),
            block_mask,
            self.value_format,
            self.block_scale_format,
            self.threshold,
            self.scale_mode,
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
            return QuestBypassTensor(x)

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


class QuestQuantForActivation(QuestQuant):
    pass


class QuestQuantForWeight(QuestQuant):
    def __init__(
        self,
        weight: torch.Tensor,
        block_dims: Sequence[bool],
        value_format: Format,
        block_scale_format: Format,
        block_size: int,
        threshold: float,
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
            threshold,
            scale_mode,
        )


class QuestQuantMixin(nn.Module):
    def quest_get_weight_quant_counts(self) -> int:
        return sum(
            m.num_quantized_params
            for m in self.modules()
            if isinstance(m, QuestQuantForWeight)
        )

    def quest_get_activation_quant_counts(self) -> int:
        return sum(
            m.num_quantized_params
            for m in self.modules()
            if isinstance(m, QuestQuantForActivation)
        )
