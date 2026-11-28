import abc

import torch
from torch import nn


def gaps(level: torch.Tensor) -> torch.Tensor:
    gap = level.diff()
    gap = torch.cat([gap, gap[-1:]])
    return torch.where(gap == 0, gap.roll(1), gap)


class Format(nn.Module, abc.ABC):
    def __init__(self, level: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("level", level, persistent=False)
        self.register_buffer("gap", gaps(level), persistent=False)

    @property
    def n(self) -> int:
        return self.level.numel()

    @property
    def bits(self) -> int:
        return (self.n - 1).bit_length()

    @abc.abstractmethod
    def ordinal(self, v: torch.Tensor) -> torch.Tensor: ...

    @abc.abstractmethod
    def pack(self, i: torch.Tensor) -> torch.Tensor: ...

    def quantize(self, theta: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        i = self.ordinal(theta / q)
        return self.level[i.long()] * q

    def compand(self, v: torch.Tensor) -> torch.Tensor:
        key = self.ordinal(v)
        assert self.n - 1 <= torch.iinfo(key.dtype).max

        index = key.long()
        key_level = self.level[index]
        left = torch.where(key == 0, 0, key - 1).long()
        gap = torch.where(v >= key_level, self.gap[index], self.gap[left])
        return index.float() + (v - key_level) / gap
