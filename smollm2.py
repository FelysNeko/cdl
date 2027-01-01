import argparse
import json
import logging
import math
import os
import random
import time
import uuid
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.distributed as dist
import tqdm
from liger_kernel.transformers.functional import (
    liger_fused_linear_cross_entropy,
    liger_fused_linear_jsd,
)
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoConfig, AutoModelForCausalLM, LlamaForCausalLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import LlamaAttention

from cdl.api.quant import Quant
from cdl.core.format.fp4 import E2M1SingleZero
from cdl.core.format.fp8 import E4M3, E8M0, UE4M3ExcludeZero
from cdl.corpus import build_streaming_loaders
from cdl.model.components.linear import QLinear, QLinearMixin
from cdl.model.components.quant.ccdl.generic import (
    CascadedCdlQuantForWeight,
    CascadedCdlQuantMixin,
)
from cdl.model.components.quant.ccdl.mxfp4 import (
    Mxfp4CascadedCdlQuantForActivation,
    Mxfp4CascadedCdlQuantForWeight,
)
from cdl.model.components.quant.ccdl.mxfp8 import (
    Mxfp8CascadedCdlQuantForActivation,
    Mxfp8CascadedCdlQuantForWeight,
)
from cdl.model.components.quant.ccdl.nvfp4 import (
    Nvfp4CascadedCdlQuantForActivation,
    Nvfp4CascadedCdlQuantForWeight,
)
from cdl.model.components.quant.ecdl.generic import (
    ExtendedCdlQuantForWeight,
    ExtendedCdlQuantMixin,
)
from cdl.model.components.quant.ecdl.mxfp4 import (
    Mxfp4ExtendedCdlQuantForActivation,
    Mxfp4ExtendedCdlQuantForWeight,
)
from cdl.model.components.quant.ecdl.mxfp8 import (
    Mxfp8ExtendedCdlQuantForActivation,
    Mxfp8ExtendedCdlQuantForWeight,
)
from cdl.model.components.quant.ecdl.nvfp4 import (
    Nvfp4ExtendedCdlQuantForActivation,
    Nvfp4ExtendedCdlQuantForWeight,
)
from cdl.model.components.quant.ecdl2.generic import (
    ExtendedCdl2QuantForActivation,
    ExtendedCdl2QuantMixin,
)
from cdl.model.components.quant.ecdl2.mxfp4 import (
    Mxfp4ExtendedCdl2QuantForActivation,
    Mxfp4ExtendedCdl2QuantForWeight,
)
from cdl.model.components.quant.ecdl2.nvfp4 import (
    Nvfp4ExtendedCdl2QuantForActivation,
    Nvfp4ExtendedCdl2QuantForWeight,
)
from cdl.model.components.quant.identity.generic import IdentityQuant
from cdl.model.components.quant.quest.generic import QuestQuantMixin
from cdl.model.components.quant.quest.mxfp4 import (
    Mxfp4QuestQuantForActivation,
    Mxfp4QuestQuantForWeight,
)
from cdl.model.components.quant.quest.nvfp4 import (
    Nvfp4QuestQuantForActivation,
    Nvfp4QuestQuantForWeight,
    Nvfp4QuestQuantMixin,
)
from cdl.model.components.quant.ste.generic import (
    SteQuant,
    SteQuantForActivation,
    SteQuantForWeight,
)
from cdl.model.components.quant.ste.nvfp4 import (
    Nvfp4SteQuantForActivation,
    Nvfp4SteQuantMixin,
)

logger = logging.getLogger(__name__)

MODEL_DTYPE = torch.bfloat16
KERNEL_VARIANTS = ("torch", "triton")
BACKEND_VARIANTS = ("native", "nvfp4", "mxfp4", "mxfp8")
STE_FORMAT_VARIANTS = ("nvfp4", "nvfp4-causal", "mxfp4", "mxfp8")
LR_DECAY_VARIANTS = ("constant", "cosine", "wsd")
COMPILE_MODES = (
    "auto",
    "default",
    "reduce-overhead",
    "cudagraph",
    "max-autotune-no-cudagraphs",
)
KV_QUANT_ATTN_NAME = "cdl_kv_quant_sdpa"


@dataclass(frozen=True)
class QuantVariantSpec:
    family: Literal["ccdl", "ecdl", "ecdl2", "quest"]
    block_size: int
    theta_format: type
    q_format: type | None
    act_cls: type
    weight_cls: type


QUANT_SPEC_MAP: dict[str, QuantVariantSpec] = {
    "nvfp4_ccdl": QuantVariantSpec(
        "ccdl",
        16,
        E2M1SingleZero,
        UE4M3ExcludeZero,
        Nvfp4CascadedCdlQuantForActivation,
        Nvfp4CascadedCdlQuantForWeight,
    ),
    "mxfp4_ccdl": QuantVariantSpec(
        "ccdl",
        32,
        E2M1SingleZero,
        E8M0,
        Mxfp4CascadedCdlQuantForActivation,
        Mxfp4CascadedCdlQuantForWeight,
    ),
    "mxfp8_ccdl": QuantVariantSpec(
        "ccdl",
        32,
        E4M3,
        E8M0,
        Mxfp8CascadedCdlQuantForActivation,
        Mxfp8CascadedCdlQuantForWeight,
    ),
    "nvfp4_ecdl": QuantVariantSpec(
        "ecdl",
        16,
        E2M1SingleZero,
        None,
        Nvfp4ExtendedCdlQuantForActivation,
        Nvfp4ExtendedCdlQuantForWeight,
    ),
    "mxfp4_ecdl": QuantVariantSpec(
        "ecdl",
        32,
        E2M1SingleZero,
        None,
        Mxfp4ExtendedCdlQuantForActivation,
        Mxfp4ExtendedCdlQuantForWeight,
    ),
    "mxfp8_ecdl": QuantVariantSpec(
        "ecdl",
        32,
        E4M3,
        None,
        Mxfp8ExtendedCdlQuantForActivation,
        Mxfp8ExtendedCdlQuantForWeight,
    ),
    "nvfp4_ecdl2": QuantVariantSpec(
        "ecdl2",
        16,
        E2M1SingleZero,
        None,
        Nvfp4ExtendedCdl2QuantForActivation,
        Nvfp4ExtendedCdl2QuantForWeight,
    ),
    "mxfp4_ecdl2": QuantVariantSpec(
        "ecdl2",
        32,
        E2M1SingleZero,
        None,
        Mxfp4ExtendedCdl2QuantForActivation,
        Mxfp4ExtendedCdl2QuantForWeight,
    ),
    "nvfp4_quest": QuantVariantSpec(
        "quest",
        16,
        E2M1SingleZero,
        None,
        Nvfp4QuestQuantForActivation,
        Nvfp4QuestQuantForWeight,
    ),
    "mxfp4_quest": QuantVariantSpec(
        "quest",
        32,
        E2M1SingleZero,
        None,
        Mxfp4QuestQuantForActivation,
        Mxfp4QuestQuantForWeight,
    ),
}

QUANT_VARIANTS = ("none", "ste", *QUANT_SPEC_MAP)

type MasterPairs = list[tuple[nn.Parameter, nn.Parameter]]


@dataclass
class ModelConfig:
    model_id: str = "HuggingFaceTB/SmolLM2-135M"
    from_scratch: bool = False
    quant_targets: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    activation: str = "nvfp4_ecdl"
    weight: str = "nvfp4_ecdl"
    kv: str = "nvfp4_ecdl"
    weight_kappa: float = 64.0
    weight_kappa_end: float | None = None
    weight_kappa_bwd: float | None = 2.0
    weight_q_kappa_bwd: float | None = None
    activation_kappa: float = 16.0
    activation_kappa_bwd: float | None = 2.0
    activation_q_kappa_bwd: float | None = None
    activation_global_scale_momentum: float | None = None
    kv_kappa: float = 16.0
    kv_kappa_bwd: float | None = 2.0
    kv_q_kappa_bwd: float | None = None
    block_size: int = 16
    weight_block_2d: bool = True
    low_precision_backward: bool = True
    skip_last_layers: int = 0
    kernel: str = "triton"
    backend: str = "nvfp4"
    ste_format: str | None = None
    quest_threshold: float = 1.0
    use_lora: bool = False
    freeze_base: bool = False
    train_head: bool = False
    lora_r: int = 16
    lora_alpha: int = 32

    def validate(self) -> None:
        if self.kernel not in KERNEL_VARIANTS:
            raise ValueError(f"unknown kernel {self.kernel!r}")
        if self.backend not in BACKEND_VARIANTS:
            raise ValueError(f"unknown backend {self.backend!r}")
        if self.ste_format is not None and self.ste_format not in STE_FORMAT_VARIANTS:
            raise ValueError(f"unknown ste_format {self.ste_format!r}")
        if self.activation not in QUANT_VARIANTS:
            raise ValueError(f"unknown activation variant {self.activation!r}")
        if self.weight not in QUANT_VARIANTS:
            raise ValueError(f"unknown weight variant {self.weight!r}")
        if self.kv not in QUANT_VARIANTS:
            raise ValueError(f"unknown kv variant {self.kv!r}")

        formats = infer_quant_formats(self)
        if len(formats) > 1:
            raise ValueError(
                f"mixed quantization formats are not allowed: {sorted(formats)}"
            )

        uses_ste = any(v == "ste" for v in (self.activation, self.weight, self.kv))
        if uses_ste and not formats and self.block_size != 16:
            raise ValueError(
                f"ste with backend={self.backend!r} and block_size={self.block_size} requires explicit ste_format (no nvfp4 fallback)"
            )

        uses_mx = any(fmt.startswith("mxfp") for fmt in formats)
        required_block = 32 if uses_mx else 16
        if self.block_size != required_block:
            raise ValueError(
                f"block_size must be {required_block} for this variant/backend combo"
            )

        for role, variant, k_bwd, qk_bwd in (
            ("weight", self.weight, self.weight_kappa_bwd, self.weight_q_kappa_bwd),
            (
                "activation",
                self.activation,
                self.activation_kappa_bwd,
                self.activation_q_kappa_bwd,
            ),
            ("kv", self.kv, self.kv_kappa_bwd, self.kv_q_kappa_bwd),
        ):
            if k_bwd is not None and not variant.endswith(("_ccdl", "_ecdl", "_ecdl2")):
                raise ValueError(
                    f"{role}_kappa_bwd is only supported for *_ccdl, *_ecdl, or *_ecdl2 {role} variants, got {variant!r}"
                )
            if variant.endswith("_ecdl2") and (k_bwd is None or k_bwd <= 0):
                raise ValueError(
                    f"{role}_kappa_bwd must be > 0 for *_ecdl2 {role} variants, got {k_bwd!r}"
                )
            if qk_bwd is not None and not variant.endswith("_ccdl"):
                raise ValueError(
                    f"{role}_q_kappa_bwd is only supported for *_ccdl {role} variants, got {variant!r}"
                )
        if self.low_precision_backward and self.backend != "nvfp4":
            raise ValueError(
                f"low_precision_backward is only supported for backend='nvfp4', got {self.backend!r}"
            )
        if self.weight_kappa <= 0:
            raise ValueError(f"weight_kappa must be > 0, got {self.weight_kappa}")
        if self.quest_threshold < 0:
            raise ValueError(
                f"quest_threshold must be >= 0, got {self.quest_threshold}"
            )
        needs_nvfp4_gs_momentum = (
            "nvfp4_ecdl2" in (self.activation, self.kv)
            or "nvfp4_quest" in (self.activation, self.kv)
            or (
                "ste" in (self.activation, self.kv)
                and self.ste_format == "nvfp4-causal"
            )
        )
        if needs_nvfp4_gs_momentum and (
            self.activation_global_scale_momentum is None
            or not (0.0 <= self.activation_global_scale_momentum <= 1.0)
        ):
            raise ValueError(
                f"activation_global_scale_momentum must be in [0, 1] for nvfp4 activation quantizers, got {self.activation_global_scale_momentum!r}"
            )
        if self.weight_kappa_end is not None:
            if not self.weight.endswith(("_ccdl", "_ecdl")):
                raise ValueError(
                    f"weight_kappa_end is only supported for *_ccdl or *_ecdl weight variants, got {self.weight!r}"
                )
            if self.weight_kappa_end < self.weight_kappa:
                raise ValueError(
                    f"weight_kappa_end ({self.weight_kappa_end}) must be >= weight_kappa ({self.weight_kappa})"
                )
        if self.skip_last_layers < 0:
            raise ValueError(
                f"skip_last_layers must be >= 0, got {self.skip_last_layers}"
            )
        if self.from_scratch and (self.use_lora or self.freeze_base):
            raise ValueError(
                "from_scratch cannot be combined with use_lora or freeze_base"
            )


@dataclass
class DataConfig:
    seed: int = 0
    seq_len: int = 1024
    batch_size: int = 8
    num_test_blocks: int = 64
    num_calib_blocks: int = 8
    max_cache_size: str | None = "25GB"
    max_pre_download: int = 2


@dataclass
class TrainingConfig:
    epochs: int = 1
    max_steps: int = 4000
    grad_accum_steps: int = 2
    learning_rate: float = 2e-4
    warmup_steps: int = 200
    weight_decay: float = 0.01
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    grad_clip: float = 1.0
    train_alpha: bool = False
    quant_adamw_lr: float = 3e-4
    gradient_checkpointing: bool = False
    lr_decay: str = "cosine"
    min_lr_ratio: float = 0.1
    decay_steps: int = 0
    save_every_iters: int = 500
    kl_distill: bool = False

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}"
            )
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.decay_steps < 0:
            raise ValueError(f"decay_steps must be >= 0, got {self.decay_steps}")
        if self.lr_decay not in LR_DECAY_VARIANTS:
            raise ValueError(f"unknown lr_decay {self.lr_decay!r}")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if self.lr_decay == "wsd":
            if self.decay_steps <= 0:
                raise ValueError("wsd lr_decay requires decay_steps > 0")
            if self.max_steps <= 0:
                raise ValueError("wsd lr_decay requires max_steps > 0")
            if self.warmup_steps + self.decay_steps > self.max_steps:
                raise ValueError(
                    f"warmup_steps ({self.warmup_steps}) + decay_steps ({self.decay_steps}) must be <= max_steps ({self.max_steps})"
                )


@dataclass
class LoggingConfig:
    log_every_steps: int = 10
    eval_every_iters: int = 500


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        self.model.validate()
        self.train.validate()
        if self.model.from_scratch and self.train.kl_distill:
            raise ValueError("kl_distill cannot be used with from_scratch")


def load_config(yaml_path: Path | str) -> Config:
    raw = OmegaConf.load(yaml_path)
    schema = OmegaConf.structured(Config)
    return OmegaConf.to_object(OmegaConf.merge(schema, raw))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--config", type=Path)
    group.add_argument("--resume", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", choices=COMPILE_MODES, default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-name", type=str)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@dataclass(frozen=True)
class DistContext:
    device: torch.device
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_distributed: bool = False

    @property
    def is_global_zero(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.is_distributed:
            dist.barrier()

    def broadcast_str(self, value: str, src: int = 0) -> str:
        if not self.is_distributed:
            return value
        obj_list = [value]
        dist.broadcast_object_list(obj_list, src=src)
        return str(obj_list[0])

    def all_reduce_max(self, value: float) -> float:
        if not self.is_distributed:
            return value
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())

    def destroy(self) -> None:
        if self.is_distributed and dist.is_initialized():
            dist.destroy_process_group()


def init_distributed(device_arg: str) -> DistContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and "RANK" not in os.environ:
        raise RuntimeError(
            "WORLD_SIZE > 1 requires torchrun (RANK/LOCAL_RANK/WORLD_SIZE must be set)"
        )

    if device_arg == "cpu":
        device = torch.device("cpu")
        backend = "gloo"
    elif device_arg.startswith("cuda:"):
        if world_size > 1:
            raise ValueError(
                f"--device {device_arg!r} cannot be used with multi-process torchrun; use CUDA_VISIBLE_DEVICES instead"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA requested ({device_arg}) but not available")
        device = torch.device(device_arg)
        torch.cuda.set_device(device)
        backend = "nccl"
    elif device_arg in ("auto", "cuda"):
        if torch.cuda.is_available():
            device = torch.device("cuda", local_rank if world_size > 1 else 0)
            torch.cuda.set_device(device)
            backend = "nccl"
        elif device_arg == "cuda":
            raise RuntimeError("CUDA requested but not available")
        else:
            device = torch.device("cpu")
            backend = "gloo"
    else:
        raise ValueError(f"Unsupported --device {device_arg!r}")

    is_distributed = world_size > 1
    if is_distributed:
        init_kwargs: dict[str, object] = {"backend": backend}
        if device.type == "cuda":
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)

    return DistContext(
        device=device,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_distributed=is_distributed,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_ddp(module: nn.Module, dist_ctx: DistContext) -> nn.Module:
    if not dist_ctx.is_distributed:
        return module
    device_ids = [dist_ctx.local_rank] if dist_ctx.device.type == "cuda" else None
    return DistributedDataParallel(module, device_ids=device_ids)


def resolve_settings(args: argparse.Namespace, dist_ctx: DistContext) -> tuple[Path, Config]:
    if args.resume:
        resume_path: Path = args.resume.expanduser()
        resume_dir = resume_path.parent if resume_path.is_file() else resume_path
        yaml_path = resume_dir / "config.yaml"
        if dist_ctx.is_global_zero:
            logger.info(f"using {yaml_path} as config file")
        return resume_dir, load_config(yaml_path)

    if args.config is not None:
        cfg = load_config(args.config)
    elif Path("config.yaml").is_file():
        cfg = load_config("config.yaml")
    else:
        cfg = Config()

    output_dir = (args.output_dir or Path("output")).expanduser()
    if dist_ctx.is_global_zero:
        run_name = (
            args.run_name
            or f"{time.strftime('%Y-%m-%dT%H-%M-%S')}-{uuid.uuid4().hex[:6]}"
        )
        output_dir = output_dir / run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"setting output directory to {output_dir}")
        OmegaConf.save(OmegaConf.structured(cfg), output_dir / "config.yaml")
        with open(output_dir / "args.json", "w", encoding="utf-8") as f:
            json.dump(vars(args).copy(), f, indent=2, default=str)
    output_dir = Path(dist_ctx.broadcast_str(str(output_dir), src=0))
    return output_dir, cfg


def infer_quant_formats(cfg: ModelConfig) -> set[str]:
    formats: set[str] = set()
    if cfg.backend != "native":
        formats.add(cfg.backend)
    if cfg.ste_format is not None:
        formats.add("nvfp4" if cfg.ste_format == "nvfp4-causal" else cfg.ste_format)
    for variant in (cfg.activation, cfg.weight, cfg.kv):
        if variant in QUANT_SPEC_MAP:
            formats.add(variant.split("_", 1)[0])
    return formats


def ste_simulation(cfg: ModelConfig) -> str:
    formats = infer_quant_formats(cfg)
    if len(formats) > 1:
        raise ValueError(f"ambiguous STE simulation format: {sorted(formats)}")
    if len(formats) == 1:
        return next(iter(formats))
    if cfg.block_size == 16:
        return "nvfp4"
    raise ValueError(
        f"cannot infer STE format for backend={cfg.backend!r}, block_size={cfg.block_size}; set ste_format explicitly"
    )


def build_input_quant(
    variant: str,
    input_shape: Sequence[int],
    kappa_forward: float,
    kappa_backward: float | None,
    q_kappa_backward: float | None,
    cfg: ModelConfig,
) -> Quant:
    if variant == "none":
        return IdentityQuant()
    if variant == "ste":
        if cfg.ste_format == "nvfp4-causal":
            assert cfg.activation_global_scale_momentum is not None
            return Nvfp4SteQuantForActivation(cfg.activation_global_scale_momentum)
        return SteQuantForActivation(ste_simulation(cfg))
    spec = QUANT_SPEC_MAP[variant]
    block_dims = (False,) * (len(input_shape) - 1) + (True,)
    if spec.family == "quest":
        if spec.act_cls is Nvfp4QuestQuantForActivation:
            assert cfg.activation_global_scale_momentum is not None
            return spec.act_cls(
                input_shape,
                block_dims,
                global_scale_momentum=cfg.activation_global_scale_momentum,
                threshold=cfg.quest_threshold,
                kernel=cfg.kernel,
            )
        return spec.act_cls(
            input_shape,
            block_dims,
            threshold=cfg.quest_threshold,
            kernel=cfg.kernel,
        )
    if spec.family == "ccdl":
        return spec.act_cls(
            tuple(input_shape),
            block_dims,
            kappa_forward=kappa_forward,
            theta_kappa_backward=kappa_backward,
            q_kappa_backward=q_kappa_backward,
            kernel=cfg.kernel,
        )
    if spec.family == "ecdl2":
        assert kappa_backward is not None
        if spec.act_cls is Nvfp4ExtendedCdl2QuantForActivation:
            assert cfg.activation_global_scale_momentum is not None
            return spec.act_cls(
                input_shape,
                block_dims,
                softness_factor=kappa_backward,
                global_scale_momentum=cfg.activation_global_scale_momentum,
                kernel=cfg.kernel,
            )
        return spec.act_cls(
            input_shape,
            block_dims,
            softness_factor=kappa_backward,
            kernel=cfg.kernel,
        )
    return spec.act_cls(
        input_shape,
        block_dims,
        kappa_forward=kappa_forward,
        kappa_backward=kappa_backward,
        kernel=cfg.kernel,
    )


def fake_quant(x: torch.Tensor, quant: Quant) -> torch.Tensor:
    q = quant(x.contiguous())
    fp_x = q.dequantize()
    proxy = q.proxy()
    if proxy is not None:
        return proxy + (fp_x - proxy).detach()
    return fp_x


def kv_quant_sdpa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    k_quant = getattr(module, "k_quant", None)
    if k_quant is not None:
        key = fake_quant(key, k_quant)
    v_quant = getattr(module, "v_quant", None)
    if v_quant is not None:
        value = fake_quant(value, v_quant)
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )


def build_weight_quant(cfg: ModelConfig, weight: torch.Tensor):
    if cfg.weight == "none":
        return IdentityQuant()
    if cfg.weight == "ste":
        return SteQuantForWeight(ste_simulation(cfg), cfg.weight_block_2d)
    spec = QUANT_SPEC_MAP[cfg.weight]
    block_dims = (
        (True, True) if cfg.weight_block_2d else (False,) * (weight.ndim - 1) + (True,)
    )
    if spec.family == "quest":
        return spec.weight_cls(
            weight,
            block_dims,
            threshold=cfg.quest_threshold,
            kernel=cfg.kernel,
        )
    if spec.family == "ccdl":
        return spec.weight_cls(
            weight,
            block_dims,
            kappa_forward=cfg.weight_kappa,
            theta_kappa_backward=cfg.weight_kappa_bwd,
            q_kappa_backward=cfg.weight_q_kappa_bwd,
            kernel=cfg.kernel,
        )
    if spec.family == "ecdl2":
        assert cfg.weight_kappa_bwd is not None
        return spec.weight_cls(
            weight,
            block_dims,
            softness_factor=cfg.weight_kappa_bwd,
            kernel=cfg.kernel,
        )
    return spec.weight_cls(
        weight,
        block_dims,
        kappa_forward=cfg.weight_kappa,
        kappa_backward=cfg.weight_kappa_bwd,
        kernel=cfg.kernel,
    )


class ModelController(
    QLinearMixin,
    CascadedCdlQuantMixin,
    ExtendedCdlQuantMixin,
    ExtendedCdl2QuantMixin,
    QuestQuantMixin,
    Nvfp4QuestQuantMixin,
    Nvfp4SteQuantMixin,
):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        *args,
        compute_loss: bool = False,
        teacher: nn.Module | None = None,
        **kwargs,
    ):
        if compute_loss:
            input_ids = args[0]
            return (
                kl_lm_loss(self.model, teacher, input_ids)
                if teacher is not None
                else lm_loss(self.model, input_ids)
            )
        return self.model(*args, **kwargs)

    @torch.no_grad()
    def apply_quant(self, cfg: ModelConfig) -> None:
        skip_modules: set[int] = set()
        if cfg.skip_last_layers > 0:
            layers = self.model.model.layers
            for layer in layers[max(len(layers) - cfg.skip_last_layers, 0) :]:
                skip_modules.update(id(m) for m in layer.modules())

        targets = set(cfg.quant_targets)
        for name, module in list(self.named_modules()):
            if id(module) in skip_modules:
                continue
            parent_name, _, leaf = name.rpartition(".")
            if leaf not in targets or not isinstance(module, nn.Linear):
                continue
            parent = self.get_submodule(parent_name) if parent_name else self
            qlinear = QLinear.from_linear(module)
            if cfg.use_lora:
                qlinear.set_lora(cfg.lora_r, cfg.lora_alpha)
            qlinear.set_activation_quant(
                build_input_quant(
                    cfg.activation,
                    (1, qlinear.in_features),
                    cfg.activation_kappa,
                    cfg.activation_kappa_bwd,
                    cfg.activation_q_kappa_bwd,
                    cfg,
                )
            )
            qlinear.set_weight_quant(build_weight_quant(cfg, qlinear.weight))
            setattr(parent, leaf, qlinear)

        if cfg.kv != "none":
            if KV_QUANT_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
                ALL_ATTENTION_FUNCTIONS.register(
                    KV_QUANT_ATTN_NAME, kv_quant_sdpa_attention_forward
                )
            self.model.config._attn_implementation = KV_QUANT_ATTN_NAME
            for module in self.modules():
                if id(module) in skip_modules or not isinstance(module, LlamaAttention):
                    continue
                kv_shape = (1, module.config.num_key_value_heads, 1, module.head_dim)
                module.k_quant = build_input_quant(
                    cfg.kv,
                    kv_shape,
                    cfg.kv_kappa,
                    cfg.kv_kappa_bwd,
                    cfg.kv_q_kappa_bwd,
                    cfg,
                )
                module.v_quant = build_input_quant(
                    cfg.kv,
                    kv_shape,
                    cfg.kv_kappa,
                    cfg.kv_kappa_bwd,
                    cfg.kv_q_kappa_bwd,
                    cfg,
                )
                module.config._attn_implementation = KV_QUANT_ATTN_NAME

        formats = infer_quant_formats(cfg)
        if len(formats) == 1:
            expected_fmt = next(iter(formats))
            for m in self.modules():
                if (
                    isinstance(m, SteQuant)
                    and m.simulation is not None
                    and m.simulation != expected_fmt
                ):
                    raise RuntimeError(
                        f"SteQuant simulation mismatch: expected {expected_fmt!r}, got {m.simulation!r}"
                    )

    def quant_stats(self) -> dict[str, float]:
        out = self.cascaded_cdl_quant_stats()
        for name, m in self.named_modules():
            if (
                isinstance(
                    m,
                    (
                        ExtendedCdl2QuantForActivation,
                        Nvfp4QuestQuantForActivation,
                        Nvfp4SteQuantForActivation,
                    ),
                )
                and m.global_scale is not None
            ):
                name = name.removeprefix("_orig_mod.")
                out[f"{name}.global_scale"] = m.global_scale.detach().item()
        return out

    def weight_quant_counts(self) -> int:
        return (
            self.cascaded_cdl_get_weight_quant_counts()
            + self.extended_cdl_get_weight_quant_counts()
            + self.extended_cdl2_get_weight_quant_counts()
            + self.quest_get_weight_quant_counts()
        )

    def activation_quant_counts(self) -> int:
        return (
            self.cascaded_cdl_get_activation_quant_counts()
            + self.extended_cdl_get_activation_quant_counts()
            + self.extended_cdl2_get_activation_quant_counts()
        )

    def quant_param_groups(self, cfg: TrainingConfig) -> tuple[list[dict], set[int]]:
        cascaded_groups, cascaded_params = self.cascaded_cdl_get_param_groups(
            cfg.quant_adamw_lr, cfg.train_alpha
        )
        groups = list(cascaded_groups)
        param_ids = {id(p) for p in cascaded_params}
        return groups, param_ids


def unwrap_controller(module: nn.Module) -> ModelController:
    while hasattr(module, "module"):
        module = module.module
    return module  # type: ignore[return-value]


def untie_and_freeze(
    model: LlamaForCausalLM, *, freeze_all: bool = True, train_head: bool = True
) -> None:
    embed = model.get_input_embeddings()
    head = model.lm_head
    if head.weight is embed.weight:
        head.weight = nn.Parameter(embed.weight.detach().clone())

    model.requires_grad_(not freeze_all)
    if train_head:
        head.weight.requires_grad_(True)


def build_model(cfg: ModelConfig, device: torch.device) -> LlamaForCausalLM:
    if cfg.from_scratch:
        hf_config = AutoConfig.from_pretrained(cfg.model_id)
        with torch.device(device):
            return AutoModelForCausalLM.from_config(hf_config, dtype=MODEL_DTYPE)

    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=MODEL_DTYPE).to(
        device
    )
    untie_and_freeze(
        model,
        freeze_all=cfg.use_lora or cfg.freeze_base,
        train_head=not cfg.use_lora and cfg.train_head,
    )
    return model


def build_controller(
    model: LlamaForCausalLM,
    cfg: ModelConfig,
    device: torch.device,
    calib_blocks: torch.Tensor,
    *,
    gradient_checkpointing: bool = False,
) -> ModelController:
    controller = ModelController(model)
    controller.apply_quant(cfg)
    controller.to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    init_activation_q(
        controller,
        calib_blocks,
        device,
        cfg.backend,
        cfg.low_precision_backward,
    )
    return controller


def init_activation_q(
    controller: ModelController,
    calib_blocks: torch.Tensor,
    device: torch.device,
    backend: str = "nvfp4",
    low_precision_backward: bool = False,
) -> None:
    controller.q_linear_switch_backend("native", False)
    samples = [block.unsqueeze(0).to(device) for block in calib_blocks]
    controller.cascaded_cdl_init_act_q_pass(iter(samples))
    controller.q_linear_switch_backend(backend, low_precision_backward)

    for key, value in controller.quant_stats().items():
        logger.info(f"{key} = {value}")


def log_trainable_census(controller: ModelController, model: nn.Module) -> None:
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"trainable {n_trainable / 1e6:.3f}M params")
    logger.info(f"quantized weight elements {controller.weight_quant_counts():,}")
    logger.info(
        f"quantized activation elements {controller.activation_quant_counts():,}"
    )


def build_loaders(
    cfg: DataConfig, workers: int
) -> tuple[DataLoader, DataLoader, torch.Tensor]:
    return build_streaming_loaders(
        seq_len=cfg.seq_len,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        num_test_blocks=cfg.num_test_blocks,
        num_calib_blocks=cfg.num_calib_blocks,
        max_cache_size=cfg.max_cache_size,
        max_pre_download=cfg.max_pre_download,
        workers=workers,
    )


def loader_num_batches(loader: DataLoader) -> int | None:
    try:
        return len(loader)
    except TypeError:
        return None


def get_wsd_decay_start(cfg: TrainingConfig) -> int | None:
    if (
        cfg.lr_decay == "wsd"
        and cfg.decay_steps > 0
        and cfg.max_steps > cfg.warmup_steps
    ):
        return max(cfg.warmup_steps, cfg.max_steps - cfg.decay_steps)
    return None


def build_optimizer(
    controller: ModelController, model: nn.Module, cfg: TrainingConfig
) -> tuple[
    torch.optim.Optimizer,
    torch.optim.lr_scheduler.LambdaLR,
    MasterPairs,
]:
    quant_groups, quant_param_ids = controller.quant_param_groups(cfg)

    master_pairs: MasterPairs = []

    def opt_param(p: nn.Parameter) -> nn.Parameter:
        if p.dtype != torch.float32:
            master = nn.Parameter(p.detach().float().clone())
            master_pairs.append((p, master))
            return master
        return p

    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad or id(p) in quant_param_ids:
            continue
        target = no_decay if p.ndim <= 1 else decay
        target.append(opt_param(p))

    param_groups = [
        {"params": decay, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "lr": cfg.learning_rate, "weight_decay": 0.0},
        *[
            {**group, "params": [opt_param(p) for p in group["params"]]}
            for group in quant_groups
        ],
    ]
    param_groups = [g for g in param_groups if g["params"]]
    if not param_groups:
        raise ValueError("no trainable parameters")

    optimizer = torch.optim.AdamW(param_groups, betas=tuple(cfg.betas))

    decay_start = get_wsd_decay_start(cfg)

    def lr_lambda(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.lr_decay == "cosine" and cfg.max_steps > cfg.warmup_steps:
            progress = min(
                1.0, (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
            )
            return cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (
                1.0 + math.cos(math.pi * progress)
            )
        if decay_start is not None:
            if step < decay_start:
                return 1.0
            progress = min(
                1.0, (step - decay_start) / max(cfg.max_steps - decay_start, 1)
            )
            return 1.0 - (1.0 - cfg.min_lr_ratio) * progress
        return 1.0

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, lr_scheduler, master_pairs


@torch.no_grad()
def sync_master_from_model(master_pairs: MasterPairs) -> None:
    for model_p, master_p in master_pairs:
        master_p.data.copy_(model_p.data)


def zero_grads(trainable: list[nn.Parameter], *, set_to_none: bool) -> None:
    for p in trainable:
        if set_to_none:
            p.grad = None
        elif p.grad is not None:
            p.grad.zero_()


def step_optimizer(
    trainable: list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LambdaLR,
    master_pairs: MasterPairs,
    grad_clip: float,
) -> torch.Tensor:
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
    with torch.no_grad():
        for model_p, master_p in master_pairs:
            if model_p.grad is not None:
                if master_p.grad is None:
                    master_p.grad = torch.empty_like(master_p)
                master_p.grad.copy_(model_p.grad)
        optimizer.step()
        for model_p, master_p in master_pairs:
            model_p.data.copy_(master_p.data)
    lr_scheduler.step()
    return grad_norm


def lm_loss(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    inputs, targets = input_ids[:, :-1], input_ids[:, 1:]
    hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state
    if hidden.device.type != "cuda":
        logits = nn.functional.linear(hidden, model.lm_head.weight, model.lm_head.bias)
        return nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets.reshape(-1),
            reduction="mean",
        )
    return liger_fused_linear_cross_entropy(
        hidden.reshape(-1, hidden.shape[-1]),
        model.lm_head.weight,
        targets.reshape(-1),
        bias=model.lm_head.bias,
        reduction="mean",
    )


def kl_lm_loss(
    student: nn.Module, teacher: nn.Module, input_ids: torch.Tensor
) -> torch.Tensor:
    inputs = input_ids[:, :-1]
    student_hidden = student.model(input_ids=inputs, use_cache=False).last_hidden_state
    with torch.no_grad():
        teacher_hidden = teacher.model(
            input_ids=inputs, use_cache=False
        ).last_hidden_state
    return liger_fused_linear_jsd(
        student_hidden.reshape(-1, student_hidden.shape[-1]),
        student.lm_head.weight,
        teacher_hidden.reshape(-1, teacher_hidden.shape[-1]),
        teacher.lm_head.weight,
        jsd_beta=0.0,
        temperature=1.0,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.compiler.set_stance("force_eager"):
        for input_ids in loader:
            input_ids = input_ids.to(device)
            loss = lm_loss(model, input_ids)
            tokens = input_ids.numel() - input_ids.shape[0]
            total_loss += loss.item() * tokens
            total_tokens += tokens
    model.train(was_training)
    return math.exp(total_loss / total_tokens)


def run_eval(
    dist_ctx: DistContext,
    controller: ModelController,
    loader: DataLoader,
    writer: SummaryWriter | None,
    step: int,
    tag: str,
) -> None:
    if dist_ctx.is_global_zero:
        ppl = evaluate(controller.model, loader, dist_ctx.device)
        logger.info(f"{tag}: test ppl {ppl:.2f}")
        if writer is not None:
            writer.add_scalar("eval/ppl", ppl, step)
            writer.flush()
    dist_ctx.barrier()


def resolve_compile_mode(model: nn.Module, mode: str | None = None) -> str:
    if mode is None or mode == "auto":
        use_ckpt = (
            model.is_activation_checkpointing
            if hasattr(model, "is_activation_checkpointing")
            else getattr(model, "is_gradient_checkpointing", False)
        )
        return "default" if use_ckpt else "reduce-overhead"
    if mode == "cudagraph":
        return "reduce-overhead"
    return mode


def compile_model(model: nn.Module, *, mode: str | None = None) -> nn.Module:
    torch._dynamo.config.cache_size_limit = 128
    # Avoid DDPOptimizer splitting decoder layers across 0-stride carrier proxies.
    torch._dynamo.config.optimize_ddp = False

    device = next(model.parameters()).device
    if device.type == "cuda":
        was_training = model.training
        model.train()
        loss = lm_loss(model, torch.zeros((1, 129), dtype=torch.long, device=device))
        if loss.requires_grad:
            loss.backward()
        model.zero_grad(set_to_none=True)
        for name, buf in model.named_buffers():
            if name.endswith("kernel_seed"):
                buf.zero_()
        model.train(was_training)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    layers = model.model.layers
    resolved = resolve_compile_mode(model, mode)
    for layer in layers:
        layer.compile(dynamic=False, mode=resolved)
    logger.info(
        f"torch.compile enabled on {len(layers)} decoder layers (mode={resolved})"
    )
    return model


def log_train_step(
    writer: SummaryWriter,
    controller: ModelController,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    step: int,
    loss: torch.Tensor,
    grad_norm: torch.Tensor,
) -> None:
    writer.add_scalar("train/loss", loss.item(), step)
    writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
    writer.add_scalar("train/grad_norm", grad_norm.item(), step)
    for key, value in controller.quant_stats().items():
        writer.add_scalar(f"quant/{key}", value, step)
    if device.type == "cuda":
        writer.add_scalar(
            "cuda/mem_peak_gb",
            torch.cuda.max_memory_allocated() / 2**30,
            step,
        )
        torch.cuda.reset_peak_memory_stats()


def init_grad_buffers_if_accum(trainable: list[nn.Parameter], grad_accum: int) -> None:
    if grad_accum <= 1:
        return
    for p in trainable:
        if p.grad is None:
            p.grad = torch.zeros_like(p)


def anneal_weight_kappa(
    controller: ModelController, cfg: Config, step: int, total_steps: int
) -> None:
    if cfg.model.weight_kappa_end is None:
        return
    frac = min(max(step / max(total_steps - 1, 1), 0.0), 1.0)
    log_k = math.log(cfg.model.weight_kappa) + frac * (
        math.log(cfg.model.weight_kappa_end) - math.log(cfg.model.weight_kappa)
    )
    k = math.exp(log_k)
    for m in controller.model.modules():
        if isinstance(m, ExtendedCdlQuantForWeight):
            m.kappa_forward = k
        elif isinstance(m, CascadedCdlQuantForWeight):
            m.theta_kappa = k
            m.q_kappa = k


def save_ckpt(
    dist_ctx: DistContext,
    path: Path,
    controller: ModelController,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LambdaLR,
    train_loader: DataLoader,
    epoch: int,
    global_step: int,
) -> None:
    if dist_ctx.is_global_zero:
        model_state = {
            k.replace("._orig_mod.", "."): v for k, v in controller.state_dict().items()
        }
        state = {
            "model": model_state,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "train_loader": train_loader.state_dict()
            if hasattr(train_loader, "state_dict")
            else None,
            "epoch": epoch,
            "global_step": global_step,
        }
        tmp_path = path.with_name(f"{path.name}.tmp")
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
        logger.info(f"checkpoint saved to {path}")
    dist_ctx.barrier()


def run_training(
    dist_ctx: DistContext,
    run_model: nn.Module,
    controller: ModelController,
    train_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LambdaLR,
    writer: SummaryWriter | None,
    cfg: Config,
    output_dir: Path,
    start_epoch: int,
    start_step: int,
    master_pairs: MasterPairs,
    teacher_model: nn.Module | None = None,
) -> int:
    if cfg.train.max_steps and start_step >= cfg.train.max_steps:
        return start_step

    trainable = [p for p in controller.model.parameters() if p.requires_grad]
    grad_accum = cfg.train.grad_accum_steps
    init_grad_buffers_if_accum(trainable, grad_accum)

    batches_per_epoch = loader_num_batches(train_loader)
    if batches_per_epoch is None and cfg.train.max_steps <= 0:
        raise ValueError(
            "train.max_steps must be > 0 when streaming weighted multi-source datasets"
        )
    steps_per_epoch = (
        math.ceil(batches_per_epoch / grad_accum)
        if batches_per_epoch is not None
        else cfg.train.max_steps
    )
    total_steps = cfg.train.max_steps or max(steps_per_epoch * cfg.train.epochs, 1)
    remaining_batches = (
        (cfg.train.max_steps - start_step) * grad_accum
        if cfg.train.max_steps > 0
        else None
    )
    target_batches = (
        min(batches_per_epoch, remaining_batches)
        if batches_per_epoch is not None and remaining_batches is not None
        else (batches_per_epoch or remaining_batches)
    )
    if dist_ctx.is_global_zero:
        logger.info(
            f"training started from epoch {start_epoch} step {start_step} "
            f"(batch_size={cfg.data.batch_size}, grad_accum_steps={grad_accum}, world_size={dist_ctx.world_size})"
        )

    global_step = start_step
    decay_start = get_wsd_decay_start(cfg.train)
    last_saved = -1
    epoch = start_epoch
    stopped_early = False

    for epoch in range(start_epoch, cfg.train.epochs):
        run_model.train()
        start = time.perf_counter()
        accum_count = 0
        window_steps = grad_accum
        accum_loss: torch.Tensor | None = None

        progress = tqdm.tqdm(
            train_loader,
            desc=f"epoch {epoch}",
            total=target_batches,
            disable=not dist_ctx.is_global_zero,
        )
        for batch_idx, input_ids in enumerate(progress):
            if accum_count == 0:
                anneal_weight_kappa(controller, cfg, global_step, total_steps)
                zero_grads(trainable, set_to_none=grad_accum == 1)
                window_steps = (
                    min(grad_accum, batches_per_epoch - batch_idx)
                    if batches_per_epoch is not None
                    else grad_accum
                )
                accum_loss = None

            torch.compiler.cudagraph_mark_step_begin()
            batch_ids = input_ids.to(dist_ctx.device)
            sync_ctx = (
                run_model.no_sync()
                if (dist_ctx.is_distributed and accum_count < window_steps - 1)
                else nullcontext()
            )
            with sync_ctx:
                loss = run_model(batch_ids, compute_loss=True, teacher=teacher_model)
                step_loss = (
                    loss.detach() / window_steps if window_steps > 1 else loss.detach()
                )
                accum_loss = step_loss if accum_loss is None else accum_loss + step_loss
                (loss / window_steps if window_steps > 1 else loss).backward()

            accum_count += 1
            if accum_count < window_steps:
                continue
            accum_count = 0

            grad_norm = step_optimizer(
                trainable, optimizer, lr_scheduler, master_pairs, cfg.train.grad_clip
            )
            controller.extended_cdl2_sync_act_global_scale()
            controller.nvfp4_quest_sync_act_global_scale()
            controller.nvfp4_ste_sync_act_global_scale()
            global_step += 1

            if (
                writer is not None
                and cfg.logging.log_every_steps > 0
                and global_step % cfg.logging.log_every_steps == 0
            ):
                log_train_step(
                    writer,
                    controller,
                    optimizer,
                    dist_ctx.device,
                    step=global_step,
                    loss=accum_loss,
                    grad_norm=grad_norm,
                )

            if (
                cfg.train.save_every_iters > 0
                and global_step % cfg.train.save_every_iters == 0
            ):
                save_ckpt(
                    dist_ctx,
                    output_dir / "last.ckpt",
                    controller,
                    optimizer,
                    lr_scheduler,
                    train_loader,
                    epoch,
                    global_step,
                )
                last_saved = global_step

            if decay_start is not None and global_step == decay_start:
                save_ckpt(
                    dist_ctx,
                    output_dir / f"step{global_step}_decay_start.ckpt",
                    controller,
                    optimizer,
                    lr_scheduler,
                    train_loader,
                    epoch,
                    global_step,
                )

            if (
                cfg.logging.eval_every_iters > 0
                and global_step % cfg.logging.eval_every_iters == 0
            ):
                run_eval(
                    dist_ctx,
                    controller,
                    test_loader,
                    writer,
                    global_step,
                    tag=f"step {global_step}",
                )

            if cfg.train.max_steps and global_step >= cfg.train.max_steps:
                stopped_early = True
                break

        if dist_ctx.is_global_zero:
            logger.info(
                f"epoch {epoch} completed in {time.perf_counter() - start:.1f}s"
            )
        if stopped_early:
            if dist_ctx.is_global_zero:
                logger.info(f"stopping early at step {global_step}")
            break

    if global_step != last_saved:
        save_epoch = epoch if stopped_early else epoch + 1
        save_ckpt(
            dist_ctx,
            output_dir / "last.ckpt",
            controller,
            optimizer,
            lr_scheduler,
            train_loader,
            save_epoch,
            global_step,
        )

    if (
        cfg.logging.eval_every_iters <= 0
        or global_step % cfg.logging.eval_every_iters != 0
    ):
        run_eval(
            dist_ctx,
            controller,
            test_loader,
            writer,
            global_step,
            tag=f"final (step {global_step})",
        )

    return global_step


def training_pipeline() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = parse_args()
    dist_ctx = init_distributed(args.device)
    writer: SummaryWriter | None = None
    try:
        if dist_ctx.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        if dist_ctx.is_global_zero:
            logger.info(
                f"using {dist_ctx.device} for training (world_size={dist_ctx.world_size})"
            )

        output_dir, cfg = resolve_settings(args, dist_ctx)
        cfg.validate()
        seed_everything(args.seed)

        if dist_ctx.local_rank != 0:
            dist_ctx.barrier()
        model = build_model(cfg.model, dist_ctx.device)
        train_loader, test_loader, calib_blocks = build_loaders(cfg.data, args.workers)
        if dist_ctx.local_rank == 0:
            dist_ctx.barrier()

        n_batches = loader_num_batches(train_loader)
        if dist_ctx.is_global_zero:
            logger.info(
                f"streaming train loader ready ({n_batches:,} batches)"
                if n_batches is not None
                else "streaming train loader ready"
            )

        controller = build_controller(
            model,
            cfg.model,
            dist_ctx.device,
            calib_blocks,
            gradient_checkpointing=cfg.train.gradient_checkpointing,
        )
        if dist_ctx.is_global_zero:
            log_trainable_census(controller, controller.model)

        optimizer, lr_scheduler, master_pairs = build_optimizer(
            controller, controller.model, cfg.train
        )
        if args.compile:
            compile_model(controller.model, mode=args.compile_mode)
        run_model = setup_ddp(controller, dist_ctx)
        # DDP broadcasts rank-0 weights at construction; resync FP32 master copies on every rank.
        sync_master_from_model(master_pairs)
        base_controller = unwrap_controller(run_model)

        start_epoch, start_step = 0, 0
        if args.resume:
            resume_path = args.resume.expanduser()
            ckpt_path = resume_path if resume_path.is_file() else output_dir / "last.ckpt"
            ckpt = torch.load(
                ckpt_path, map_location=dist_ctx.device, weights_only=False
            )
            model_state = {
                k.replace("._orig_mod.", "."): v for k, v in ckpt["model"].items()
            }
            base_controller.load_state_dict(model_state)
            optimizer.load_state_dict(ckpt["optimizer"])
            lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
            if ckpt.get("train_loader") is not None and hasattr(
                train_loader, "load_state_dict"
            ):
                train_loader.load_state_dict(ckpt["train_loader"])
            start_epoch = int(ckpt.get("epoch", 0))
            start_step = int(ckpt.get("global_step", 0))
            # Sync param-group LRs to the active schedule at start_step so changing
            # lr_decay/decay_steps on resume takes effect immediately without lag.
            for group, base_lr in zip(optimizer.param_groups, lr_scheduler.base_lrs):
                group["lr"] = base_lr * lr_scheduler.lr_lambdas[0](
                    lr_scheduler.last_epoch
                )
            sync_master_from_model(master_pairs)
            dist_ctx.barrier()
            if dist_ctx.is_global_zero:
                logger.info(
                    f"checkpoint loaded from {ckpt_path} (epoch={start_epoch}, step={start_step})"
                )

        teacher_model: nn.Module | None = None
        if cfg.train.kl_distill:
            if controller.model.lm_head.bias is not None:
                raise ValueError("kl_distill requires lm_head without bias")
            teacher_model = AutoModelForCausalLM.from_pretrained(
                cfg.model.model_id, dtype=MODEL_DTYPE
            ).to(dist_ctx.device)
            untie_and_freeze(teacher_model, freeze_all=True, train_head=False)
            teacher_model.eval()
            if args.compile:
                for layer in teacher_model.model.layers:
                    layer.compile(dynamic=False, mode="default")

        writer = (
            SummaryWriter(log_dir=str(output_dir / "tensorboard"))
            if dist_ctx.is_global_zero
            else None
        )
        run_training(
            dist_ctx,
            run_model,
            base_controller,
            train_loader,
            test_loader,
            optimizer,
            lr_scheduler,
            writer,
            cfg,
            output_dir,
            start_epoch,
            start_step,
            master_pairs,
            teacher_model=teacher_model,
        )

        if dist_ctx.is_global_zero:
            logger.info("training finished")
    finally:
        if writer is not None:
            writer.close()
        dist_ctx.destroy()


if __name__ == "__main__":
    training_pipeline()
