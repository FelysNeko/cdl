import argparse
import gc
import json
import logging
import time
from typing import Literal

import lightning as L
import torch

from smollm2 import (
    COMPILE_MODES,
    ModelConfig,
    build_controller,
    build_fabric,
    build_model,
    compile_model,
    resolve_compile_mode,
)

VariantName = Literal["identity-identity", "ste-ste", "ccdl-ste", "ccdl-ecdl"]

logger = logging.getLogger(__name__)


def build_variant_configs(model_id: str) -> dict[VariantName, ModelConfig]:
    common_model = {
        "model_id": model_id,
        "from_scratch": True,
        "weight_kappa": 64.0,
        "activation_kappa": 16.0,
        "kv_kappa": 16.0,
        "block_size": 16,
        "weight_block_2d": True,
        "kernel": "triton",
        "train_head": True,
    }
    nvfp4_model = {
        **common_model,
        "backend": "nvfp4",
        "low_precision_backward": True,
    }

    return {
        "identity-identity": ModelConfig(
            **common_model,
            backend="native",
            low_precision_backward=False,
            weight="none",
            activation="none",
            kv="none",
            weight_kappa_bwd=None,
            weight_q_kappa_bwd=None,
            activation_kappa_bwd=None,
            kv_kappa_bwd=None,
        ),
        "ste-ste": ModelConfig(
            **nvfp4_model,
            weight="ste",
            activation="ste",
            kv="ste",
            weight_kappa_bwd=None,
            weight_q_kappa_bwd=None,
            activation_kappa_bwd=None,
            kv_kappa_bwd=None,
        ),
        "ccdl-ste": ModelConfig(
            **nvfp4_model,
            weight="nvfp4_ccdl",
            activation="ste",
            kv="ste",
            weight_kappa_bwd=8.0,
            weight_q_kappa_bwd=2.0,
            activation_kappa_bwd=None,
            kv_kappa_bwd=None,
        ),
        "ccdl-ecdl": ModelConfig(
            **nvfp4_model,
            weight="nvfp4_ccdl",
            activation="nvfp4_ecdl",
            kv="nvfp4_ecdl",
            weight_kappa_bwd=8.0,
            weight_q_kappa_bwd=2.0,
            activation_kappa_bwd=2.0,
            kv_kappa_bwd=2.0,
        ),
    }


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def max_across_ranks(fabric: L.Fabric, value: float) -> float:
    if fabric.world_size <= 1:
        return value
    tensor = torch.tensor(value, dtype=torch.float64, device=fabric.device)
    return float(fabric.all_reduce(tensor, reduce_op="max").item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark pretraining throughput")
    parser.add_argument(
        "--model",
        type=str,
        default="HuggingFaceTB/SmolLM2-360M",
        help="HF model id or local path",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument(
        "--variant",
        type=str,
        choices=["identity-identity", "ste-ste", "ccdl-ste", "ccdl-ecdl"],
        default="ccdl-ste",
        help="Quantization variant preset",
    )
    parser.add_argument("--seq-length", type=int, default=2048, help="Sequence length")
    parser.add_argument(
        "--warmup-steps", type=int, default=3, help="Untimed warmup steps"
    )
    parser.add_argument(
        "--ignore-steps",
        type=int,
        default=0,
        help="Leading continuous steps to ignore before timing effective steps",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Total steps (ignore_steps + effective_steps)",
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument(
        "--compile-mode",
        type=str,
        choices=COMPILE_MODES,
        default="auto",
        help="torch.compile mode ('auto' picks default with checkpointing, else cudagraph/reduce-overhead)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable activation checkpointing",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_step(fabric: L.Fabric, model: torch.nn.Module, batch: torch.Tensor) -> None:
    model.zero_grad(set_to_none=True)
    torch.compiler.cudagraph_mark_step_begin()
    fabric.backward(model(batch, compute_loss=True))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {args.batch_size}")
    if args.seq_length < 2:
        raise ValueError(f"seq_length must be >= 2, got {args.seq_length}")
    if args.steps <= 0:
        raise ValueError(f"steps must be > 0, got {args.steps}")
    if args.ignore_steps < 0 or args.ignore_steps >= args.steps:
        raise ValueError(
            f"ignore_steps must be in [0, steps), got ignore_steps={args.ignore_steps}, steps={args.steps}"
        )

    fabric = build_fabric(args.device, args.devices)
    fabric.launch()
    if fabric.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if not fabric.is_global_zero:
        logging.getLogger().setLevel(logging.WARNING)
    fabric.seed_everything(args.seed)

    model_cfg = build_variant_configs(args.model)[args.variant]
    model_cfg.validate()

    if fabric.is_global_zero:
        logger.info(
            f"pretrain bench: model={args.model} variant={args.variant} "
            f"bs={args.batch_size} seq={args.seq_length} "
            f"world_size={fabric.world_size} compile={args.compile}"
        )

    if fabric.local_rank != 0:
        fabric.barrier()
    model = build_model(model_cfg, fabric.device)
    if fabric.local_rank == 0:
        fabric.barrier()

    vocab_size = model.config.vocab_size
    calib_blocks = torch.randint(0, vocab_size, (8, args.seq_length), dtype=torch.long)
    controller = build_controller(
        model,
        model_cfg,
        fabric.device,
        calib_blocks,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    if args.compile:
        compile_model(controller.model, mode=args.compile_mode)
    resolved_mode = resolve_compile_mode(controller.model, args.compile_mode)
    run_model = fabric.setup(controller)
    run_model.train()

    synthetic_batch = torch.randint(
        0,
        vocab_size,
        (args.batch_size, args.seq_length),
        device=fabric.device,
        dtype=torch.long,
    )

    for _ in range(args.warmup_steps):
        run_step(fabric, run_model, synthetic_batch)
        if fabric.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    sync_device(fabric.device)
    fabric.barrier()
    warmup_peak_mem_gb = max_across_ranks(
        fabric,
        torch.cuda.max_memory_allocated(fabric.device) / 2**30
        if fabric.device.type == "cuda"
        else 0.0,
    )

    for _ in range(args.ignore_steps):
        run_step(fabric, run_model, synthetic_batch)

    sync_device(fabric.device)
    fabric.barrier()
    if fabric.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(fabric.device)

    effective_steps = args.steps - args.ignore_steps
    t0 = time.perf_counter()
    for _ in range(effective_steps):
        run_step(fabric, run_model, synthetic_batch)
    sync_device(fabric.device)
    fabric.barrier()
    elapsed = time.perf_counter() - t0

    peak_mem_gb = max_across_ranks(
        fabric,
        torch.cuda.max_memory_allocated(fabric.device) / 2**30
        if fabric.device.type == "cuda"
        else 0.0,
    )
    if fabric.is_global_zero:
        tokens_per_step = args.batch_size * fabric.world_size * args.seq_length
        result = {
            "model": args.model,
            "variant": args.variant,
            "world_size": fabric.world_size,
            "batch_size": args.batch_size,
            "global_batch_size": args.batch_size * fabric.world_size,
            "seq_length": args.seq_length,
            "compile": args.compile,
            "compile_mode": resolved_mode if args.compile else None,
            "gradient_checkpointing": args.gradient_checkpointing,
            "steps": args.steps,
            "ignore_steps": args.ignore_steps,
            "effective_steps": effective_steps,
            "elapsed_s": round(elapsed, 3),
            "step_time_ms": round(1000.0 * elapsed / effective_steps, 2),
            "tokens_per_sec": round(tokens_per_step * effective_steps / elapsed, 1),
            "warmup_peak_mem_gb": round(warmup_peak_mem_gb, 3),
            "peak_mem_gb": round(peak_mem_gb, 3),
        }
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
