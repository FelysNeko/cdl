"""Synthetic pretraining throughput benchmark for NVFP4 and BF16 variants.

Simulates the forward + backward CE pretraining loop from ``smollm2.py``
(synthetic token batches, automatic gradient accumulation from
``tokens_per_iter``, optional ``--compile``, plus peak CUDA memory and
tokens/s reporting) without loading any text corpus or allocating optimizer
state.
"""

import argparse
import gc
import json
import logging
import time
from typing import Literal

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from smollm2 import (
    MODEL_DTYPE,
    ModelConfig,
    ModelController,
    _init_grad_buffers_if_accum,
    compile_model,
    init_activation_q,
    lm_loss,
    resolve_device,
    seed_all,
    untie_and_freeze,
)

VariantName = Literal["identity-identity", "ste-ste", "ccdl-ste", "ccdl-ecdl"]

logger = logging.getLogger(__name__)


def build_variant_configs(model_id: str) -> dict[VariantName, ModelConfig]:
    """Return locked native BF16 and NVFP4 (2D+G4) pretraining ModelConfig presets."""
    common_model = {
        "model_id": model_id,
        "weight_kappa": 64.0,
        "weight_kappa_end": None,
        "activation_kappa": 16.0,
        "kv_kappa": 16.0,
        "block_size": 16,
        "weight_block_2d": True,
        "skip_last_layers": 0,
        "kernel": "triton",
        "use_lora": False,
        "freeze_base": False,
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


def compute_grad_accum(batch_size: int, seq_length: int, tokens_per_iter: int) -> int:
    """Infer gradient accumulation steps from batch_size, seq_length, and tokens/iter."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if seq_length < 2:
        raise ValueError(f"seq_length must be >= 2, got {seq_length}")
    tokens_per_micro = batch_size * seq_length
    if tokens_per_iter <= 0 or tokens_per_iter % tokens_per_micro != 0:
        raise ValueError(
            f"tokens_per_iter ({tokens_per_iter}) must be a positive multiple of "
            f"batch_size * seq_length ({tokens_per_micro})"
        )
    return tokens_per_iter // tokens_per_micro


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark pretraining throughput")
    parser.add_argument(
        "--model",
        type=str,
        default="HuggingFaceTB/SmolLM2-360M",
        help="HF model id or local path",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Micro-batch size")
    parser.add_argument(
        "--variant",
        type=str,
        choices=["identity-identity", "ste-ste", "ccdl-ste", "ccdl-ecdl"],
        default="ccdl-ste",
        help="Quantization variant preset",
    )
    parser.add_argument("--seq-length", type=int, default=2048, help="Sequence length")
    parser.add_argument(
        "--tokens-per-iter",
        type=int,
        default=16384,
        help="Tokens per optimizer step (used to infer grad_accum)",
    )
    parser.add_argument(
        "--warmup-steps", type=int, default=3, help="Untimed warmup steps"
    )
    parser.add_argument(
        "--steps", type=int, default=10, help="Measured optimizer steps"
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument(
        "--compile-mode",
        type=str,
        choices=["auto", "default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="auto",
        help="torch.compile mode ('auto' picks default with checkpointing, else reduce-overhead)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable activation checkpointing",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _run_step(
    controller_model: torch.nn.Module,
    run_model: torch.nn.Module,
    batches: list[torch.Tensor],
    grad_accum: int,
) -> None:
    controller_model.zero_grad(set_to_none=grad_accum == 1)
    for micro_idx in range(grad_accum):
        torch.compiler.cudagraph_mark_step_begin()
        loss = lm_loss(run_model, batches[micro_idx])
        (loss / grad_accum if grad_accum > 1 else loss).backward()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    grad_accum = compute_grad_accum(
        args.batch_size, args.seq_length, args.tokens_per_iter
    )
    seed_all(args.seed)
    device = resolve_device(args.device)

    model_cfg = build_variant_configs(args.model)[args.variant]
    model_cfg.validate()

    logger.info(
        f"pretrain bench: model={args.model} variant={args.variant} "
        f"bs={args.batch_size} seq={args.seq_length} tokens/iter={args.tokens_per_iter} "
        f"grad_accum={grad_accum} compile={args.compile}"
    )

    hf_config = AutoConfig.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_config(hf_config, dtype=MODEL_DTYPE)
    vocab_size = model.config.vocab_size
    untie_and_freeze(model, freeze_all=False, train_head=True)

    controller = ModelController(model)
    controller.apply_quant(model_cfg)
    controller.to(device)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    calib_blocks = torch.randint(0, vocab_size, (8, args.seq_length), dtype=torch.long)
    init_activation_q(
        controller,
        calib_blocks,
        device,
        model_cfg.backend,
        model_cfg.low_precision_backward,
    )

    compile_mode = None if args.compile_mode == "auto" else args.compile_mode
    run_model = (
        compile_model(controller.model, mode=compile_mode)
        if args.compile
        else controller.model
    )
    run_model.train()

    trainable = [p for p in controller.model.parameters() if p.requires_grad]
    _init_grad_buffers_if_accum(trainable, grad_accum)

    synthetic_batches = [
        torch.randint(
            0,
            vocab_size,
            (args.batch_size, args.seq_length),
            device=device,
            dtype=torch.long,
        )
        for _ in range(grad_accum)
    ]

    for _ in range(args.warmup_steps):
        _run_step(controller.model, run_model, synthetic_batches, grad_accum)
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    _sync(device)
    warmup_peak_mem_gb = (
        torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda"
        else 0.0
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(args.steps):
        _run_step(controller.model, run_model, synthetic_batches, grad_accum)
    _sync(device)
    elapsed = time.perf_counter() - t0

    peak_mem_gb = (
        torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda"
        else 0.0
    )
    resolved_mode = (
        ("default" if args.gradient_checkpointing else "reduce-overhead")
        if args.compile_mode == "auto"
        else args.compile_mode
    )
    result = {
        "model": args.model,
        "variant": args.variant,
        "batch_size": args.batch_size,
        "seq_length": args.seq_length,
        "tokens_per_iter": args.tokens_per_iter,
        "grad_accum": grad_accum,
        "compile": args.compile,
        "compile_mode": resolved_mode if args.compile else None,
        "gradient_checkpointing": args.gradient_checkpointing,
        "steps": args.steps,
        "elapsed_s": round(elapsed, 3),
        "step_time_ms": round(1000.0 * elapsed / args.steps, 2),
        "micro_step_ms": round(1000.0 * elapsed / (args.steps * grad_accum), 2),
        "tokens_per_sec": round(args.tokens_per_iter * args.steps / elapsed, 1),
        "warmup_peak_mem_gb": round(warmup_peak_mem_gb, 3),
        "peak_mem_gb": round(peak_mem_gb, 3),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
