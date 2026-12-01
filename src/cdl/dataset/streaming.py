"""LitData streaming loaders for pre-tokenized Hugging Face chunk repositories."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

import torch
from litdata import (
    CombinedStreamingDataset,
    StreamingDataLoader,
    StreamingDataset,
    TokensLoader,
)
from litdata.streaming.downloader import HFDownloader, register_downloader
from litdata.streaming.resolver import Dir
from torch.utils.data import DataLoader

DEFAULT_SOURCES: dict[str, float] = {
    "FelysNeko/cdl-smollm2-fineweb-edu-108B": 0.54,
    "FelysNeko/cdl-smollm2-dclm-72B": 0.36,
    "FelysNeko/cdl-smollm2-starcoderdata-20B": 0.10,
}

_HF_CHUNKS_SCHEME = "hf+litdata://"
_CLOUD_SCHEMES = ("s3://", "gs://", "r2://", "azure://", "local:", _HF_CHUNKS_SCHEME)
_DEFAULT_CACHE_ROOT = Path("cache") / "litdata"


class _HfChunksDownloader(HFDownloader):
    """Download pre-optimized litdata index and chunk binaries from HF Hub.

    LitData 0.2.x treats ``hf://`` URIs as raw Parquet datasets and rejects
    ``TokensLoader``. Routing through a dedicated scheme keeps ``HFDownloader``
    while bypassing the Parquet-only branch in ``StreamingDataset``.
    """

    def download_file(self, remote_filepath: str, local_filepath: str) -> None:
        super().download_file(
            remote_filepath.replace(_HF_CHUNKS_SCHEME, "hf://", 1),
            local_filepath,
        )


register_downloader(_HF_CHUNKS_SCHEME, _HfChunksDownloader, overwrite=True)


def _cast_long(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.to(torch.long)


def _resolve_source(source: str) -> str | Dir:
    if source.startswith("hf://"):
        return Dir(url=f"{_HF_CHUNKS_SCHEME}{source.removeprefix('hf://')}")
    if source.startswith(_CLOUD_SCHEMES):
        return Dir(url=source)
    expanded = Path(source).expanduser()
    if source.startswith(("/", "./", "../", "~")) or expanded.exists():
        return str(expanded)
    return Dir(url=f"{_HF_CHUNKS_SCHEME}datasets/{source.lstrip('/')}")


def _source_cache_dir(cache_root: Path, source: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", source.strip("/")) or "dataset"
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]
    return str(cache_root / f"{slug}-{digest}")


def _normalize_sources(sources: Mapping[str, float]) -> tuple[list[str], list[float]]:
    if not sources:
        raise ValueError("data.sources must contain at least one dataset")
    names = list(sources.keys())
    raw_weights = [float(w) for w in sources.values()]
    if any(w <= 0 for w in raw_weights):
        raise ValueError(f"all data.sources weights must be > 0, got {dict(sources)}")
    total = sum(raw_weights)
    return names, [w / total for w in raw_weights]


def _proportional_counts(weights: list[float], total: int) -> list[int]:
    if total <= 0:
        return [0] * len(weights)
    exact = [w * total for w in weights]
    counts = [int(x) for x in exact]
    remainder = total - sum(counts)
    order = sorted(range(len(weights)), key=lambda i: exact[i] - counts[i], reverse=True)
    for idx in order[:remainder]:
        counts[idx] += 1
    return counts


def _sample_eval_and_calib(
    names: list[str],
    weights: list[float],
    cache_root: Path,
    *,
    seq_len: int,
    seed: int,
    num_test_blocks: int,
    num_calib_blocks: int,
    max_cache_size: str | float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_size = seq_len + 1
    total = num_test_blocks + num_calib_blocks
    if total == 0:
        return (
            torch.empty((0, block_size), dtype=torch.long),
            torch.empty((0, seq_len), dtype=torch.long),
        )

    blocks: list[torch.Tensor] = []
    counts = _proportional_counts(weights, total)
    for name, count in zip(names, counts, strict=True):
        if count == 0:
            continue
        ds = StreamingDataset(
            input_dir=_resolve_source(name),
            cache_dir=_source_cache_dir(cache_root, name),
            item_loader=TokensLoader(block_size=block_size),
            shuffle=False,
            seed=seed,
            max_cache_size=max_cache_size,
            max_pre_download=0,
            transform=_cast_long,
        )
        take = min(count, len(ds))
        blocks.extend(ds[i] for i in range(take))
        del ds

    stacked = torch.stack(blocks, dim=0)
    perm = torch.randperm(len(stacked), generator=torch.Generator().manual_seed(seed))
    stacked = stacked[perm]
    test_blocks = stacked[:num_test_blocks]
    calib_blocks = stacked[num_test_blocks:total, :seq_len]
    return test_blocks, calib_blocks


def build_streaming_loaders(
    sources: Mapping[str, float],
    *,
    seq_len: int,
    batch_size: int,
    seed: int = 0,
    num_test_blocks: int = 64,
    num_calib_blocks: int = 8,
    cache_dir: str | Path | None = None,
    max_cache_size: str | float | None = "25GB",
    max_pre_download: int = 2,
    workers: int = 2,
) -> tuple[StreamingDataLoader, DataLoader, torch.Tensor]:
    """Build train StreamingDataLoader, held-in-RAM test DataLoader, and calib blocks."""
    names, weights = _normalize_sources(sources)
    cache_root = (
        Path(cache_dir).expanduser() if cache_dir is not None else _DEFAULT_CACHE_ROOT
    )
    block_size = seq_len + 1

    test_blocks, calib_blocks = _sample_eval_and_calib(
        names,
        weights,
        cache_root,
        seq_len=seq_len,
        seed=seed,
        num_test_blocks=num_test_blocks,
        num_calib_blocks=num_calib_blocks,
        max_cache_size=max_cache_size,
    )

    datasets = [
        StreamingDataset(
            input_dir=_resolve_source(name),
            cache_dir=_source_cache_dir(cache_root, name),
            item_loader=TokensLoader(block_size=block_size),
            shuffle=True,
            seed=seed,
            max_cache_size=max_cache_size,
            max_pre_download=max_pre_download,
            transform=_cast_long,
        )
        for name in names
    ]
    train_dataset: StreamingDataset | CombinedStreamingDataset = (
        datasets[0]
        if len(datasets) == 1
        else CombinedStreamingDataset(
            datasets=datasets,
            seed=seed,
            weights=weights,
            iterate_over_all=False,
        )
    )
    train_loader = StreamingDataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=workers,
        drop_last=True,
    )
    test_loader = DataLoader(test_blocks, batch_size=batch_size)
    return train_loader, test_loader, calib_blocks


def loader_num_batches(loader: StreamingDataLoader) -> int | None:
    """Return batch count when the underlying dataset has a finite length."""
    try:
        return len(loader)
    except TypeError:
        return None
