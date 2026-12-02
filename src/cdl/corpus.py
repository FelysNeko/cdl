from pathlib import Path

import torch
from datasets import load_dataset
from litdata import (
    CombinedStreamingDataset,
    StreamingDataLoader,
    StreamingDataset,
    TokensLoader,
)
from litdata.streaming.downloader import HFDownloader, register_downloader
from litdata.streaming.resolver import Dir
from litdata.utilities.dataset_utilities import get_default_cache_dir
from torch.utils.data import DataLoader

HF_CHUNKS_SCHEME = "hf+litdata://"
EVAL_REPO = "FelysNeko/cdl-smollm2-eval-calib"
TRAIN_SOURCES: dict[str, float] = {
    "FelysNeko/cdl-smollm2-fineweb-edu-108B": 0.54,
    "FelysNeko/cdl-smollm2-dclm-72B": 0.36,
    "FelysNeko/cdl-smollm2-starcoderdata-20B": 0.10,
}


class HfChunksDownloader(HFDownloader):
    def download_file(self, remote_filepath: str, local_filepath: str) -> None:
        super().download_file(
            remote_filepath.replace(HF_CHUNKS_SCHEME, "hf://", 1),
            local_filepath,
        )


register_downloader(HF_CHUNKS_SCHEME, HfChunksDownloader, overwrite=True)


def cast_long(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.to(torch.long)


def load_eval_blocks(split: str, limit: int, width: int) -> torch.Tensor:
    if limit <= 0:
        return torch.empty((0, width), dtype=torch.long)
    ds = load_dataset(EVAL_REPO, split=split).with_format("torch")
    tokens = ds[:limit]["input_ids"]
    if tokens.ndim != 2 or tokens.size(1) < width:
        raise ValueError(
            f"{EVAL_REPO} split {split!r} expected width >= {width}, got {tuple(tokens.shape)}"
        )
    return tokens[:, :width].to(torch.long)


def build_streaming_loaders(
    seq_len: int,
    batch_size: int,
    seed: int = 0,
    num_test_blocks: int = 64,
    num_calib_blocks: int = 8,
    max_cache_size: str | float | None = "25GB",
    max_pre_download: int = 2,
    workers: int = 2,
) -> tuple[StreamingDataLoader, DataLoader, torch.Tensor]:
    cache_root = Path(get_default_cache_dir()).expanduser()
    block_size = seq_len + 1
    datasets = [
        StreamingDataset(
            input_dir=Dir(url=f"{HF_CHUNKS_SCHEME}datasets/{repo}"),
            cache_dir=str(cache_root / repo.replace("/", "--")),
            item_loader=TokensLoader(block_size=block_size),
            shuffle=True,
            seed=seed,
            max_cache_size=max_cache_size,
            max_pre_download=max_pre_download,
            transform=cast_long,
        )
        for repo in TRAIN_SOURCES
    ]
    train_dataset = CombinedStreamingDataset(
        datasets=datasets,
        seed=seed,
        weights=list(TRAIN_SOURCES.values()),
        iterate_over_all=False,
    )
    train_loader = StreamingDataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=workers,
        drop_last=True,
    )
    test_blocks = load_eval_blocks("test", num_test_blocks, block_size)
    calib_blocks = load_eval_blocks("calib", num_calib_blocks, seq_len)
    test_loader = DataLoader(test_blocks, batch_size=batch_size)
    return train_loader, test_loader, calib_blocks
