# Coded Deep Learning

This is an unofficial implementation of [Coded Deep Learning: Framework and Algorithm](https://arxiv.org/abs/2501.09849) (U.S. Patent Application No. 18/666,958) with additional NVFP4, MXFP4, and MXFP8 support. The ultimate goal is to pre-train large language models in low precision while retaining high-precision performance. Additionally, this method should deliver faster training and inference.

## Setup

This repository is designed for Blackwell and future NVIDIA graphics cards. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and then run:

```bash
uv sync --extra cu130-global
```

Note: Switching `global` to `china` installs PyTorch from the SJTU mirror; however, a proxy is still required to fetch FlashInfer and model weights from Hugging Face. You can also switch `cu130` to `cu126` for older machines, in which case FlashInfer will not be installed.

## License

Distributed under the terms of the [LICENSE](LICENSE).

## Copyright

Copyright (c) 2026 FelysNeko
