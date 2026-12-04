---
marp: true
math: mathjax
paginate: true
---

# Work-In-Progress

[Coded Deep Learning: Framework and Algorithm](https://arxiv.org/abs/2501.09849) - C1 & C2

---

## Training Throughput

We report the best achievable tokens per second on a single RTX PRO 6000. Higher is better. Note that the full-precision baseline does not quantize anything, including KV caches, which gives it an extra advantage. Optimizer steps are excluded.

| Variants   |  135M   |  1.7B  |   7B   |  13B  |
| ---------- | :-----: | :----: | :----: | :---: |
| BF16 w/o Q | 194,091 | 29,294 | 8,299  | 4,379 |
| STE-STE    | 145,529 | 34,833 | 13,070 | 7,618 |
| CCDL-STE   | 144,124 | 33,555 | 12,398 | 6,900 |
| CCDL-ECDL  | 122,337 | 29,685 | 11,139 | 6,082 |

---

## Training Setting

We report the batch size and compilation mode, which defaults to `reduce-overhead` (CUDA graphs) unless otherwise specified. For example, `4 (default)` indicates a batch size of 4 using the default `torch.compile` mode without CUDA graphs.

| Variants   | 135M | 1.7B | 7B  |     13B     |
| ---------- | :--: | :--: | :-: | :---------: |
| BF16 w/o Q |  16  |  8   |  8  | 4 (default) |
| STE-STE    |  16  |  8   |  8  |      5      |
| CCDL-STE   |  16  |  8   |  8  |      5      |
| CCDL-ECDL  |  16  |  8   |  8  | 4 (default) |

---

## MXFP4 Pre-training

There was a bug that gave NVFP4 additional advantages, and its precision was too good to be credible for a small model. Therefore, we moved to MXFP4, an even more lossy format. We report the training loss, gradient norm, and test perplexity on SmolLM2-135M.

- Consuming 2B tokens with a batch size of 262,144.
- Running the backward pass in BF16 and the forward pass in software-emulated MXFP4, due to lab machine constraints.
- Applying no fancy tricks such as the Hadamard transform or stochastic rounding.

---

![](loss.png)

---

![](grad.png)

---

![](perplexity.png)

---

## Conclusion

If all the implementations are correct, Extended CDL for the activations and KV caches significantly improves training stability. Due to time constraints, STE-ECDL was not tested, so we do not draw conclusions on the significance of Extended CDL and Cascaded CDL versus the straight-through estimator for the weights, except that the two have similar performance.

---

## Recap: NVFP4 [Recipe](https://arxiv.org/abs/2509.25149) from NVIDIA

![](recipe.png)

---

## Another Paper: [Quartet II](https://arxiv.org/abs/2601.22813)

A more complicated, state-of-the-art solution for NVFP4 pre-training.

![](quartet-ii.png)

---

## Next Move

Let me first pass my final exams. 😀
