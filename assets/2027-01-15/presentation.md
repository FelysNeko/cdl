---
marp: true
math: mathjax
paginate: true
---

# Happy New Year ♪

---

# 2026 Keynotes

We learned that:

- Modern mixed low-precision formats do not fit CNNs, so we moved to LLMs.
- Quantizing activations and weights reduces training and prefill wall-time.
- Quantizing weights and KV caches relieves bandwidth bottleneck during decoding.

Bitter lessons:

- Simple designs work better than complicated ones (ECDL vs. CCDL).
- LoRA and SFT results are not representative until KL distillation reveals that.

---

# Planning 2027

[Coded Deep Learning: Framework and Algorithm](https://arxiv.org/abs/2501.09849) - C1 & C2

---

## Main Section

We want to outperform other backward proxies on the following two experiments:

- **Pre-training** (W4A4G16KV16): As mentioned, KV caches are usually quantized during mid-training or post-training. We report test perplexity or loss and compare. Low-precision details are left for the sub-sections.
- **Reinforcement Learning** (W4A4G16KV4): Both the rollout and the trainer run in low precision. We first apply KL distillation to models that are not yet in the desired format (W4A4KV4). We report math and coding benchmark results, or simply the reward.

---

### Why Not 4-Bit Gradients?

There is no widely verified 4-bit gradient recipe, and we do not need to incorporate it to show how good our new proxy is. Nonetheless, we will still test 4-bit gradients to show something else (see the next slide).

---

## Sub-sections

Additionally, we want to show that:

- Our method is compatible with FP4 recipes (e.g., Quartet II), which yields a significant **training speedup** on B300, and the performance degradation should be negligible.
- Trajectory rollouts during reinforcement learning are faster (i.e., **inference speed**).
- With noisy low-precision backward, the $Q_d(\theta)$ proxy shows **robustness**. Maybe?
- Given that the bottleneck is the expressiveness of the format itself (I think), we test our method on **NVFP4+** (UE5M3 block scale w/o global scale), the next-generation FP4 variant available only on the Rubin architecture.

---

## Friend or Foe

We should **take advantage** of Quartet II and NVIDIA's Recipe, etc. They improve $E[Q(x)] = x$, which is critical for accurate gradients.

We need to **outperform** the following non-STE methods: DGE, etc. They all try to find better proxies than STE, but only a few of them have been verified in pre-training.

In short:

$$
\frac{\partial \mathcal{L}}{\partial x} = \underbrace{\frac{\partial \mathcal{L}}{\partial Y}\, W_q^\top}_{\text{RHT + SR / MS-EDEN}} \cdot \underbrace{\frac{\partial Q(x)}{\partial x}}_{\text{CDL / DGE}}
$$

---

## In Short

We propose a new low-precision training recipe. The main contribution is successfully applying coded deep learning to the entire modern language model training pipeline.

_Lacks novelty though?_

---

# Weekly Results for Pre-training

1. Long-horizon training performance
2. Robustness to noisy gradients

---

## Long-Horizon Training

10B tokens on SmolLM2-135M (W4A4G16KV16): $\mathrm{STE}$ does not converge!

![](g16.png)

---

### The Problem: Outlier

![](outlier.png)

$\mathrm{CDL}$ works because it diminishes outlier gradients. An intuitive alternative is $\mathrm{sigmoid}$.

---

### The Cheap Alternative

Companding outperforms non-companding ($+2.89$ PPL). Its shape is not perfect, but it constrains outliers at $\pm6$, and $\mathrm{sigmoid}$ can do the same.

![](gradient.png)

Note: [TetraJet-v2](https://arxiv.org/abs/2510.27527) mentioned weight oscillation, and $\mathrm{CDL}$ can fix it but $\mathrm{sigmoid}$ cannot.

---

## Fun Fact

This might be the first method that does **not** require $\mathrm{RHT}$ or high-precision residuals during the forward pass. In other words, it has zero overhead during inference.

_Yet, we need larger-scale verification._

---

# Weekly Results for Post-training

Nothing for this week.

---

# Weekly Results for Kernel Optimization

Nothing for this week.

---

# Weekly Paper Sharing

Nothing for this week.

---

# Next Move

Nothing for this week.
