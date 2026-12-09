---
marp: true
math: mathjax
paginate: true
---

# One Step Backward

[Coded Deep Learning: Framework and Algorithm](https://arxiv.org/abs/2501.09849) - C1 & C2

---

## Follow-up Results

![](act-n-kv.png)

---

## Hypothesis

Adding too much quantization leads to unstable training. This is fine for pre-training, since KV caches are not really supposed to be quantized at this step. However, it might become an issue for long-term post-training - but CDL can probably fix it!

---

## Branching Out

The KV cache is not meaningful enough for pre-training, so I would branch out.

- **Pre-training**: focus on W4A4G4 only, mainly improving existing work
- **Post-training**: quantization-aware training (distillation), and perhaps low-precision reinforcement learning under W4A4G4KV4

Reason: CDL should shine at both stages, but the design focuses are very different.

---

## Weekly Results for Pre-training

Extended CDL for both weights and activations is the best variant at the moment.

![](pre-train.png)

---

## Observation

In previous weeks, I proposed to decouple $\kappa_{forward}$ and $\kappa_{backward}$. Experiments show that we can simply do round-to-nearest for the forward pass, and replace the straight-through estimator with the $Q_d$ proxy, i.e., $\kappa_{forward} = \infty$ and $\kappa_{backward} = 2$.

---

## Weekly Results for Post-training

Nothing for this week.

---

## Weekly Paper Sharing

Differentiable Quantization/Gradient Estimator (DGE)

$f(x) = \frac{\delta}{2}\left(1 + \mathrm{sign}\left(\frac{2x}{\delta} - 1\right)\left|\frac{2x}{\delta} - 1\right|^{1/k}\right)$

![](wang-et-al.png)

_Figure 3 from [Optimizing Large Language Model Training Using FP4 Quantization](https://arxiv.org/abs/2501.17116) (Wang et al., 2025), published on ICML 2025._

---

## Next Move

Fix the NVFP4 global scale issue across batches — and then three more finals to go. 😀
