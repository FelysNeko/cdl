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

Adding too much quantization leads to unstable training. This is fine for pre-training, since KV-caches are not really supposed to be quantized at this step. However, it might become an issue for long-term post-training — but CDL can probably fix it!

---

## Branching Out

The KV cache is not meaningful enough for pre-training, so I would branch out.

- **Pre-training**: focus on W4A4G4 only, mainly improving existing work
- **Post-training**: quantization-aware training (distillation), and perhaps low-precision reinforcement learning under W4A4G4KV4

Reason: CDL should shine at both stages, but the design focuses are very different.

---

## Next Move

Three more finals to go. 😀
