# WP5 · Receiver mismatch and the resulting model trajectory

**[E] Replay verified.** A receiver-only perturbation equal to 10% of each prediction’s RMS, applied at every OLMoE MoE layer, increased development NLL by **0.1604 nat/target**. Perplexity moved from 29.33 to 34.43. The 12 paired historical windows contain 564 scored targets. The nominal article-bootstrap 95% interval for the loss change was [0.0996, 0.2143]. Eleven of twelve articles had higher loss. The replay recovered all archived article loss and injection, predictor and quantization energy sums for the two arms. [Raw trajectory and logits statistics](mismatch.json) · [Independent checks](check_mismatch.py) · [Diagnostic design](MISMATCH_DESIGN.md)

[D] For original logits z, injected logits z′, and p = softmax(z), the change in next-token cross-entropy is the sum of a linear term (p − eᵧ)·(z′ − z) and the nonnegative remainder KL(p ∥ softmax(z′)). The linear term measures the target-sensitive direction of displacement at the matched logits. The KL measures how much the predictive distribution moved in that direction and others. The identity is exact for any finite logits. [Implementation](mismatch.py)

| Nats per scored target | Estimate | Nominal paired 95% interval |
|---|---:|---:|
| Directional linear term | −0.0933 | [−0.1679, −0.0217] |
| KL remainder | +0.2537 | [+0.2171, +0.2911] |
| Observed loss increase | +0.1604 | [+0.0996, +0.2143] |

[E] The loss had a favorable first-order change at the matched logits. The larger positive KL remainder determined the sign of the observed change. The largest independent FP64 decomposition discrepancy was 2.18×10⁻¹³ nat across all 564 targets. Full-vocabulary logit RMS difference was 0.920. Intervals resample whole articles and the bounds on the three terms need not add. [Per-article decomposition](mismatch.json)

[E] An injected return can change later decisions. At layer 0 the two models had identical inputs and route sets. The first injected combine produced 2.41% relative RMS drift at the block output. At layer 1, 12.15% of token positions selected a different set of eight experts. At the final layer, this fraction was 51.22% and the block-output drift reached 33.39%. Comparing the two live trajectories directly, 3,756 of 9,216 layer-position route sets differed. Each relative RMS divides the squared differences by the matched trajectory’s energy at that same tensor before taking a square root. Layers are zero-indexed. [All sixteen layers](mismatch.json)

| Layer | Changed top-8 sets | Block-input relative RMS | Normalized expert-input relative RMS | Block-output relative RMS | Injected RMS / local quantization-error RMS |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.00% | 0.00% | 2.41% | 0.20× |
| 1 | 12.15% | 2.41% | 4.24% | 7.26% | 1.81× |
| 2 | 28.12% | 7.26% | 12.75% | 9.76% | 11.84× |
| 7 | 55.73% | 10.08% | 35.09% | 10.27% | 0.11× |
| 15 | 51.22% | 24.77% | 43.92% | 33.39% | 0.23× |

[E] Pooled over the layers, the injected error had 10.0% of predictor RMS and 43.0% of the local return quantization-error RMS. The layer-specific ratio ranged from 0.096× to 11.84×. The direction is a deterministic alternating pattern depending on token/sender key and depth. The study identifies the effect of this repeated intervention on these examples. Consequences of natural FP endpoint differences, the contribution of any individual route switch, and the growth rate after an isolated injection remain unresolved. [Original perturbation](../../phase6/sideinfo/layer.py) · [Replay](mismatch.py)
