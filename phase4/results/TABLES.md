# Frozen evaluation tables

[F] WikiText uses 160 distinct articles (10,080 predicted tokens). ARC-Challenge uses 192 separate questions. Multiple roles can share all parameters and one physical run. The tables derive from the raw per-item score and byte records. [Role definitions](freeze.json) · [All endpoints](summary.csv) · [Absolute intervals](intervals.csv) · [Paired intervals](paired.csv)

## WikiText confirmation

[E] Smaller NLL, logit RMSE and changed-route fractions favor closer fidelity. Higher next-token accuracy is better. All token scores are teacher-forced.

| Configuration | NLL | PPL | Next-token accuracy | Logit RMSE | Changed top-8 sets | Returned KiB/target |
|---|---:|---:|---:|---:|---:|---:|
| Native BF16 | 3.02577 | 20.610 | 43.71% | 0.0000 | 0.00% | — |
| Grouped BF16 | 3.02606 | 20.616 | 43.65% | 0.0906 | 5.04% | 313.91 |
| **Fitted 2b · shared rank 32 + single EMA (q8, g=0.75, β=0.3)** | 3.08825 | 21.939 | 43.01% | 0.5995 | 38.71% | 59.85 |
| Rotated 2b LS · ordinary | 3.16134 | 23.602 | 41.85% | 0.8239 | 44.56% | 59.88 |
| Fitted 2b · ordinary | 3.20814 | 24.733 | 41.46% | 0.9061 | 46.46% | 59.83 |
| Fitted 2b · expert mean + dual EMA (q8, g=0.75) | 3.10544 | 22.319 | 42.83% | 0.6635 | 42.31% | 59.85 |
| Fitted 2b · CR (q8, g=0.75) | 3.12852 | 22.840 | 42.66% | 0.6995 | 40.93% | 59.82 |
| Rotated 2b LS · dual EMA (q8, g=0.75) | 3.09095 | 21.998 | 42.59% | 0.6293 | 40.54% | 59.86 |
| Signed rotated 3b · CR (q8, g=0.75) | 3.11178 | 22.461 | 42.57% | 0.6254 | 38.08% | 61.07 |
| Fitted 2b · shared rank 32 stateless | 3.12838 | 22.837 | 42.27% | 0.7193 | 43.05% | 59.84 |
| Fitted 2b · shared rank 32 + CR (q8, g=0.75) | 3.08317 | 21.827 | 43.02% | 0.5872 | 38.45% | 59.84 |
| Fitted 2b · shared rank 32 + dual EMA (q8, g=0.75) | 3.09671 | 22.125 | 42.42% | 0.6143 | 39.11% | 59.84 |

## Principal family

[E] Differences are frozen primary minus comparator in nat/target. The intervals resample entire articles in pairs. Negative differences favor the primary.

| Comparator | Configuration | Difference | Paired 95% | Family-adjusted 98.333% |
|---|---|---:|---|---|
| dual | Fitted 2b · expert mean + dual EMA (q8, g=0.75) | -0.01719 | [-0.0302, -0.0040] | [-0.0334, -0.0013] |
| ordinary | Rotated 2b LS · ordinary | -0.07309 | [-0.0878, -0.0579] | [-0.0912, -0.0548] |
| single | Fitted 2b · shared rank 32 + single EMA (q8, g=0.75, β=0.3) | +0.00000 | [0.0000, 0.0000] | [0.0000, 0.0000] |

## Cost on the same articles

[E] CPU seconds cover the intervened model, including the host-side instrumented codec. The timing includes page residency and chunk-order effects. Persistent capacity is separate from transient workspace. Dispatch assumes one token record per active remote sender with the exact sender-local expert IDs and BF16 gates.

| Configuration | Packet B | Return / dispatch MiB | Return saving vs grouped BF16 | Both-leg saving | State B/padded position | Replicated predictor MiB/rank | Active M4 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped BF16 | 4112 | 3090.06 / 3093.34 | 0.00% | 0.00% | 0 | 0.0 | 337.0 |
| Fitted 2b · shared rank 32 + single EMA (q8, g=0.75, β=0.3) | 784 | 589.10 / 3093.05 | 80.94% | 40.45% | 14,784 | 10.0 | 389.6 |
| Rotated 2b LS · ordinary | 784 | 589.41 / 3094.70 | 80.93% | 40.42% | 0 | 0.0 | 358.9 |
| Fitted 2b · ordinary | 784 | 588.93 / 3092.14 | 80.94% | 40.47% | 0 | 0.0 | 356.3 |
| Fitted 2b · expert mean + dual EMA (q8, g=0.75) | 784 | 589.18 / 3093.49 | 80.93% | 40.44% | 29,568 | 4.0 | 388.5 |
| Fitted 2b · CR (q8, g=0.75) | 784 | 588.85 / 3091.72 | 80.94% | 40.48% | 14,784 | 0.0 | 699.3 |
| Rotated 2b LS · dual EMA (q8, g=0.75) | 784 | 589.27 / 3093.94 | 80.93% | 40.43% | 29,568 | 0.0 | 369.8 |
| Signed rotated 3b · CR (q8, g=0.75) | 800 | 601.18 / 3093.37 | 80.54% | 40.25% | 14,784 | 0.0 | 392.2 |
| Fitted 2b · shared rank 32 stateless | 784 | 589.08 / 3092.92 | 80.94% | 40.45% | 0 | 10.0 | 375.4 |
| Fitted 2b · shared rank 32 + CR (q8, g=0.75) | 784 | 589.01 / 3092.59 | 80.94% | 40.46% | 14,784 | 10.0 | 378.9 |
| Fitted 2b · shared rank 32 + dual EMA (q8, g=0.75) | 784 | 589.05 / 3092.81 | 80.94% | 40.46% | 29,568 | 10.0 | 387.5 |

## ARC-Challenge

[E] Question accuracy and restricted-choice NLL use the final answer-letter logits. These are descriptive secondary intervals. WikiText model selection used no ARC outcomes.

| Configuration | Correct / questions | Accuracy | Item bootstrap 95% | Restricted-choice NLL |
|---|---:|---:|---|---:|
| Native BF16 | 118/192 | 61.46% | [0.547, 0.682] | 0.9385 |
| Fitted 2b · shared rank 32 + single EMA (q8, g=0.75, β=0.3) | 115/192 | 59.90% | [0.531, 0.667] | 0.9837 |
| Rotated 2b LS · ordinary | 120/192 | 62.50% | [0.557, 0.693] | 0.9488 |
| Fitted 2b · ordinary | 109/192 | 56.77% | [0.500, 0.635] | 1.0408 |
| Fitted 2b · expert mean + dual EMA (q8, g=0.75) | 107/192 | 55.73% | [0.490, 0.625] | 1.0669 |
| Fitted 2b · CR (q8, g=0.75) | 107/192 | 55.73% | [0.490, 0.625] | 0.9806 |

[E] Detailed endpoint costs, packet fields, logical state traffic, temporary workspace, per-layer router changes and per-item loss are available in the machine-readable files. [Full summary](summary.csv) · [Article batches](confirm/) · [Question batches](arc/)
