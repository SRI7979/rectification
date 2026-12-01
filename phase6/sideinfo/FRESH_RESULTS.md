# Joint FP8 precision on 48 fresh OLMoE articles

[F] This secondary audit was frozen after an initial development observation and before reading fresh scores. It uses the first 48 articles in the Phase 6 OLMoE confirmation manifest. The high-rate primary and this audit share inputs, and are statistically dependent. Each layer used actual serialized dispatch and return buffers, CPU expert computation on decoded activations and independently reset per-forward histories. There were 3,024 next-token targets. [Prespecified analysis](FRESH.md) · [Freeze and input hashes](results/secondary/freeze.json)

| Path | PPL | Top-1 | Logit RMSE | Routing change | Dispatch KiB/target | Return KiB/target | Total KiB/target |
|---|---|---|---|---|---|---|---|
| Native BF16 | 20.057 | 43.95% | 0.000 | 0.00% | — | — | — |
| BF16 / grouped BF16 | 20.072 | 43.92% | 0.095 | 5.16% | 314.33 | 314.00 | 628.34 |
| BF16 / predictive single | 20.762 | 43.58% | 0.598 | 39.03% | 314.33 | 59.87 | 374.20 |
| FP8 / block FP8 | 20.080 | 44.18% | 0.150 | 9.86% | 160.39 | 160.06 | 320.45 |
| FP8 / predictive single, matched | 21.284 | 42.59% | 0.597 | 39.15% | 160.32 | 59.84 | 220.16 |

[E] The designated joint test passed. For FP8/FP8 minus BF16-dispatch predictive 2-bit, the table gives paired mean differences and upper one-sided 97.5% t bounds. The rule requires both upper bounds below zero.

| Metric | Difference | Upper 97.5% | Paired bootstrap 95% |
|---|---|---|---|
| NLL (nat/target) | -0.03335 | -0.01464 | [-0.0511, -0.01527] |
| Dispatch (KiB/target) | -153.93595 | -153.48846 | [-154.36663, -153.50106] |
| Return (KiB/target) | +100.19281 | +100.44530 | [99.94683, 100.43861] |
| Both legs (KiB/target) | -53.74315 | -53.41159 | [-54.05917, -53.42384] |

[E] FP8/FP8’s excess NLL over native was +0.00116 nat/token, with a one-sided 97.5% upper bound of +0.00607. The registered 2% threshold corresponds to 0.01980 nat/token. This supplementary panel was sized for feasibility. The principal three-/four-bit noninferiority study retains its own frozen design.

[E] Holding FP8 dispatch fixed, changing from FP8 combines to predictive two-bit combines reduced total bytes per target by 31.3%. The paired change in NLL was +0.05820 nat/token [nominal 95% +0.03952, +0.07666]. Next-token accuracy changed by -1.59 percentage points. This smaller-packet operating point remains a bandwidth–quality trade-off.

[F] The absolute results and every pairwise contrast are available below. Complete packet bytes describe the application representation under this placement. They exclude physical collective padding, count exchange and link headers. Inference latency and GPU network performance require the corresponding implementations and hardware. [All paired contrasts](results/secondary/summary.json) · [Per-article records](results/secondary)
