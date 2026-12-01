# Predictor simplification on development

[F] Loss and perplexity use complete CPU reference forwards on the 12 development articles per model. Timings include both endpoint predictions, encode and combine on the M4. The transposed-input implementation uses BF16 or inline q8 weights. These development numbers informed the frozen choice. Fresh article scores appear separately.

| Model | Stateless predictor | Dev NLL | PPL | Installed MiB/rank | 96 returns, median µs | p95 µs |
|---|---|---|---|---|---|---|
| OLMoE | int8_on | 3.3915 | 29.71 | 5.156 | 1,342.3 | 1,345.4 |
| OLMoE | shared16_on | 3.4156 | 30.43 | 6.500 | 637.9 | 640.6 |
| OLMoE | shared32_on | 3.4111 | 30.30 | 10.000 | 962.4 | 967.0 |
| OLMoE | shared32_energy | 3.4005 | 29.98 | 10.000 | 973.3 | 976.5 |
| OLMoE | shared8_on | 3.4037 | 30.07 | 5.125 | 484.5 | 486.1 |
| Granite | int8_on | 3.1488 | 23.31 | 3.094 | 741.8 | 743.4 |
| Granite | shared16_on | 3.2052 | 24.66 | 3.375 | 362.3 | 363.2 |
| Granite | shared32_on | 3.1321 | 22.92 | 6.000 | 558.8 | 560.1 |
| Granite | shared32_energy | 3.1788 | 24.02 | 6.000 | 565.2 | 566.9 |
| Granite | shared8_on | 3.2001 | 24.53 | 2.344 | 277.9 | 278.4 |

[E] Shorter ranks reduce predictor work. Inline q8 storage saves parameter capacity but pays for reconstruction in both endpoints. A host or device BF16 expansion cache would use additional memory. Timings for the alternative tiled FP32 predictor and the original dense-weight path remain available at all tested sizes. [All variant sizes](development_quality_cost.csv) · [Tiled device data](tiled) · [Frozen CPU development selection](../algorithms/freeze.json)
