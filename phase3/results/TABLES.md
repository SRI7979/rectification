# Confirmation measurements

## Lambada

| Role(s) | PPL | NLL | Next-token % | Logit RMSE | Changed route % | KiB/target | State KiB/position |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 | 17.620 | 2.86902 | 42.41 | 0.0000 | 0.00 | — | 0.00 |
| Grouped BF16 | 17.610 | 2.86845 | 42.49 | 0.0719 | 4.91 | 315.29 | 0.00 |
| Frozen ordinary | 20.283 | 3.00980 | 41.48 | 0.7965 | 47.69 | 60.09 | 0.00 |
| Frozen v1 CR | 18.857 | 2.93687 | 41.28 | 0.6149 | 42.87 | 60.08 | 28.00 |
| Frozen Echo | 18.821 | 2.93497 | 41.88 | 0.6322 | 43.78 | 60.08 | 128.00 |
| 2b budget ordinary / 2b matched ordinary / 2b temporal codec, ordinary | 19.786 | 2.98500 | 41.65 | 0.7527 | 44.44 | 60.07 | 0.00 |
| 2b rotated ordinary | 19.534 | 2.97217 | 42.09 | 0.6514 | 42.29 | 60.05 | 0.00 |
| 2b proposal / 2b temporal | 18.638 | 2.92519 | 41.74 | 0.5748 | 38.94 | 60.08 | 14.44 |
| 2b compact Echo | 18.713 | 2.92919 | 41.80 | 0.6037 | 40.12 | 60.07 | 28.88 |
| 2b FP32 Echo | 18.744 | 2.93088 | 41.84 | 0.6106 | 40.12 | 60.05 | 128.00 |
| 3b budget ordinary / 3b rotated ordinary / 3b matched ordinary / 3b temporal codec, ordinary | 18.436 | 2.91432 | 41.99 | 0.4264 | 28.49 | 69.89 | 0.00 |
| 3b proposal / 3b temporal | 18.015 | 2.89118 | 42.13 | 0.3082 | 24.74 | 69.89 | 14.44 |
| 3b compact Echo | 18.013 | 2.89109 | 42.18 | 0.3229 | 25.35 | 69.90 | 28.88 |

| Paired NLL comparison | Difference | 95% interval | Adjusted primary interval |
|---|---:|---:|---:|
| 2b proposal minus Native BF16 | +0.05617 | [+0.04422, +0.06849] | — |
| 2b proposal minus Grouped BF16 | +0.05674 | [+0.04508, +0.06877] | — |
| 2b proposal minus Frozen v1 CR | -0.01168 | [-0.03022, +0.00651] | [-0.03420, +0.01085] |
| 2b proposal minus 2b budget ordinary | -0.05981 | [-0.07719, -0.04273] | [-0.08076, -0.03857] |
| 2b proposal minus 2b matched ordinary | -0.05981 | [-0.07719, -0.04273] | — |
| 2b proposal minus 2b rotated ordinary | -0.04698 | [-0.06398, -0.02986] | — |
| 2b proposal minus 2b compact Echo | -0.00400 | [-0.01741, +0.00902] | [-0.02046, +0.01185] |
| 2b temporal minus 2b temporal codec, ordinary | -0.05981 | [-0.07719, -0.04273] | — |
| 3b proposal minus Native BF16 | +0.02216 | [+0.01385, +0.03120] | — |
| 3b proposal minus Grouped BF16 | +0.02273 | [+0.01447, +0.03151] | — |
| 3b proposal minus Frozen v1 CR | -0.04569 | [-0.06091, -0.03037] | — |
| 3b proposal minus 3b budget ordinary | -0.02314 | [-0.03580, -0.01114] | — |
| 3b proposal minus 3b matched ordinary | -0.02314 | [-0.03580, -0.01114] | — |
| 3b proposal minus 3b rotated ordinary | -0.02314 | [-0.03580, -0.01114] | — |
| 3b proposal minus 3b compact Echo | +0.00009 | [-0.00877, +0.00904] | — |
| 3b temporal minus 3b temporal codec, ordinary | -0.02314 | [-0.03580, -0.01114] | — |
| 2b proposal minus 2b FP32 Echo | -0.00569 | [-0.02023, +0.00907] | — |
| 2b FP32 Echo minus 2b compact Echo | +0.00168 | [-0.01048, +0.01438] | — |
| Frozen v1 CR minus Frozen ordinary | -0.07294 | [-0.09087, -0.05501] | — |

## Wiki

| Role(s) | PPL | NLL | Next-token % | Logit RMSE | Changed route % | KiB/target | State KiB/position |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 | 13.525 | 2.60457 | 47.53 | 0.0000 | 0.00 | — | 0.00 |
| Grouped BF16 | 13.504 | 2.60298 | 47.23 | 0.0967 | 4.90 | 310.64 | 0.00 |
| Frozen ordinary | 16.424 | 2.79876 | 44.28 | 0.9830 | 49.30 | 59.21 | 0.00 |
| Frozen v1 CR | 15.464 | 2.73855 | 45.51 | 0.7995 | 44.97 | 59.27 | 28.00 |
| Frozen Echo | 15.313 | 2.72873 | 46.19 | 0.8301 | 45.15 | 59.25 | 128.00 |
| 2b budget ordinary / 2b matched ordinary / 2b temporal codec, ordinary | 15.636 | 2.74960 | 44.80 | 0.9053 | 45.76 | 59.22 | 0.00 |
| 2b rotated ordinary | 14.935 | 2.70369 | 45.96 | 0.8110 | 43.24 | 59.29 | 0.00 |
| 2b proposal / 2b temporal | 15.102 | 2.71480 | 45.29 | 0.7315 | 40.56 | 59.26 | 14.44 |
| 2b compact Echo | 15.091 | 2.71413 | 45.47 | 0.7671 | 41.22 | 59.23 | 28.88 |
| 2b FP32 Echo | 15.245 | 2.72428 | 45.40 | 0.7602 | 41.45 | 59.22 | 128.00 |
| 3b budget ordinary / 3b rotated ordinary / 3b matched ordinary / 3b temporal codec, ordinary | 14.291 | 2.65965 | 47.12 | 0.5295 | 29.10 | 68.87 | 0.00 |
| 3b proposal / 3b temporal | 13.965 | 2.63653 | 46.48 | 0.4120 | 25.28 | 68.90 | 14.44 |
| 3b compact Echo | 14.035 | 2.64156 | 46.86 | 0.4371 | 26.25 | 68.91 | 28.88 |

| Paired NLL comparison | Difference | 95% interval | Adjusted primary interval |
|---|---:|---:|---:|
| 2b proposal minus Native BF16 | +0.11022 | [+0.07824, +0.14409] | — |
| 2b proposal minus Grouped BF16 | +0.11181 | [+0.07906, +0.14708] | — |
| 2b proposal minus Frozen v1 CR | -0.02375 | [-0.05476, +0.00293] | — |
| 2b proposal minus 2b budget ordinary | -0.03480 | [-0.06918, -0.00146] | — |
| 2b proposal minus 2b matched ordinary | -0.03480 | [-0.06918, -0.00146] | — |
| 2b proposal minus 2b rotated ordinary | +0.01111 | [-0.02240, +0.04258] | — |
| 2b proposal minus 2b compact Echo | +0.00067 | [-0.02807, +0.02911] | — |
| 2b temporal minus 2b temporal codec, ordinary | -0.03480 | [-0.06918, -0.00146] | — |
| 3b proposal minus Native BF16 | +0.03195 | [+0.01995, +0.04508] | — |
| 3b proposal minus Grouped BF16 | +0.03354 | [+0.02027, +0.04778] | — |
| 3b proposal minus Frozen v1 CR | -0.10202 | [-0.14943, -0.06311] | — |
| 3b proposal minus 3b budget ordinary | -0.02312 | [-0.04255, -0.01038] | — |
| 3b proposal minus 3b matched ordinary | -0.02312 | [-0.04255, -0.01038] | — |
| 3b proposal minus 3b rotated ordinary | -0.02312 | [-0.04255, -0.01038] | — |
| 3b proposal minus 3b compact Echo | -0.00504 | [-0.02441, +0.01371] | — |
| 3b temporal minus 3b temporal codec, ordinary | -0.02312 | [-0.04255, -0.01038] | — |
| 2b proposal minus 2b FP32 Echo | -0.00949 | [-0.02853, +0.01128] | — |
| 2b FP32 Echo minus 2b compact Echo | +0.01015 | [-0.01498, +0.03372] | — |
| Frozen v1 CR minus Frozen ordinary | -0.06022 | [-0.09626, -0.02523] | — |

Identical configurations share a row. Wire and state values apply to the expert-return leg and allocated residual state. The FP64 scorer evaluates all vocabulary entries at scored positions. Routing changes count unordered top-eight sets at each real position and layer. The primary family uses 98.333% intervals. [Absolute intervals](intervals.csv) · [All paired endpoints](paired.csv) · [Byte and timing components](summary.csv)
