# Fresh confirmation · detailed results

[F] Brackets give nominal 95% intervals from paired whole-article bootstrap resampling. Accuracy and route-change differences use percentage points. Both-leg bytes include unscored final input positions and use scored next-token targets as the denominator. KiB denotes 1,024 bytes. Logit RMSE and changed unordered top-eight expert sets use grouped BF16 as the reference.

[F] Formal one-sided tests use α = 0.00625. Each endpoint must satisfy the registered limit under both upper-bound estimators. The cost statistic is finalist minus 0.90 times primary bytes per target, or finalist minus 1.005 times matched-ordinary bytes per target. The NLL test uses finalist minus comparator. The paired descriptive intervals use a different confidence level.

## OLMoE

[D] 1,536 independent articles contributed 96,768 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 3.05016 [3.02392, 3.07684] | 21.119 [20.572, 21.690] | 43.49 [43.07, 43.92] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 3.05158 [3.02540, 3.07826] | 21.149 [20.602, 21.721] | 43.54 [43.11, 43.96] | 0.1529 [0.1510, 0.1548] | 9.72 [9.64, 9.81] |
| Matched ordinary | 3.06160 [3.03532, 3.08816] | 21.362 [20.808, 21.937] | 43.37 [42.95, 43.79] | 0.2768 [0.2742, 0.2795] | 19.96 [19.84, 20.08] |
| R1 · selective route mean (finalist) | 3.05879 [3.03245, 3.08550] | 21.302 [20.748, 21.878] | 43.48 [43.06, 43.90] | 0.2612 [0.2586, 0.2639] | 19.23 [19.11, 19.34] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 314.34 [314.21, 314.47] | 314.01 [313.88, 314.14] | 628.35 [628.09, 628.61] | 0.00 [0.00, 0.00] | 78.197 [78.164, 78.230] |
| Joint FP8 (primary) | 160.38 [160.31, 160.45] | 160.05 [159.98, 160.11] | 320.43 [320.30, 320.56] | 4.32 [4.18, 4.46] | 78.191 [78.159, 78.223] |
| Matched ordinary | 143.01 [142.95, 143.07] | 138.15 [138.09, 138.21] | 281.16 [281.04, 281.28] | 8.30 [8.10, 8.48] | 78.185 [78.153, 78.218] |
| R1 · selective route mean (finalist) | 143.01 [142.94, 143.07] | 138.14 [138.08, 138.20] | 281.15 [281.03, 281.27] | 7.67 [7.49, 7.85] | 78.182 [78.149, 78.214] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 96,768 | 31,148,385,333 | 31,115,364,192 | 62,263,749,525 | 0 |
| Joint FP8 (primary) | 96,768 | 15,892,170,794 | 15,859,149,248 | 31,751,320,042 | 0 |
| Matched ordinary | 96,768 | 14,171,189,178 | 13,689,290,656 | 27,860,479,834 | 0 |
| R1 · selective route mean (finalist) | 96,768 | 14,170,481,954 | 13,688,690,688 | 27,859,172,642 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.00721 [+0.00559, +0.00882] | -0.06 [-0.16, +0.05] | +0.1083 [+0.1070, +0.1097] | +9.50 [+9.41, +9.60] | +12.26 [+12.25, +12.27] |
| Matched ordinary | -0.00281 [-0.00459, -0.00106] | +0.11 [+0.00, +0.22] | -0.0156 [-0.0167, -0.0145] | -0.74 [-0.83, -0.65] | +0.00 [-0.01, +0.02] |

### Registered endpoints

| Comparator / endpoint | Estimate | Upper t | Upper bootstrap | Threshold | Passed |
|---|---:|---:|---:|---:|---:|
| primary / NLL | +0.007205 | +0.009292 | +0.009261 | strictly below +0.004988 | no |
| primary / adjusted bytes/target | -7,409.63 | -7,359.46 | -7,359.51 | at most +0.00 | yes |
| ordinary / NLL | -0.002808 | -0.000565 | -0.000560 | strictly below +0.000000 | yes |
| ordinary / adjusted bytes/target | -1,453.06 | -1,413.23 | -1,412.89 | at most +0.00 | yes |

## Granite

[D] 2,048 independent articles contributed 159,157 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 2.85347 [2.83111, 2.87563] | 17.348 [16.964, 17.737] | 45.51 [45.17, 45.84] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 2.85618 [2.83382, 2.87828] | 17.395 [17.010, 17.784] | 45.50 [45.16, 45.84] | 0.1978 [0.1956, 0.2000] | 9.18 [9.12, 9.24] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 2.86428 [2.84198, 2.88649] | 17.536 [17.150, 17.930] | 45.36 [45.03, 45.70] | 0.3151 [0.3119, 0.3183] | 15.46 [15.37, 15.54] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 244.62 [244.57, 244.68] | 244.12 [244.07, 244.18] | 488.75 [488.63, 488.86] | 0.00 [0.00, 0.00] | 121.116 [121.088, 121.144] |
| Joint FP8 (primary) | 125.40 [125.37, 125.43] | 124.90 [124.87, 124.93] | 250.30 [250.24, 250.36] | 5.05 [4.94, 5.16] | 121.115 [121.087, 121.143] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 125.40 [125.37, 125.43] | 96.95 [96.93, 96.98] | 222.35 [222.30, 222.40] | 7.72 [7.58, 7.86] | 121.116 [121.088, 121.144] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 159,157 | 39,867,856,311 | 39,786,613,440 | 79,654,469,751 | 0 |
| Joint FP8 (primary) | 159,157 | 20,437,037,619 | 20,355,793,920 | 40,792,831,539 | 0 |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 159,157 | 20,437,186,809 | 15,801,116,640 | 36,238,303,449 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.00809 [+0.00675, +0.00944] | -0.14 [-0.22, -0.06] | +0.1173 [+0.1155, +0.1192] | +6.27 [+6.22, +6.34] | +11.17 [+11.16, +11.17] |
| A1 · adaptive ordinary return | +0.00000 [+0.00000, +0.00000] | +0.00 [+0.00, +0.00] | +0.0000 [+0.0000, +0.0000] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

### Registered endpoints

| Comparator / endpoint | Estimate | Upper t | Upper bootstrap | Threshold | Passed |
|---|---:|---:|---:|---:|---:|
| primary / NLL | +0.008093 | +0.009797 | +0.009812 | strictly below +0.004988 | no |
| primary / adjusted bytes/target | -2,986.01 | -2,968.01 | -2,968.01 | at most +0.00 | yes |
| ordinary / NLL | +0.000000 | +0.000000 | +0.000000 | strictly below +0.000000 | no |
| ordinary / adjusted bytes/target | -1,138.45 | -1,138.12 | -1,138.11 | at most +0.00 | yes |

