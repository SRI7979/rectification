# Descriptive robustness · detailed results

[F] Brackets give nominal 95% intervals from paired whole-article bootstrap resampling. Accuracy and route-change differences use percentage points. Both-leg bytes include unscored final input positions and use scored next-token targets as the denominator. KiB denotes 1,024 bytes. Logit RMSE and changed unordered top-eight expert sets use grouped BF16 as the reference.

[D] Each model has four WikiText articles at 512 positions, two at 2,048 positions and twelve shared Python excerpts originally cut at 128 OLMoE positions. Granite retokenizes those excerpts. Bootstrap intervals on two or four independent articles have little resolution and provide no reliable noninferiority assessment. Python results measure teacher-forced source likelihood.

## OLMoE · WikiText · 512 input positions

[D] 4 independent articles contributed 2,044 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 2.16683 [2.07789, 2.25577] | 8.731 [7.988, 9.543] | 54.45 [52.79, 55.77] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 2.16632 [2.07790, 2.25474] | 8.726 [7.988, 9.533] | 54.26 [52.94, 55.58] | 0.1458 [0.1347, 0.1562] | 9.13 [8.44, 9.66] |
| Matched ordinary | 2.17366 [2.08309, 2.26422] | 8.790 [8.029, 9.624] | 54.50 [52.89, 55.92] | 0.2502 [0.2282, 0.2629] | 17.43 [16.92, 18.26] |
| R1 · selective route mean (finalist) | 2.17020 [2.07585, 2.26455] | 8.760 [7.971, 9.627] | 54.11 [52.84, 55.38] | 0.2433 [0.2203, 0.2602] | 17.44 [16.98, 18.15] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 310.12 [309.61, 310.62] | 309.79 [309.29, 310.29] | 619.91 [618.90, 620.91] | 0.00 [0.00, 0.00] | 77.146 [77.021, 77.271] |
| Joint FP8 (primary) | 158.23 [157.98, 158.47] | 157.90 [157.65, 158.14] | 316.12 [315.63, 316.61] | 3.42 [2.64, 4.21] | 77.140 [77.021, 77.260] |
| Matched ordinary | 141.22 [141.03, 141.43] | 136.42 [136.21, 136.65] | 277.64 [277.24, 278.08] | 5.58 [5.14, 5.87] | 77.182 [77.061, 77.303] |
| R1 · selective route mean (finalist) | 141.16 [140.93, 141.37] | 136.37 [136.15, 136.63] | 277.53 [277.08, 278.00] | 5.72 [4.55, 6.65] | 77.147 [77.025, 77.252] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 2,044 | 649,093,371 | 648,404,832 | 1,297,498,203 | 0 |
| Joint FP8 (primary) | 2,044 | 331,175,351 | 330,486,800 | 661,662,151 | 0 |
| Matched ordinary | 2,044 | 295,580,953 | 285,538,176 | 581,119,129 | 0 |
| R1 · selective route mean (finalist) | 2,044 | 295,445,988 | 285,434,832 | 580,880,820 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.00388 [-0.00290, +0.01022] | -0.15 [-0.20, -0.05] | +0.0975 [+0.0838, +0.1057] | +8.31 [+7.54, +9.09] | +12.21 [+12.17, +12.26] |
| Matched ordinary | -0.00346 [-0.01234, +0.00543] | -0.39 [-1.08, +0.29] | -0.0068 [-0.0116, -0.0026] | +0.01 [-0.10, +0.07] | +0.04 [+0.00, +0.07] |

## OLMoE · WikiText · 2,048 input positions

[D] 2 independent articles contributed 4,094 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 1.78225 [1.59321, 1.97130] | 5.943 [4.920, 7.180] | 57.67 [54.71, 60.63] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 1.78299 [1.59468, 1.97131] | 5.948 [4.927, 7.180] | 57.60 [54.81, 60.38] | 0.1331 [0.1277, 0.1383] | 9.43 [9.26, 9.61] |
| Matched ordinary | 1.78602 [1.59894, 1.97311] | 5.966 [4.948, 7.193] | 57.57 [54.37, 60.77] | 0.2169 [0.2042, 0.2290] | 17.15 [16.88, 17.42] |
| R1 · selective route mean (finalist) | 1.78786 [1.59974, 1.97598] | 5.977 [4.952, 7.214] | 57.28 [54.27, 60.28] | 0.2081 [0.1955, 0.2199] | 17.29 [16.86, 17.71] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 309.81 [308.36, 311.27] | 309.49 [308.03, 310.94] | 619.30 [616.40, 622.21] | 0.00 [0.00, 0.00] | 77.071 [76.709, 77.432] |
| Joint FP8 (primary) | 158.07 [157.34, 158.79] | 157.74 [157.01, 158.46] | 315.80 [314.35, 317.26] | 2.37 [2.15, 2.59] | 77.063 [76.708, 77.418] |
| Matched ordinary | 141.03 [140.68, 141.39] | 136.31 [135.94, 136.67] | 277.34 [276.62, 278.06] | 5.03 [4.45, 5.62] | 77.088 [76.735, 77.442] |
| R1 · selective route mean (finalist) | 141.01 [140.66, 141.36] | 136.29 [135.93, 136.65] | 277.30 [276.60, 278.01] | 4.49 [4.45, 4.54] | 77.076 [76.725, 77.427] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 4,094 | 1,298,822,275 | 1,297,447,024 | 2,596,269,299 | 0 |
| Joint FP8 (primary) | 4,094 | 662,654,735 | 661,279,616 | 1,323,934,351 | 0 |
| Matched ordinary | 4,094 | 591,239,958 | 571,432,416 | 1,162,672,374 | 0 |
| R1 · selective route mean (finalist) | 4,094 | 591,158,910 | 571,359,856 | 1,162,518,766 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.00486 [+0.00467, +0.00506] | -0.32 [-0.54, -0.10] | +0.0750 [+0.0678, +0.0816] | +7.85 [+7.60, +8.10] | +12.19 [+12.01, +12.37] |
| Matched ordinary | +0.00183 [+0.00080, +0.00287] | -0.29 [-0.49, -0.10] | -0.0089 [-0.0091, -0.0086] | +0.14 [-0.02, +0.29] | +0.01 [+0.01, +0.02] |

## OLMoE · Python source · shared excerpts

[D] 12 independent source files contributed 1,524 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 1.76820 [1.58850, 1.97111] | 5.860 [4.896, 7.179] | 61.29 [56.56, 65.35] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 1.77225 [1.59134, 1.97670] | 5.884 [4.910, 7.219] | 61.29 [56.50, 65.42] | 0.1127 [0.1056, 0.1204] | 8.89 [8.21, 9.58] |
| Matched ordinary | 1.77209 [1.59202, 1.97421] | 5.883 [4.914, 7.201] | 61.48 [56.96, 65.35] | 0.2244 [0.2119, 0.2383] | 17.05 [16.28, 17.83] |
| R1 · selective route mean (finalist) | 1.77696 [1.59679, 1.97949] | 5.912 [4.937, 7.239] | 61.61 [56.89, 65.62] | 0.2088 [0.1992, 0.2189] | 16.65 [16.02, 17.27] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 310.57 [309.40, 311.64] | 310.24 [309.07, 311.31] | 620.82 [618.46, 622.95] | 0.00 [0.00, 0.00] | 77.259 [76.966, 77.525] |
| Joint FP8 (primary) | 158.52 [157.87, 159.10] | 158.19 [157.54, 158.77] | 316.71 [315.41, 317.87] | 2.03 [1.31, 2.76] | 77.283 [76.965, 77.568] |
| Matched ordinary | 140.78 [140.19, 141.33] | 136.12 [135.55, 136.67] | 276.90 [275.73, 278.00] | 4.27 [3.41, 5.12] | 77.282 [76.983, 77.555] |
| R1 · selective route mean (finalist) | 140.83 [140.24, 141.37] | 136.17 [135.60, 136.70] | 277.00 [275.84, 278.07] | 4.20 [3.22, 5.18] | 77.307 [77.011, 77.566] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 1,524 | 484,675,711 | 484,159,216 | 968,834,927 | 0 |
| Joint FP8 (primary) | 1,524 | 247,381,399 | 246,864,784 | 494,246,183 | 0 |
| Matched ordinary | 1,524 | 219,695,270 | 212,425,536 | 432,120,806 | 0 |
| R1 · selective route mean (finalist) | 1,524 | 219,776,916 | 212,505,184 | 432,282,100 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.00471 [-0.00121, +0.01069] | +0.33 [-0.46, +1.05] | +0.0961 [+0.0901, +0.1026] | +7.76 [+7.39, +8.06] | +12.54 [+12.44, +12.63] |
| Matched ordinary | +0.00487 [-0.00068, +0.01000] | +0.13 [-0.72, +1.05] | -0.0155 [-0.0242, -0.0088] | -0.41 [-1.12, +0.19] | -0.04 [-0.09, +0.01] |

## Granite · WikiText · 512 input positions

[D] 4 independent articles contributed 2,044 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 2.14289 [1.93995, 2.34583] | 8.524 [6.958, 10.442] | 54.40 [51.86, 56.95] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 2.14370 [1.94317, 2.34422] | 8.531 [6.981, 10.425] | 54.50 [51.86, 57.14] | 0.1808 [0.1671, 0.1931] | 8.60 [8.11, 9.21] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 2.15509 [1.94476, 2.36541] | 8.629 [6.992, 10.648] | 54.84 [52.35, 57.34] | 0.2875 [0.2760, 0.2986] | 13.97 [13.14, 14.93] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 242.25 [241.29, 242.75] | 241.76 [240.80, 242.26] | 484.01 [482.10, 485.02] | 0.00 [0.00, 0.00] | 119.943 [119.468, 120.192] |
| Joint FP8 (primary) | 124.19 [123.71, 124.47] | 123.70 [123.22, 123.98] | 247.88 [246.93, 248.45] | 3.47 [3.13, 3.82] | 119.947 [119.487, 120.220] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 124.18 [123.69, 124.45] | 96.03 [95.67, 96.27] | 220.21 [219.35, 220.72] | 4.94 [3.82, 6.21] | 119.940 [119.463, 120.198] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 2,044 | 507,049,878 | 506,018,496 | 1,013,068,374 | 0 |
| Joint FP8 (primary) | 2,044 | 259,931,865 | 258,900,576 | 518,832,441 | 0 |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 2,044 | 259,918,218 | 201,002,848 | 460,921,066 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.01139 [+0.00057, +0.02548] | +0.34 [-0.24, +1.08] | +0.1067 [+0.1023, +0.1120] | +5.36 [+5.08, +5.67] | +11.16 [+11.13, +11.18] |
| A1 · adaptive ordinary return | +0.00000 [+0.00000, +0.00000] | +0.00 [+0.00, +0.00] | +0.0000 [+0.0000, +0.0000] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

## Granite · WikiText · 2,048 input positions

[D] 2 independent articles contributed 4,094 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 1.76657 [1.60434, 1.92880] | 5.851 [4.975, 6.881] | 58.65 [56.52, 60.77] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 1.76625 [1.60528, 1.92721] | 5.849 [4.979, 6.870] | 58.57 [56.18, 60.97] | 0.1504 [0.1433, 0.1572] | 7.64 [7.12, 8.17] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 1.77015 [1.60530, 1.93499] | 5.872 [4.979, 6.924] | 58.50 [56.08, 60.92] | 0.2414 [0.2241, 0.2575] | 12.92 [11.88, 13.96] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 241.59 [240.29, 242.90] | 241.10 [239.80, 242.40] | 482.69 [480.09, 485.30] | 0.00 [0.00, 0.00] | 119.616 [118.969, 120.262] |
| Joint FP8 (primary) | 123.85 [123.17, 124.54] | 123.36 [122.68, 124.05] | 247.22 [245.85, 248.59] | 3.30 [3.22, 3.37] | 119.624 [118.959, 120.290] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 123.87 [123.21, 124.53] | 95.81 [95.31, 96.31] | 219.68 [218.52, 220.84] | 4.52 [4.35, 4.69] | 119.639 [119.002, 120.277] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 4,094 | 1,012,816,818 | 1,010,753,184 | 2,023,570,002 | 0 |
| Joint FP8 (primary) | 4,094 | 519,231,078 | 517,167,552 | 1,036,398,630 | 0 |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 4,094 | 519,296,457 | 401,661,760 | 920,958,217 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.00390 [+0.00001, +0.00778] | -0.07 [-0.10, -0.05] | +0.0910 [+0.0809, +0.1003] | +5.28 [+4.76, +5.79] | +11.14 [+11.11, +11.16] |
| A1 · adaptive ordinary return | +0.00000 [+0.00000, +0.00000] | +0.00 [+0.00, +0.00] | +0.0000 [+0.0000, +0.0000] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

## Granite · Python source · shared excerpts

[D] 12 independent source files contributed 1,364 scored next-token targets.

| Policy | NLL (nat/target) | Perplexity | Next-token accuracy (%) | Logit RMSE | Changed routes (%) |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 2.12425 [1.91308, 2.33738] | 8.367 [6.774, 10.354] | 56.67 [51.38, 61.79] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] |
| Joint FP8 (primary) | 2.12234 [1.91111, 2.33540] | 8.351 [6.761, 10.334] | 56.45 [51.12, 61.76] | 0.1587 [0.1488, 0.1686] | 7.79 [7.21, 8.42] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 2.13299 [1.92626, 2.34136] | 8.440 [6.864, 10.395] | 56.23 [51.44, 61.06] | 0.2534 [0.2396, 0.2685] | 13.34 [12.71, 14.01] |

| Policy | Dispatch KiB/target | Return KiB/target | Total KiB/target | Changed top-1 logits (%) | Messages/target |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 242.60 [242.20, 243.08] | 242.11 [241.70, 242.58] | 484.71 [483.90, 485.66] | 0.00 [0.00, 0.00] | 120.114 [119.914, 120.351] |
| Joint FP8 (primary) | 124.34 [124.16, 124.55] | 123.84 [123.67, 124.05] | 248.18 [247.83, 248.60] | 3.37 [2.30, 4.47] | 120.087 [119.919, 120.291] |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 124.35 [124.15, 124.58] | 95.79 [95.63, 95.97] | 220.13 [219.78, 220.54] | 4.99 [3.75, 6.28] | 120.098 [119.904, 120.322] |

| Policy | Targets | Dispatch bytes | Return bytes | Total bytes | Peak feedback ledger bytes/batch |
|---|---:|---:|---:|---:|---:|
| Grouped BF16 | 1,364 | 338,850,717 | 338,157,504 | 677,008,221 | 0 |
| Joint FP8 (primary) | 1,364 | 173,664,882 | 172,971,744 | 346,636,626 | 0 |
| A1 · adaptive ordinary return (finalist = matched ordinary) | 1,364 | 173,679,768 | 133,790,128 | 307,469,896 | 0 |

### Paired differences

| Finalist comparator | Δ NLL (nat/target) | Δ accuracy (pp) | Δ logit RMSE | Δ changed routes (pp) | Total-byte reduction (%) |
|---|---:|---:|---:|---:|---:|
| Joint FP8 | +0.01065 [-0.00025, +0.02313] | -0.22 [-1.11, +0.67] | +0.0947 [+0.0862, +0.1032] | +5.56 [+5.22, +5.92] | +11.30 [+11.24, +11.36] |
| A1 · adaptive ordinary return | +0.00000 [+0.00000, +0.00000] | +0.00 [+0.00, +0.00] | +0.0000 [+0.0000, +0.0000] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

