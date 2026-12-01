# Phase 5 predictive coding study

[F] The study reused 48 Phase 4 fit articles and 12 development articles. The freeze bound parameters, decisions, code and development outputs before 48 new articles were sampled from the WikiText-2 raw training split. The split excludes prior article allocations and titles occurring in the historical validation and test splits. Both models saw the same underlying fresh article spans. Each model used its own tokenizer. Articles supply the independent units for the 16,000-draw paired bootstrap. All intervals below have nominal 95% coverage for individual contrasts. [Selection](freeze.json) · [Fresh article manifest](../inputs/validation.json) · [Protocol](PROTOCOL.md)

[E] Six OLMoE and four Granite development arms reproduced all 12 historical article records exactly for NLL, top-1 count, logit SSE/max, missing expert counts and depthwise top-8 changes. The comparison includes OLMoE shared32 stateless and single-history, and the Granite mean failure. [Historical replication](results/replication.json)

## OLMoE-1B-7B-0125

[E] Fixed grouped development traces include 44,445 remote messages. The entries below give mean per-message SSE divided by message energy, relative to ordinary encoding. The last column gives the fraction of messages using the energy-gated prediction. Three-level scaling, range and sample screening use sender information. The oracle retains the better of two complete encodings for each message.

| Predictor | Always on | Energy | Three-level | Group range | Sampled SSE | Two-encode oracle | Matched random | Static | Energy use |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean | 1.147 | 0.922 | 0.914 | 0.921 | 0.934 | 0.920 | 1.062 | 0.977 | 60.1% |
| shared32 | 0.998 | 0.902 | 0.893 | 0.901 | 0.913 | 0.899 | 0.987 | 0.962 | 63.5% |

[E] Ratios of normalized error for energy gating versus exact count-matched random masking, with paired development article intervals, were mean 0.868 [0.857, 0.881], shared32 0.914 [0.908, 0.919]. These observations use a common, fixed grouped-BF16 trajectory. [Trace uncertainty](results/trace_intervals.json)

[E] Lowest-energy quartile by layer, compared with ordinary reconstruction on the same messages.

| Predictor | Always-on SSE | Gated SSE | Always-on normalized SSE | Gated normalized SSE | Prediction use |
|---|---:|---:|---:|---:|---:|
| mean | 0.903× | 0.829× | 1.606× | 0.965× | 29.5% |
| shared32 | 0.795× | 0.760× | 1.273× | 0.954× | 31.8% |

[E] Full-model development outcomes. Decisions used token-weighted NLL. A shared predictor stores one set of weights per virtual rank. The development timing and RMS error of each physically reconstructed parameter set are available separately. [All reduced-precision and rank runs](results/olmoe/dev/)

| Development method | NLL | PPL | Accuracy | Top-8 set changed | Used prediction |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 3.3151 | 27.53 | 41.7% | 0.0% | — |
| Fitted ordinary | 3.4996 | 33.10 | 39.4% | 45.6% | — |
| Rotated ordinary | 3.4295 | 30.86 | 39.9% | 44.4% | — |
| Rotated dual EMA | 3.3699 | 29.08 | 40.6% | 40.1% | — |
| Shared rank 32, always on | 3.4111 | 30.30 | 40.1% | 42.6% | 100.0% |
| Shared rank 32, energy gate | 3.4005 | 29.98 | 40.6% | 42.8% | 63.4% |
| Shared rank 32, static bypass | 3.4677 | 32.06 | 38.5% | 46.0% | 18.3% |
| Shared rank 32, fit-rate random | 3.4262 | 30.76 | 40.1% | 44.8% | 67.0% |
| Shared rank 8, always on | 3.4037 | 30.07 | 39.7% | 42.3% | 100.0% |
| Shared rank 16, always on | 3.4156 | 30.43 | 39.5% | 42.6% | 100.0% |
| INT8 shared rank 32, always on | 3.3915 | 29.71 | 39.5% | 42.4% | 100.0% |
| BF16 latent, always on | 3.4240 | 30.69 | 39.5% | 42.7% | 100.0% |
| Shared rank 32, always on + single EMA | 3.3711 | 29.11 | 41.0% | 38.4% | 100.0% |
| Shared rank 32, energy gate + single EMA | 3.3647 | 28.93 | 39.9% | 38.1% | 63.5% |

[F] The selected reduced predictor was **INT8 shared rank 32, always on**. Eligible reduced variants were Shared rank 8, always on, Shared rank 16, always on, INT8 shared rank 32, always on. The shared32 group-range, three-level, and sampled-error gates each missed the 10% incremental development-trace threshold. The strength selection occupied existing bits in the same 16-byte return header.

### Independent validation

[E] 48 articles provide 3,024 next-token targets. The top-8 measure counts token-layer positions whose expert set changed relative to native. RMSE covers all logits at scored positions. The last two columns are actual serialized return sizes and modeled BF16 dispatch volumes using observed routes.

| Method | NLL | PPL | Accuracy | Logit RMSE | Top-8 changed | Return MiB | Dispatch MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 | 3.0591 | 21.308 | 44.54% | 0.0000 | 0.00% | — | — |
| Fitted ordinary | 3.2667 | 26.223 | 42.16% | 0.9392 | 46.57% | 176.89 | 928.73 |
| Rotated ordinary | 3.1806 | 24.062 | 42.59% | 0.8518 | 45.09% | 176.89 | 928.75 |
| Rotated dual EMA | 3.1045 | 22.298 | 43.19% | 0.6607 | 40.72% | 176.91 | 928.88 |
| Shared rank 32, always on | 3.1290 | 22.851 | 43.29% | 0.7551 | 43.59% | 176.92 | 928.93 |
| Shared rank 32, always on + single EMA | 3.1052 | 22.313 | 43.52% | 0.6338 | 39.01% | 176.94 | 929.00 |
| Shared rank 32, energy gate | 3.1257 | 22.775 | 43.49% | 0.7517 | 42.56% | 176.97 | 929.20 |
| Shared rank 32, static bypass | 3.2159 | 24.924 | 42.92% | 0.8626 | 46.66% | 176.83 | 928.46 |
| Shared rank 32, fit-rate random | 3.1774 | 23.985 | 43.55% | 0.8121 | 44.88% | 176.88 | 928.72 |
| INT8 shared rank 32, always on | 3.1389 | 23.077 | 43.06% | 0.7532 | 43.26% | 176.91 | 928.88 |

[E] The frozen shared32 single-history to native perplexity ratio was 1.047 [1.025, 1.071]. Every compressed arm’s paired upper bound exceeded the project’s 1.02 ratio target. This descriptive check uses paired article resampling and unadjusted intervals. [Paired BF16 ratios](results/olmoe_bf16_margin.json)

[E] Paired differences use candidate minus comparator. Lower NLL and higher accuracy indicate improved quality. The intervals describe variation across these articles at a single checkpoint per architecture. [All contrasts and byte counts](results/olmoe_validation_summary.json)

| Candidate | Comparator | ΔNLL [95%] | PPL ratio [95%] | Δaccuracy fraction [95%] |
|---|---|---|---|---|
| Shared rank 32, always on + single EMA | Rotated ordinary | -0.0755 [-0.1054, -0.0423] | 0.927 [0.900, 0.959] | +0.0093 [-0.0003, +0.0188] |
| Shared rank 32, always on + single EMA | Rotated dual EMA | +0.0007 [-0.0249, +0.0280] | 1.001 [0.975, 1.028] | +0.0033 [-0.0066, +0.0126] |
| Shared rank 32, always on | Rotated ordinary | -0.0516 [-0.0754, -0.0279] | 0.950 [0.927, 0.972] | +0.0069 [-0.0023, +0.0165] |
| INT8 shared rank 32, always on | Shared rank 32, always on | +0.0099 [-0.0196, +0.0411] | 1.010 [0.981, 1.042] | -0.0023 [-0.0109, +0.0069] |
| INT8 shared rank 32, always on | Rotated ordinary | -0.0418 [-0.0718, -0.0110] | 0.959 [0.931, 0.989] | +0.0046 [-0.0069, +0.0162] |
| INT8 shared rank 32, always on | Rotated dual EMA | +0.0343 [+0.0090, +0.0615] | 1.035 [1.009, 1.063] | -0.0013 [-0.0129, +0.0103] |
| Shared rank 32, energy gate | Shared rank 32, always on | -0.0033 [-0.0323, +0.0284] | 0.997 [0.968, 1.029] | +0.0020 [-0.0099, +0.0136] |
| Shared rank 32, energy gate | Shared rank 32, fit-rate random | -0.0518 [-0.0846, -0.0190] | 0.950 [0.919, 0.981] | -0.0007 [-0.0126, +0.0112] |
| Shared rank 32, energy gate | Shared rank 32, static bypass | -0.0902 [-0.1194, -0.0604] | 0.914 [0.887, 0.941] | +0.0056 [-0.0066, +0.0175] |
| Shared rank 32, energy gate | Fitted ordinary | -0.1410 [-0.1720, -0.1081] | 0.869 [0.842, 0.898] | +0.0132 [+0.0030, +0.0235] |
| Shared rank 32, energy gate | Rotated dual EMA | +0.0212 [-0.0038, +0.0488] | 1.021 [0.996, 1.050] | +0.0030 [-0.0079, +0.0136] |

[E] Shared rank 32, energy gate versus Shared rank 32, always on had ΔNLL -0.0033 [-0.0323, +0.0284] and the interval includes zero. The live random policy chose prediction more frequently than the energy policy. The fixed-trajectory random control above preserves exact counts through within-layer permutation.

[E] INT8 shared rank 32, always on versus Shared rank 32, always on had ΔNLL +0.0099 [-0.0196, +0.0411] and the interval includes zero. INT8 shared rank 32, always on versus Rotated dual EMA had ΔNLL +0.0343 [+0.0090, +0.0615] and the interval favors the comparator. Both full and INT8 rank-32 predictors use the same return format and MAC formula. Compression changes the replicated parameter budget.

### Prediction and history cost

[D] The coefficient payload includes block scales. Eight virtual ranks replicate that payload eight times. The fit artifacts also report exact safetensors file sizes. Physical INT8 storage is decoded to BF16 in this reference and the products use FP32 coefficients. Live counts cover both independent endpoints. [Counts and accumulator precision](results/verification.json)

| Predictor | MiB per rank | MiB across 8 ranks | Full layer cold bytes |
|---|---:|---:|---:|
| Expert mean | 4.000 | 32.000 | 262,144 |
| Shared rank 8 | 5.125 | 41.000 | 335,872 |
| Shared rank 16 | 6.500 | 52.000 | 425,984 |
| Shared rank 32 | 10.000 | 80.000 | 655,360 |
| INT8 shared rank 32 | 5.156 | 41.250 | 337,920 |
| BF16 latent | 10.000 | 80.000 | 655,360 |

[D] While this reference holds both endpoint copies, reconstructed BF16 coefficients for one INT8 layer occupy 1.250 MiB in addition to the physically stored codes and scales. FP32 matrix operands, intermediate conversions and activations introduce further temporary demand. This is a component byte count, distinct from the measured device and allocator workspace.

[D] Counting persistent predictor and ledger payload across eight ranks, stateless INT8 shared32 first uses less memory than rotated dual above 1,462 padded positions. For full shared32 + one history versus rotated dual the crossover is above 5,674 positions. The calculation excludes installation, tensor metadata, temporary dequantization, activation buffers, and allocator overhead.

[E] Validation resource totals use each arm's own routing. The savings denominator replaces its remote returns with BF16 vectors in the same 16-byte header, retaining the same modeled dispatch. Counts can differ across methods after routes diverge. A static bypass skips its predictor in disabled layers. The no-reuse parameter count assumes each remote group reads both full bases, and each remote expert slot reads its coefficients and bias, at each endpoint. Actual HBM traffic requires profiling.

| Method | Endpoint MACs (G) | No-reuse coefficient reads (G) | Ledger B/padded position | Logical ledger traffic MiB | Use | Return saving | Combined saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fitted ordinary | 0.000 | 0.000 | 0 | 0.00 | — | 80.93% | 40.45% |
| Rotated ordinary | 0.000 | 0.000 | 0 | 0.00 | — | 80.93% | 40.45% |
| Rotated dual EMA | 0.000 | 0.000 | 29568 | 1906.34 | — | 80.93% | 40.45% |
| Shared rank 32, always on | 64.167 | 64.145 | 0 | 0.00 | 100.0% | 80.93% | 40.45% |
| Shared rank 32, always on + single EMA | 64.172 | 64.150 | 14784 | 953.29 | 100.0% | 80.93% | 40.45% |
| Shared rank 32, energy gate | 64.185 | 64.163 | 0 | 0.00 | 58.4% | 80.93% | 40.45% |
| Shared rank 32, static bypass | 11.875 | 11.871 | 0 | 0.00 | 18.5% | 80.93% | 40.45% |
| Shared rank 32, fit-rate random | 64.153 | 64.131 | 0 | 0.00 | 66.8% | 80.93% | 40.45% |
| INT8 shared rank 32, always on | 64.163 | 64.141 | 0 | 0.00 | 100.0% | 80.93% | 40.45% |
## Granite-3.0-1B-A400M-Base

[E] Fixed grouped development traces include 87,835 remote messages. The entries below give mean per-message SSE divided by message energy, relative to ordinary encoding. The last column gives the fraction of messages using the energy-gated prediction. Three-level scaling, range and sample screening use sender information. The oracle retains the better of two complete encodings for each message.

| Predictor | Always on | Energy | Three-level | Group range | Sampled SSE | Two-encode oracle | Matched random | Static | Energy use |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean | 11.668 | 0.929 | 0.917 | 0.928 | 0.949 | 0.924 | 5.755 | 0.997 | 57.7% |
| shared32 | 1.054 | 0.897 | 0.885 | 0.895 | 0.918 | 0.892 | 1.009 | 0.950 | 62.9% |

[E] Ratios of normalized error for energy gating versus exact count-matched random masking, with paired development article intervals, were mean 0.161 [0.122, 0.232], shared32 0.889 [0.874, 0.905]. These observations use a common, fixed grouped-BF16 trajectory. [Trace uncertainty](results/trace_intervals.json)

[E] Lowest-energy quartile by layer, compared with ordinary reconstruction on the same messages.

| Predictor | Always-on SSE | Gated SSE | Always-on normalized SSE | Gated normalized SSE | Prediction use |
|---|---:|---:|---:|---:|---:|
| mean | 2.826× | 0.879× | 25.130× | 0.968× | 27.7% |
| shared32 | 0.845× | 0.734× | 1.396× | 0.947× | 33.3% |

[E] Full-model development outcomes. Decisions used token-weighted NLL. A shared predictor stores one set of weights per virtual rank. The development timing and RMS error of each physically reconstructed parameter set are available separately. [All reduced-precision and rank runs](results/granite/dev/)

| Development method | NLL | PPL | Accuracy | Top-8 set changed | Used prediction |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 2.9639 | 19.37 | 44.4% | 0.0% | — |
| Fitted ordinary | 3.3115 | 27.43 | 40.9% | 52.9% | — |
| Rotated ordinary | 3.2598 | 26.05 | 39.4% | 49.2% | — |
| Rotated dual EMA | 3.1563 | 23.48 | 42.2% | 49.1% | — |
| Expert mean, always on | 4.4956 | 89.62 | 28.8% | 70.2% | 100.0% |
| Expert mean, energy gate | 3.1963 | 24.44 | 40.2% | 49.2% | 57.0% |
| Expert mean, static bypass | 3.2509 | 25.81 | 41.8% | 52.2% | 21.0% |
| Expert mean, fit-rate random | 4.0787 | 59.07 | 32.5% | 66.2% | 59.0% |
| Shared rank 32, always on | 3.1321 | 22.92 | 42.5% | 48.3% | 100.0% |
| Shared rank 32, energy gate | 3.1788 | 24.02 | 39.4% | 47.6% | 62.7% |
| Shared rank 32, static bypass | 3.2208 | 25.05 | 41.5% | 48.8% | 79.3% |
| Shared rank 32, fit-rate random | 3.1995 | 24.52 | 41.5% | 49.1% | 67.5% |
| Shared rank 8, always on | 3.2001 | 24.53 | 41.1% | 48.4% | 100.0% |
| Shared rank 16, always on | 3.2052 | 24.66 | 39.1% | 48.4% | 100.0% |
| INT8 shared rank 32, always on | 3.1488 | 23.31 | 40.7% | 48.0% | 100.0% |
| BF16 latent, always on | 3.1447 | 23.21 | 39.4% | 48.2% | 100.0% |
| Shared rank 32, always on + single EMA | 3.1531 | 23.41 | 40.2% | 50.0% | 100.0% |
| Shared rank 32, energy gate + single EMA | 3.0971 | 22.13 | 43.0% | 49.6% | 62.3% |

[F] The selected reduced predictor was **INT8 shared rank 32, always on**. Eligible reduced variants were INT8 shared rank 32, always on. The shared32 group-range, three-level, and sampled-error gates each missed the 10% incremental development-trace threshold. The strength selection occupied existing bits in the same 16-byte return header.

### Independent validation

[E] 48 articles provide 3,647 next-token targets. The top-8 measure counts token-layer positions whose expert set changed relative to native. RMSE covers all logits at scored positions. The last two columns are actual serialized return sizes and modeled BF16 dispatch volumes using observed routes.

| Method | NLL | PPL | Accuracy | Logit RMSE | Top-8 changed | Return MiB | Dispatch MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 | 2.8448 | 17.199 | 45.71% | 0.0000 | 0.00% | — | — |
| Fitted ordinary | 3.1617 | 23.611 | 41.73% | 1.3311 | 52.49% | 168.55 | 871.51 |
| Rotated ordinary | 3.0913 | 22.006 | 41.92% | 1.1290 | 49.91% | 168.58 | 871.65 |
| Rotated dual EMA | 3.0481 | 21.075 | 43.43% | 1.0533 | 49.91% | 168.46 | 871.03 |
| Shared rank 32, always on | 3.0499 | 21.113 | 41.79% | 1.0861 | 48.73% | 168.45 | 870.99 |
| Shared rank 32, always on + single EMA | 3.0193 | 20.477 | 42.83% | 1.0158 | 50.49% | 168.47 | 871.09 |
| Expert mean, always on | 5.1210 | 167.511 | 22.46% | 2.4468 | 73.45% | 168.56 | 871.52 |
| Expert mean, energy gate | 3.0656 | 21.446 | 42.39% | 1.1193 | 49.77% | 168.51 | 871.28 |
| Expert mean, static bypass | 3.1335 | 22.953 | 42.14% | 1.3178 | 52.20% | 168.65 | 872.00 |
| Expert mean, fit-rate random | 4.0811 | 59.209 | 31.64% | 1.9318 | 67.81% | 168.61 | 871.82 |
| Shared rank 32, energy gate + single EMA | 3.0145 | 20.379 | 42.77% | 1.0129 | 50.03% | 168.48 | 871.14 |
| INT8 shared rank 32, always on | 3.0613 | 21.355 | 43.08% | 1.0874 | 48.59% | 168.49 | 871.18 |

[E] The frozen shared32 single-history to native perplexity ratio was 1.191 [1.150, 1.235]. Every compressed arm’s paired upper bound exceeded the project’s 1.02 ratio target. This descriptive check uses paired article resampling and unadjusted intervals. [Paired BF16 ratios](results/granite_bf16_margin.json)

[E] Paired differences use candidate minus comparator. Lower NLL and higher accuracy indicate improved quality. The intervals describe variation across these articles at a single checkpoint per architecture. [All contrasts and byte counts](results/granite_validation_summary.json)

| Candidate | Comparator | ΔNLL [95%] | PPL ratio [95%] | Δaccuracy fraction [95%] |
|---|---|---|---|---|
| Shared rank 32, always on + single EMA | Rotated ordinary | -0.0720 [-0.1000, -0.0456] | 0.931 [0.905, 0.955] | +0.0090 [-0.0008, +0.0188] |
| Shared rank 32, always on + single EMA | Rotated dual EMA | -0.0288 [-0.0567, -0.0012] | 0.972 [0.945, 0.999] | -0.0060 [-0.0146, +0.0030] |
| Shared rank 32, always on | Rotated ordinary | -0.0414 [-0.0740, -0.0089] | 0.959 [0.929, 0.991] | -0.0014 [-0.0098, +0.0071] |
| INT8 shared rank 32, always on | Shared rank 32, always on | +0.0114 [-0.0166, +0.0394] | 1.011 [0.984, 1.040] | +0.0129 [+0.0047, +0.0208] |
| INT8 shared rank 32, always on | Rotated ordinary | -0.0300 [-0.0650, +0.0047] | 0.970 [0.937, 1.005] | +0.0115 [+0.0008, +0.0222] |
| INT8 shared rank 32, always on | Rotated dual EMA | +0.0132 [-0.0242, +0.0519] | 1.013 [0.976, 1.053] | -0.0036 [-0.0141, +0.0073] |
| Expert mean, energy gate | Expert mean, always on | -2.0555 [-2.4466, -1.6889] | 0.128 [0.087, 0.185] | +0.1993 [+0.1674, +0.2324] |
| Expert mean, energy gate | Expert mean, fit-rate random | -1.0155 [-1.2464, -0.8002] | 0.362 [0.288, 0.449] | +0.1075 [+0.0855, +0.1307] |
| Expert mean, energy gate | Expert mean, static bypass | -0.0679 [-0.1007, -0.0358] | 0.934 [0.904, 0.965] | +0.0025 [-0.0094, +0.0140] |
| Expert mean, energy gate | Fitted ordinary | -0.0962 [-0.1247, -0.0678] | 0.908 [0.883, 0.934] | +0.0066 [-0.0033, +0.0168] |
| Expert mean, energy gate | Shared rank 32, always on | +0.0157 [-0.0097, +0.0403] | 1.016 [0.990, 1.041] | +0.0060 [-0.0036, +0.0155] |
| Expert mean, energy gate | Rotated dual EMA | +0.0175 [-0.0195, +0.0549] | 1.018 [0.981, 1.056] | -0.0104 [-0.0209, +0.0003] |
| Shared rank 32, energy gate + single EMA | Shared rank 32, always on | -0.0354 [-0.0616, -0.0102] | 0.965 [0.940, 0.990] | +0.0099 [-0.0008, +0.0210] |
| Shared rank 32, energy gate + single EMA | Fitted ordinary | -0.1472 [-0.1826, -0.1133] | 0.863 [0.833, 0.893] | +0.0104 [-0.0016, +0.0225] |
| Shared rank 32, energy gate + single EMA | Rotated dual EMA | -0.0336 [-0.0631, -0.0033] | 0.967 [0.939, 0.997] | -0.0066 [-0.0151, +0.0022] |
| Shared rank 32, energy gate + single EMA | Shared rank 32, always on + single EMA | -0.0048 [-0.0232, +0.0138] | 0.995 [0.977, 1.014] | -0.0005 [-0.0087, +0.0077] |

[E] Expert mean, energy gate versus Expert mean, always on had ΔNLL -2.0555 [-2.4466, -1.6889] and the interval favors the candidate. Expert mean, energy gate versus Shared rank 32, always on had ΔNLL +0.0157 [-0.0097, +0.0403] and the interval includes zero.

[E] Shared rank 32, energy gate + single EMA versus Shared rank 32, always on + single EMA had ΔNLL -0.0048 [-0.0232, +0.0138] and the interval includes zero. This compares two shared32 returns with the same history gain, decay, storage, and packet width.

[E] INT8 shared rank 32, always on versus Shared rank 32, always on had ΔNLL +0.0114 [-0.0166, +0.0394] and the interval includes zero. INT8 shared rank 32, always on versus Rotated dual EMA had ΔNLL +0.0132 [-0.0242, +0.0519] and the interval includes zero. Both full and INT8 rank-32 predictors use the same return format and MAC formula. Compression changes the replicated parameter budget.

### Prediction and history cost

[D] The coefficient payload includes block scales. Eight virtual ranks replicate that payload eight times. The fit artifacts also report exact safetensors file sizes. Physical INT8 storage is decoded to BF16 in this reference and the products use FP32 coefficients. Live counts cover both independent endpoints. [Counts and accumulator precision](results/verification.json)

| Predictor | MiB per rank | MiB across 8 ranks | Full layer cold bytes |
|---|---:|---:|---:|
| Expert mean | 1.500 | 12.000 | 65,536 |
| Shared rank 8 | 2.344 | 18.750 | 102,400 |
| Shared rank 16 | 3.375 | 27.000 | 147,456 |
| Shared rank 32 | 6.000 | 48.000 | 262,144 |
| INT8 shared rank 32 | 3.094 | 24.750 | 135,168 |
| BF16 latent | 6.000 | 48.000 | 262,144 |

[D] While this reference holds both endpoint copies, reconstructed BF16 coefficients for one INT8 layer occupy 0.500 MiB in addition to the physically stored codes and scales. FP32 matrix operands, intermediate conversions and activations introduce further temporary demand. This is a component byte count, distinct from the measured device and allocator workspace.

[D] Counting persistent predictor and ledger payload across eight ranks, stateless INT8 shared32 first uses less memory than rotated dual above 1,755 padded positions. For full shared32 + one history versus rotated dual the crossover is above 6,808 positions. The calculation excludes installation, tensor metadata, temporary dequantization, activation buffers, and allocator overhead.

[E] Validation resource totals use each arm's own routing. The savings denominator replaces its remote returns with BF16 vectors in the same 16-byte header, retaining the same modeled dispatch. Counts can differ across methods after routes diverge. A static bypass skips its predictor in disabled layers. The no-reuse parameter count assumes each remote group reads both full bases, and each remote expert slot reads its coefficients and bias, at each endpoint. Actual HBM traffic requires profiling.

| Method | Endpoint MACs (G) | No-reuse coefficient reads (G) | Ledger B/padded position | Logical ledger traffic MiB | Use | Return saving | Combined saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fitted ordinary | 0.000 | 0.000 | 0 | 0.00 | — | 80.62% | 40.27% |
| Rotated ordinary | 0.000 | 0.000 | 0 | 0.00 | — | 80.62% | 40.27% |
| Rotated dual EMA | 0.000 | 0.000 | 14784 | 1778.93 | — | 80.62% | 40.27% |
| Shared rank 32, always on | 60.464 | 60.424 | 0 | 0.00 | 100.0% | 80.62% | 40.27% |
| Shared rank 32, always on + single EMA | 60.471 | 60.431 | 7392 | 889.53 | 100.0% | 80.62% | 40.27% |
| Expert mean, always on | 1.272 | 1.272 | 0 | 0.00 | 100.0% | 80.62% | 40.27% |
| Expert mean, energy gate | 1.272 | 1.272 | 0 | 0.00 | 53.8% | 80.62% | 40.27% |
| Expert mean, static bypass | 0.265 | 0.265 | 0 | 0.00 | 20.9% | 80.62% | 40.27% |
| Expert mean, fit-rate random | 1.272 | 1.272 | 0 | 0.00 | 59.1% | 80.62% | 40.27% |
| Shared rank 32, energy gate + single EMA | 60.473 | 60.434 | 7392 | 889.58 | 59.0% | 80.62% | 40.27% |
| INT8 shared rank 32, always on | 60.477 | 60.437 | 0 | 0.00 | 100.0% | 80.62% | 40.27% |

## CPU decision overhead and numerical compatibility

[E] The M4 benchmark timed a warmed, one-thread CPU reference during local model work. Full-model validation timing fields include paging, concurrent jobs and pauses that preserved Granite forward state. They are excluded from method timing comparisons. [Execution schedule](results/validation_schedule.json) The table uses batches of 96 actual development messages. The two-encode implementation retains the winning packet. These timings omit transport. The energy and two-encode columns start with an available prediction and end with a serialized result. The predictor timing includes both endpoints and emulated dispatch serialization. [Timing percentiles by batch size](results/benchmark.json)

| Model | Layer | One ordinary encode, ms | Energy + encode, ms | Two encodes + selection, ms | Independent shared32 endpoints, ms | Max home-reuse discrepancy |
|---|---:|---:|---:|---:|---:|---:|
| olmoe | 3 | 2.871 | 2.830 | 7.073 | 18.652 | 1.11e-09 |
| olmoe | 15 | 2.147 | 2.684 | 6.086 | 9.419 | 0.00e+00 |
| granite | 5 | 1.350 | 1.468 | 3.463 | 8.078 | 0.00e+00 |
| granite | 23 | 1.291 | 1.377 | 3.188 | 7.037 | 0.00e+00 |

[E] The two-endpoint CPU medians below include parameter conversion, both evaluations and serialized dispatch reconstruction. INT8 reconstructs the entire layer at each endpoint. The reported relative L2 deviation compares the stored INT8 representation after BF16 reconstruction to the original coefficients. Separate runs under different load can change timing rankings.

| Model | Layer | Messages | Rank 8, ms | Rank 16, ms | Full 32, ms | INT8 32, ms | BF16 latent, ms | INT8 weight relative L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| olmoe | 3 | 1 | 1.089 | 0.976 | 1.466 | 3.550 | 1.077 | 0.0075 |
| olmoe | 3 | 96 | 17.328 | 16.630 | 18.652 | 20.995 | 22.802 | 0.0075 |
| olmoe | 15 | 1 | 0.714 | 0.740 | 0.763 | 1.844 | 0.911 | 0.0130 |
| olmoe | 15 | 96 | 8.803 | 8.614 | 9.419 | 10.797 | 8.727 | 0.0130 |
| granite | 5 | 1 | 0.550 | 0.860 | 0.774 | 1.347 | 0.568 | 0.0101 |
| granite | 5 | 96 | 7.908 | 7.610 | 8.078 | 9.023 | 7.321 | 0.0101 |
| granite | 23 | 1 | 0.742 | 0.734 | 0.845 | 1.369 | 0.708 | 0.0147 |
| granite | 23 | 96 | 7.462 | 7.415 | 7.037 | 7.268 | 7.782 | 0.0147 |

[E] Independently batched endpoints agreed bitwise in every live adaptive arm. Reusing the home token projection across senders while keeping the original sender matmul shape produced a nonzero FP32 difference in a tested OLMoE layer. We retained matched batching in the quality run. Separate tests replay the original Phase 4 stateless and single-history combining logic on four layers of each architecture, with exact BF16 output and INT8 ledger matches. The receiver checks width, layer, mode and expected key. Tests also cover reordered packets, reserved flags and a clean forward reset.

[F] The empirical boundary is eight virtual ranks, two checkpoints, two-bit fitted return packets, and short WikiText windows. Gates selected using development are shared across the validation articles of each architecture. The compact-weight experiment used stateless prediction. Combining that parameter representation with feedback requires a separate quality test. The shared32-with-history energy decision has an always-on same-history control, while its random and static controls were studied in the stateless setting. The presented intervals are unadjusted and multiple contrasts share controls. Further work must measure real endpoint weight traffic, device compute and independent workloads before making deployment claims.

[H] Suppressing locally harmful mean predictions on low-energy Granite messages may explain part of the downstream loss change. The matched perturbation estimates and live routing effects support testing this mechanism. The study does not identify the portion mediated specifically by that message stratum.

[E] A separate component test gave both endpoints a fixed 32-row input-projection tile. One home projection per participating token then matched per-message projection exactly for 96 real messages at each of six layers. The largest difference against the original frozen batching was 2.38e-07. Across these layers, the CPU median time ratio for reuse versus fixed-tile recomputation ranged from 0.88 to 1.27. The algorithm saves redundant logical MACs, while physical tiling, dispatch and bookkeeping affect wall time. We did not advance this numerical variant to the held-out quality study. [Fixed-tile diagnostic](results/reuse.json)
