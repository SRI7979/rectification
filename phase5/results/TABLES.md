# Performance and quality tables

[F] All GPU measurements in these tables used one Apple M4. Absolute times are descriptive. Effective link crossovers are analytical. Intervals across articles are paired and exploratory. The original packet format includes all code, scale, offset and header bytes. The 3-bit codec has a different group size.

## OLMoE · GPU work for 96 remote returns

| Candidate | B/return | GPU median µs | GPU p95 µs | Host median µs | All-rank state + weights MiB¹ | Serial B* GB/s |
|---|---|---|---|---|---|---|
| Grouped BF16 | 4112 | 55.3 | 56.9 | 231.0 | 0.00 | — |
| Fitted ordinary 2-bit | 784 | 126.6 | 126.9 | 313.6 | 0.00 | 4.48 |
| Rotated ordinary 2-bit | 784 | 129.8 | 130.7 | 309.1 | 0.00 | 4.28 |
| Phase 3 CR | 784 | 168.3 | 168.9 | 350.6 | 7.22 | 2.83 |
| Rotated dual history (Echo adaptation) | 784 | 217.7 | 218.3 | 407.0 | 14.44 | 1.97 |
| Shared32 stateless | 784 | 1,011.4 | 1,108.5 | 1,237.5 | 80.00 | 0.33 |
| Phase 4 shared32 + single EMA | 784 | 1,062.5 | 1,092.6 | 1,267.0 | 87.22 | 0.32 |
| Shared32 + original CR (exploratory) | 784 | 1,053.0 | 1,072.8 | 1,265.4 | 87.22 | 0.32 |
| Ordinary signed-rotation 3-bit | 800 | 218.3 | 220.7 | 405.1 | 0.00 | 1.95 |
| 3-bit + CR | 800 | 270.3 | 271.8 | 457.8 | 7.22 | 1.48 |
| INT8 predictor weights, stateless | 784 | 1,351.3 | 1,364.2 | 1,877.4 | 41.25 | 0.25 |
| Gated shared32, stateless | 784 | 1,010.5 | 1,045.7 | 1,560.5 | 80.00 | 0.33 |

## Granite · GPU work for 96 remote returns

| Candidate | B/return | GPU median µs | GPU p95 µs | Host median µs | All-rank state + weights MiB¹ | Serial B* GB/s |
|---|---|---|---|---|---|---|
| Grouped BF16 | 2064 | 33.7 | 34.5 | 220.3 | 0.00 | — |
| Fitted ordinary 2-bit | 400 | 69.8 | 70.0 | 253.2 | 0.00 | 4.42 |
| Rotated ordinary 2-bit | 400 | 72.7 | 73.0 | 259.3 | 0.00 | 4.09 |
| Phase 3 CR | 400 | 91.2 | 91.5 | 276.3 | 3.61 | 2.78 |
| Rotated dual history (Echo adaptation) | 400 | 117.6 | 118.1 | 305.4 | 7.22 | 1.90 |
| Shared32 stateless | 400 | 562.2 | 569.3 | 781.8 | 48.00 | 0.30 |
| Phase 4 shared32 + single EMA | 400 | 582.2 | 594.7 | 793.5 | 51.61 | 0.29 |
| Shared32 + original CR (exploratory) | 400 | 582.5 | 587.4 | 804.1 | 51.61 | 0.29 |
| Ordinary signed-rotation 3-bit | 408 | 121.4 | 122.0 | 310.2 | 0.00 | 1.81 |
| 3-bit + CR | 408 | 147.7 | 149.0 | 358.3 | 3.61 | 1.39 |
| INT8 predictor weights, stateless | 400 | 742.4 | 748.4 | 1,066.9 | 24.75 | 0.23 |
| Gated expert mean | 400 | 147.7 | 148.6 | 453.3 | 12.00 | 1.40 |
| Gated shared32 + single EMA | 400 | 590.2 | 602.6 | 980.0 | 51.61 | 0.29 |

[D] ¹Eight parameter replicas, 512 padded positions and the exact number of q8 banks. The benchmark itself uses one GPU and a separate layer replica for each simulated endpoint. B* assumes fully exposed return traffic and serial local execution of both ends. [All sizes, memory and throughput](metal_cost.csv) · [Scenarios](scenarios.csv)

## OLMoE · 48 fresh articles

[E] All model layers and downstream routers executed normally. CPU runs attention and experts, Metal computes the returned contribution at each layer. Accuracy and logit errors use scored next-token positions. Route changes count full top-eight sets at valid positions. Both legs include the modeled BF16 dispatch plus actual serialized return bytes.

| Candidate | PPL | NLL | Top-1 | Logit RMSE | Changed routes | Return KiB/target | Both legs KiB/target |
|---|---|---|---|---|---|---|---|
| Grouped BF16 | 21.311 | 3.05922 | 44.8% | 0.104 | 5.1% | 314.25 | 628.83 |
| Fitted ordinary 2-bit | 26.096 | 3.26180 | 42.0% | 0.939 | 46.6% | 59.90 | 374.40 |
| Rotated ordinary 2-bit | 23.995 | 3.17784 | 42.6% | 0.852 | 44.8% | 59.93 | 374.57 |
| Phase 3 CR | 23.174 | 3.14301 | 43.3% | 0.735 | 41.5% | 59.91 | 374.44 |
| Rotated dual history (Echo adaptation) | 22.809 | 3.12716 | 43.8% | 0.663 | 40.7% | 59.91 | 374.45 |
| Shared32 stateless | 22.896 | 3.13095 | 43.2% | 0.758 | 43.5% | 59.91 | 374.48 |
| Phase 4 shared32 + single EMA | 22.357 | 3.10714 | 43.8% | 0.636 | 39.1% | 59.94 | 374.64 |
| Shared32 + original CR (exploratory) | 22.324 | 3.10568 | 43.5% | 0.624 | 38.7% | 59.95 | 374.74 |
| Ordinary signed-rotation 3-bit | 24.938 | 3.21639 | 42.8% | 0.828 | 44.1% | 61.11 | 375.53 |
| 3-bit + CR | 22.808 | 3.12712 | 43.7% | 0.645 | 38.2% | 61.12 | 375.62 |
| Native BF16 | 21.308 | 3.05909 | 44.5% | 0.000 | 0.0% | — | — |
| INT8 predictor weights, stateless | 23.108 | 3.14019 | 42.9% | 0.755 | 43.5% | 59.91 | 374.46 |
| Gated shared32, stateless | 22.927 | 3.13232 | 43.2% | 0.754 | 42.6% | 59.93 | 374.57 |

### Paired contrasts

| Left | Right | ΔNLL | Paired 95% | PPL ratio |
|---|---|---|---|---|
| Phase 4 shared32 + single EMA | Rotated ordinary 2-bit | -0.0707 | [-0.1014, -0.0391] | 0.932 |
| Phase 4 shared32 + single EMA | Rotated dual history (Echo adaptation) | -0.0200 | [-0.0409, 0.0008] | 0.980 |
| Shared32 stateless | Rotated ordinary 2-bit | -0.0469 | [-0.0760, -0.0175] | 0.954 |
| Phase 4 shared32 + single EMA | Grouped BF16 | 0.0479 | [0.0261, 0.0688] | 1.049 |
| Ordinary signed-rotation 3-bit | Rotated ordinary 2-bit | 0.0386 | [-0.0027, 0.0814] | 1.039 |
| 3-bit + CR | Rotated dual history (Echo adaptation) | -0.0000 | [-0.0252, 0.0247] | 1.000 |
| INT8 predictor weights, stateless | Shared32 stateless | 0.0092 | [-0.0160, 0.0356] | 1.009 |
| Gated shared32, stateless | Shared32 stateless | 0.0014 | [-0.0224, 0.0248] | 1.001 |

### Minimum local GPU time under a quality constraint

[D] An implementation qualifies when its paired perplexity ratio to the reference is at most 1.02 under the stated rule. The upper-endpoint rule accounts for sampling uncertainty on each contrast. Interval coverage is nominal for this exploratory family. Time uses median latency at 96 returns. Native model inference has no codec-time entry.

| Quality reference | Ratio rule | Fastest eligible | Fastest eligible compressed | Compressed count |
|---|---|---|---|---|
| Native BF16 | Point estimate | Grouped BF16 | None qualified | 0 |
| Native BF16 | Upper paired 95% endpoint | Grouped BF16 | None qualified | 0 |
| Rotated dual history (Echo adaptation) | Point estimate | Grouped BF16 | Phase 3 CR | 8 |
| Rotated dual history (Echo adaptation) | Upper paired 95% endpoint | Grouped BF16 | Rotated dual history (Echo adaptation) | 3 |

### Arithmetic sensitivity on the first eight articles

| Candidate | Metal − CPU ΔNLL | Logit RMSE vs own CPU reference | Top-1 disagreement | Route-set disagreement |
|---|---|---|---|---|
| Grouped BF16 | 0.00000 | 0.00000 | 0.0% | 0.0% |
| Fitted ordinary 2-bit | -0.01289 | 0.23332 | 2.0% | 1.5% |
| Rotated ordinary 2-bit | 0.02376 | 0.73227 | 20.4% | 29.0% |
| Phase 3 CR | 0.01845 | 0.63705 | 15.7% | 14.5% |
| Rotated dual history (Echo adaptation) | 0.02879 | 0.64796 | 18.5% | 26.7% |
| Shared32 stateless | 0.03863 | 0.86381 | 23.8% | 32.3% |
| Phase 4 shared32 + single EMA | -0.01552 | 0.74594 | 18.7% | 29.6% |
| Shared32 + original CR (exploratory) | -0.03073 | 0.71932 | 18.5% | 29.9% |
| Ordinary signed-rotation 3-bit | -0.01663 | 0.77483 | 16.5% | 25.5% |
| 3-bit + CR | -0.00416 | 0.67568 | 19.4% | 26.6% |

## Granite · 48 fresh articles

[E] All model layers and downstream routers executed normally. CPU runs attention and experts, Metal computes the returned contribution at each layer. Accuracy and logit errors use scored next-token positions. Route changes count full top-eight sets at valid positions. Both legs include the modeled BF16 dispatch plus actual serialized return bytes.

| Candidate | PPL | NLL | Top-1 | Logit RMSE | Changed routes | Return KiB/target | Both legs KiB/target |
|---|---|---|---|---|---|---|---|
| Grouped BF16 | 17.227 | 2.84651 | 45.7% | 0.108 | 4.2% | 244.11 | 488.72 |
| Fitted ordinary 2-bit | 23.591 | 3.16087 | 42.0% | 1.329 | 52.5% | 47.33 | 292.06 |
| Rotated ordinary 2-bit | 22.529 | 3.11482 | 41.6% | 1.118 | 49.8% | 47.32 | 292.00 |
| Phase 3 CR | 22.956 | 3.13356 | 42.2% | 1.259 | 57.7% | 47.31 | 291.94 |
| Rotated dual history (Echo adaptation) | 21.124 | 3.05041 | 42.7% | 1.055 | 50.0% | 47.27 | 291.67 |
| Shared32 stateless | 20.816 | 3.03574 | 42.1% | 1.081 | 48.8% | 47.30 | 291.85 |
| Phase 4 shared32 + single EMA | 20.471 | 3.01900 | 43.1% | 1.019 | 50.5% | 47.32 | 291.98 |
| Shared32 + original CR (exploratory) | 20.716 | 3.03090 | 42.7% | 1.081 | 53.0% | 47.33 | 292.07 |
| Ordinary signed-rotation 3-bit | 21.529 | 3.06939 | 42.9% | 1.041 | 44.8% | 48.26 | 292.91 |
| 3-bit + CR | 20.780 | 3.03401 | 43.0% | 1.022 | 50.2% | 48.25 | 292.83 |
| Native BF16 | 17.199 | 2.84483 | 45.7% | 0.000 | 0.0% | — | — |
| INT8 predictor weights, stateless | 21.508 | 3.06843 | 42.1% | 1.101 | 48.8% | 47.30 | 291.87 |
| Gated expert mean | 21.722 | 3.07831 | 42.0% | 1.114 | 49.8% | 47.31 | 291.95 |
| Gated shared32 + single EMA | 20.328 | 3.01200 | 42.8% | 1.006 | 50.0% | 47.29 | 291.83 |

### Paired contrasts

| Left | Right | ΔNLL | Paired 95% | PPL ratio |
|---|---|---|---|---|
| Phase 4 shared32 + single EMA | Rotated ordinary 2-bit | -0.0958 | [-0.1280, -0.0631] | 0.909 |
| Phase 4 shared32 + single EMA | Rotated dual history (Echo adaptation) | -0.0314 | [-0.0591, -0.0032] | 0.969 |
| Shared32 stateless | Rotated ordinary 2-bit | -0.0791 | [-0.1096, -0.0501] | 0.924 |
| Phase 4 shared32 + single EMA | Grouped BF16 | 0.1725 | [0.1345, 0.2111] | 1.188 |
| Ordinary signed-rotation 3-bit | Rotated ordinary 2-bit | -0.0454 | [-0.0814, -0.0106] | 0.956 |
| 3-bit + CR | Rotated dual history (Echo adaptation) | -0.0164 | [-0.0466, 0.0134] | 0.984 |
| INT8 predictor weights, stateless | Shared32 stateless | 0.0327 | [0.0107, 0.0549] | 1.033 |
| Gated expert mean | Shared32 stateless | 0.0426 | [0.0122, 0.0733] | 1.043 |
| Gated shared32 + single EMA | Phase 4 shared32 + single EMA | -0.0070 | [-0.0327, 0.0181] | 0.993 |

### Minimum local GPU time under a quality constraint

[D] An implementation qualifies when its paired perplexity ratio to the reference is at most 1.02 under the stated rule. The upper-endpoint rule accounts for sampling uncertainty on each contrast. Interval coverage is nominal for this exploratory family. Time uses median latency at 96 returns. Native model inference has no codec-time entry.

| Quality reference | Ratio rule | Fastest eligible | Fastest eligible compressed | Compressed count |
|---|---|---|---|---|
| Native BF16 | Point estimate | Grouped BF16 | None qualified | 0 |
| Native BF16 | Upper paired 95% endpoint | Grouped BF16 | None qualified | 0 |
| Rotated dual history (Echo adaptation) | Point estimate | Grouped BF16 | Rotated dual history (Echo adaptation) | 8 |
| Rotated dual history (Echo adaptation) | Upper paired 95% endpoint | Grouped BF16 | Rotated dual history (Echo adaptation) | 6 |

### Arithmetic sensitivity on the first eight articles

| Candidate | Metal − CPU ΔNLL | Logit RMSE vs own CPU reference | Top-1 disagreement | Route-set disagreement |
|---|---|---|---|---|
| Grouped BF16 | 0.00000 | 0.00000 | 0.0% | 0.0% |
| Fitted ordinary 2-bit | 0.00318 | 0.36739 | 3.2% | 2.0% |
| Rotated ordinary 2-bit | 0.06751 | 0.85656 | 20.7% | 32.6% |
| Phase 3 CR | -0.03272 | 0.75339 | 18.7% | 20.9% |
| Rotated dual history (Echo adaptation) | 0.00957 | 0.71080 | 17.5% | 28.9% |
| Shared32 stateless | -0.07322 | 0.97063 | 23.2% | 33.4% |
| Phase 4 shared32 + single EMA | -0.02964 | 0.83795 | 22.8% | 32.6% |
| Shared32 + original CR (exploratory) | 0.01229 | 0.83788 | 21.5% | 33.2% |
| Ordinary signed-rotation 3-bit | 0.03859 | 0.98039 | 24.2% | 30.8% |
| 3-bit + CR | -0.01224 | 0.76238 | 21.2% | 29.0% |

[F] Host durations include staging and allocation. Sequential eager forward time and layer-major active time are summarized separately. Mixed-schedule aggregates are left empty. Actual multi-GPU serving latency remains unmeasured. [All quality and host fields](hybrid_quality.csv) · [All Pareto points](frontier.csv) · [Nondominated sets](pareto.json)
