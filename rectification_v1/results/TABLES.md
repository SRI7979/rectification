# Frozen evaluation tables

Realized return traffic includes the packed codes, all numeric parameters and a 16-byte message header. KiB/target divides all remote return bytes by shifted language-model targets. For ARC, passage metrics describe the prompt. The task columns score the answer choice.

## WikiText-2

64 examples, 32 resampling clusters, 8128 passage targets.

| Arm and roles | PPL | Next-token accuracy | Logit RMSE | Changed sets | Return KiB/target | Peak ledger MiB | Task accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4/echo | 14.348 | 48.35% | 0.277 | 17.43% | 88.51 | 256.00 | — |
| 4/best plain | 14.347 | 48.35% | 0.292 | 17.12% | 98.22 | 0.00 | — |
| 4/matched plain 4/echo plain | 14.410 | 48.44% | 0.344 | 19.44% | 88.49 | 0.00 | — |
| 4/pilot plain | 14.349 | 48.43% | 0.346 | 19.60% | 98.19 | 0.00 | — |
| 4/same fp32 | 14.275 | 48.70% | 0.276 | 17.56% | 88.52 | 128.00 | — |
| 4/pilot | 14.253 | 48.56% | 0.275 | 17.54% | 98.24 | 128.00 | — |
| 4/rect | 14.317 | 48.55% | 0.275 | 17.63% | 88.52 | 28.88 | — |
| 2/echo | 15.959 | 46.48% | 0.830 | 46.15% | 59.43 | 256.00 | — |
| 2/matched plain 2/best plain 2/echo plain | 17.252 | 45.88% | 0.996 | 50.17% | 59.42 | 0.00 | — |
| 2/pilot plain | 24.899 | 40.62% | 1.426 | 67.24% | 59.43 | 0.00 | — |
| 2/rect | 15.791 | 46.79% | 0.806 | 45.32% | 59.43 | 56.00 | — |
| 2/same fp32 | 15.911 | 46.52% | 0.804 | 45.28% | 59.43 | 128.00 | — |
| 2/pilot | 20.175 | 42.99% | 1.252 | 64.16% | 59.40 | 128.00 | — |
| grouped | 14.195 | 48.81% | 0.098 | 5.04% | 311.60 | 0.00 | — |
| native | 14.208 | 48.60% | 0.000 | 0.00% | — | 0.00 | — |

The following differences subtract the comparator from optimized Causal Rectification. Brackets contain the paired 95% cluster-bootstrap interval.

| Bits | Comparator | ΔNLL [interval] | Δ next-token accuracy, pp [interval] | Δ task accuracy, pp [interval] |
|---:|---|---:|---:|---:|
| 4 | matched plain | -0.0065 [-0.0131, +0.0003] | +0.1107 [-0.2461, +0.4552] | — |
| 4 | best plain | -0.0021 [-0.0093, +0.0051] | +0.1969 [-0.1722, +0.5782] | — |
| 4 | echo | -0.0022 [-0.0069, +0.0029] | +0.1969 [-0.1845, +0.5782] | — |
| 4 | pilot | +0.0045 [-0.0006, +0.0103] | -0.0123 [-0.3445, +0.3322] | — |
| 4 | same fp32 | +0.0029 [-0.0015, +0.0072] | -0.1476 [-0.4675, +0.1722] | — |
| 2 | matched plain | -0.0885 [-0.1102, -0.0682] | +0.9104 [+0.2338, +1.5748] | — |
| 2 | best plain | -0.0885 [-0.1102, -0.0682] | +0.9104 [+0.2338, +1.5748] | — |
| 2 | echo | -0.0106 [-0.0267, +0.0039] | +0.3076 [-0.2953, +0.9227] | — |
| 2 | pilot | -0.2450 [-0.2764, -0.2138] | +3.8017 [+2.9774, +4.7124] | — |
| 2 | same fp32 | -0.0076 [-0.0190, +0.0043] | +0.2707 [-0.2953, +0.8366] | — |

## LAMBADA

48 examples, 48 resampling clusters, 3755 passage targets.

| Arm and roles | PPL | Next-token accuracy | Logit RMSE | Changed sets | Return KiB/target | Peak ledger MiB | Task accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4/echo | 15.824 | 44.15% | 0.205 | 16.06% | 89.52 | 256.00 | 68.8% |
| 4/best plain | 15.821 | 43.94% | 0.219 | 16.14% | 99.29 | 0.00 | 72.9% |
| 4/matched plain 4/echo plain | 15.933 | 44.42% | 0.272 | 18.32% | 89.52 | 0.00 | 68.8% |
| 4/rect | 15.757 | 44.26% | 0.204 | 16.30% | 89.50 | 28.88 | 70.8% |
| grouped | 15.709 | 44.07% | 0.071 | 5.11% | 315.08 | 0.00 | 72.9% |
| native | 15.708 | 43.94% | 0.000 | 0.00% | — | 0.00 | 72.9% |

The following differences subtract the comparator from optimized Causal Rectification. Brackets contain the paired 95% cluster-bootstrap interval.

| Bits | Comparator | ΔNLL [interval] | Δ next-token accuracy, pp [interval] | Δ task accuracy, pp [interval] |
|---:|---|---:|---:|---:|
| 4 | matched plain | -0.0111 [-0.0186, -0.0033] | -0.1598 [-0.7584, +0.4300] | +2.0833 [+0.0000, +6.2500] |
| 4 | best plain | -0.0040 [-0.0109, +0.0029] | +0.3196 [-0.1329, +0.7914] | -2.0833 [-6.2500, +0.0000] |
| 4 | echo | -0.0042 [-0.0091, +0.0004] | +0.1065 [-0.3752, +0.5845] | +2.0833 [+0.0000, +6.2500] |

## ARC-Easy

96 examples, 96 resampling clusters, 5327 passage targets.

| Arm and roles | PPL | Next-token accuracy | Logit RMSE | Changed sets | Return KiB/target | Peak ledger MiB | Task accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4/echo | 7.592 | 57.97% | 0.406 | 18.35% | 89.02 | 240.00 | 77.1% |
| 4/best plain | 7.672 | 58.18% | 0.431 | 18.07% | 98.72 | 0.00 | 76.0% |
| 4/matched plain 4/echo plain | 7.651 | 57.65% | 0.519 | 20.41% | 89.02 | 0.00 | 76.0% |
| 4/rect | 7.627 | 58.08% | 0.406 | 18.30% | 89.03 | 27.07 | 76.0% |
| grouped | 7.591 | 57.91% | 0.149 | 5.24% | 313.38 | 0.00 | 77.1% |
| native | 7.591 | 57.89% | 0.000 | 0.00% | — | 0.00 | 76.0% |

The following differences subtract the comparator from optimized Causal Rectification. Brackets contain the paired 95% cluster-bootstrap interval.

| Bits | Comparator | ΔNLL [interval] | Δ next-token accuracy, pp [interval] | Δ task accuracy, pp [interval] |
|---:|---|---:|---:|---:|
| 4 | matched plain | -0.0032 [-0.0172, +0.0105] | +0.4318 [+0.0566, +0.8065] | +0.0000 [-4.1667, +4.1667] |
| 4 | best plain | -0.0059 [-0.0178, +0.0057] | -0.0939 [-0.4806, +0.3129] | +0.0000 [-4.1667, +4.1667] |
| 4 | echo | +0.0046 [-0.0062, +0.0150] | +0.1126 [-0.3103, +0.5356] | -1.0417 [-3.1250, +0.0000] |

[All aggregate metrics](summary.csv) · [Paired differences and intervals](paired.csv) · [Layer-level diagnostics](mechanism.csv)
