# Mandatory development baselines

[E] Each row summarizes the same 12 historical development articles within its model. NLL is the sum of next-token losses divided by the target count. Application bytes include both physical record lengths at every valid position. Metal latency is the median device-command-buffer time for both codec legs on layer 5 with 1,024 remote pairs. The latency fixture measures single-M4 codec work. The end-to-end quality scorer uses CPU BF16 model execution.

## olmoe

| Method | NLL | PPL | Accuracy | Dispatch B/target | Return B/target | Total B/target | Metal µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| bf16_grouped | 3.318594 | 27.621 | 41.135% | 324,382 | 324,039 | 648,420 | 818.0 |
| fp8_fp8 | 3.321455 | 27.701 | 41.667% | 165,540 | 165,198 | 330,738 | 1,037.0 |
| nv4_nv4 | 3.343801 | 28.327 | 41.312% | 92,580 | 92,237 | 184,817 | 1,451.2 |
| mx4_mx4 | 3.458281 | 31.762 | 42.199% | 87,426 | 87,083 | 174,509 | 1,085.1 |
| int4_int4 | 3.349848 | 28.498 | 40.780% | 92,406 | 92,063 | 184,469 | 1,056.0 |
| fp8_ordinary4 | 3.344980 | 28.360 | 41.135% | 165,462 | 92,013 | 257,476 | 1,275.0 |
| fp8_pred4 | 3.325373 | 27.809 | 41.844% | 165,678 | 92,133 | 257,811 | 2,655.2 |
| fp8_pred_cr4 | 3.330150 | 27.943 | 41.489% | 165,626 | 92,104 | 257,730 | 2,879.1 |

[E] Target tokens: 564. The prospective development margin is 0.004988 nat/target. The three joint four-bit arms exceed that margin, so joint FP8 proceeds as the primary comparator.

## granite

| Method | NLL | PPL | Accuracy | Dispatch B/target | Return B/target | Total B/target | Metal µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| bf16_grouped | 2.981379 | 19.715 | 44.570% | 251,365 | 250,853 | 502,219 | 387.0 |
| fp8_fp8 | 2.982721 | 19.741 | 44.288% | 128,862 | 128,349 | 257,211 | 537.9 |
| nv4_nv4 | 3.038743 | 20.879 | 43.300% | 72,952 | 72,440 | 145,391 | 741.0 |
| mx4_mx4 | 3.098113 | 22.156 | 42.595% | 68,565 | 68,053 | 136,618 | 569.2 |
| int4_int4 | 3.081740 | 21.796 | 43.724% | 72,559 | 72,047 | 144,606 | 553.9 |
| fp8_ordinary4 | 3.014813 | 20.385 | 43.865% | 128,886 | 71,967 | 200,852 | 671.7 |
| fp8_pred4 | 2.990971 | 19.905 | 44.288% | 128,859 | 71,952 | 200,810 | 1,393.4 |
| fp8_pred_cr4 | 2.989273 | 19.871 | 44.711% | 128,856 | 71,950 | 200,806 | 1,510.2 |

[E] Target tokens: 709. The prospective development margin is 0.004988 nat/target. The three joint four-bit arms exceed that margin, so joint FP8 proceeds as the primary comparator.

[F] Every development batch passed the historical absolute loss, accuracy and packet-byte checks and the corresponding grouped-reference routing check. The route and logit reference is the physically grouped BF16 arm. Full article-level statistics include unordered route-set changes and squared logit errors. [Raw scores](results/baselines) · [Metal records](../metal/results/baseline) · [Wire audit](checks/wires.json)
