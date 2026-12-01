# Quality, latency and exposed bandwidth

[E] The observed front below minimizes median request latency and prompt NLL on each of the two short Granite development prompts. Each point uses the same implementation for quality and timing. Different arithmetic can change subsequent routing. The uncertainty bars are p05–p95 across nine synchronized timed repetitions. Each prompt contributes one short loss observation. [Figure](quality_latency_frontier.png) · [Source data](../resident/results/run.json) · [Staged-versus-resident controls](../resident/results/SERVING.md)

- wt-train-48-1569: Rotated ordinary, Grouped BF16.
- wt-train-49-2569: Native BF16, Grouped BF16, Predictive, GEMM + rank.

[D] Let M be the remote returns, B the serialized return bytes saved and Δt the added local GPU codec time versus grouped BF16. With matched dispatch and fixed routes, full exposure permits a latency break-even at B/Δt. If only a fraction f of the saved transfer is exposed, the threshold is fB/Δt. A faster link reduces the value of each saved byte. The table uses measured M4 command-buffer medians and assumes f=1, no new startups, no packet padding and equal expert computation. These are conditional bandwidth thresholds in decimal GB/s; no physical link was measured.

| Model | Remote returns | Saved bytes | Ordinary threshold | Frozen predictive | GEMM + rank |
|---|---:|---:|---:|---:|---:|
| olmoe | 8 | 26,624 | 2.70 | 0.06 | 0.10 |
| olmoe | 96 | 319,488 | 2.76 | 0.27 | 0.37 |
| olmoe | 1,024 | 3,407,872 | 8.17 | 0.74 | 1.68 |
| olmoe | 4,096 | 13,631,488 | 27.01 | 1.78 | 3.09 |
| granite | 8 | 13,312 | 1.97 | 0.04 | 0.06 |
| granite | 96 | 159,744 | 4.02 | 0.28 | 0.35 |
| granite | 1,024 | 1,703,936 | 4.38 | 0.44 | 0.88 |
| granite | 4,096 | 6,815,744 | 16.33 | 1.23 | 2.32 |

[D] The ordinary and predictive two-bit packets have identical widths within a model. On identical routing, switching between those two codecs saves zero additional transport bytes. Any extra predictive compute must earn its place through a quality constraint or a genuine change in the workload. At different rates and on live routes, compare complete bytes and request time from the same workload. CUDA execution, topology, overlap and load skew can move every threshold. [Raw conditional calculations](performance.json) · [GPU attribution](../resident/results/KERNELS.md)
