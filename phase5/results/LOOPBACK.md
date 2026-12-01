# Sharded inference on local loopback

[E] Each rank owns its experts and one eight-token request. The complete Granite model uses live routing, real collective buffers and a KV cache to generate two tokens. Timing uses three warmups and twelve synchronized slowest-rank measurements per arm. A separate numerical run used the same two development prompts. CPU and memory load from concurrent jobs varied during the fixed-order sweep. These are engineering observations on a shared 16 GiB host.

| Candidate | TTFT p50 ms | ITL p50 ms | Request p50/p95 ms | Prefill tok/s | Decode tok/s | Whole request generated tok/s |
|---|---|---|---|---|---|---|
| Grouped BF16 | 543.0 | 113.6 | 660.5 / 750.6 | 29.47 | 17.61 | 6.06 |
| Fitted ordinary 2-bit | 772.9 | 185.7 | 981.3 / 1,112.8 | 20.70 | 10.77 | 4.08 |
| Rotated ordinary 2-bit | 1,158.4 | 337.9 | 1,465.3 / 2,931.5 | 13.81 | 5.92 | 2.73 |
| Rotated dual history (Echo adaptation) | 8,897.4 | 4,250.1 | 13,998.1 / 22,119.3 | 1.80 | 0.47 | 0.29 |
| Phase 4 shared32 + single EMA | 1,134.7 | 386.9 | 1,517.3 / 1,765.7 | 14.10 | 5.17 | 2.64 |

[E] Every compressed arm had a higher observed median request time than grouped BF16 in this run. The particularly long dual-history observation is sensitive to contention and buffer pressure. The deployment ordering on physical GPUs is unknown. [All raw timing and measured stage statistics](../dist/results/granite-loopback-bench/summary.json) · [Performance plot](loopback_quality_time.png) · [Complete inference harness](../dist/inference.py)
