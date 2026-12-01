# Full-model Granite GPU observation

[E] Each timed request executes the complete pinned 24-layer Granite model and its autoregressive KV cache on one Apple M4. The two development prompts each have 12 input tokens and three generated tokens. Three warmups and nine interleaved repetitions are used per arm per prompt. Native Torch uses its usual MoE combine. All other arms use the same grouped-BF16 remote/local protocol. Rotated ordinary and every predictive arm emit 400-byte return records. Active counts and conditioning can differ by method. Ratios use the direct grouped BF16 request on each prompt. The intervals resample nine interleaved repetitions and describe run variability on these workloads. This study contains no physical network.

| Prompt | Path | TTFT p50 ms | ITL p50 ms | Request p50 ms | p95 ms | Request/grouped [95%] |
|---|---|---|---|---|---|---|
| wt-train-48-1569 | native/native | 123.5 | 69.4 | 268.0 | 272.8 | 1.03 [0.94, 1.04] |
| wt-train-48-1569 | grouped_bf16/staged | 171.3 | 118.0 | 405.9 | 448.3 | 1.56 [1.47, 1.62] |
| wt-train-48-1569 | grouped_bf16/same | 124.1 | 68.7 | 260.7 | 273.5 | 1.00 [1.00, 1.00] |
| wt-train-48-1569 | rotated2/staged | 177.4 | 111.4 | 409.1 | 430.9 | 1.57 [1.50, 1.62] |
| wt-train-48-1569 | rotated2/same | 111.9 | 69.0 | 249.9 | 275.9 | 0.96 [0.88, 1.06] |
| wt-train-48-1569 | shared32_single/staged | 199.2 | 130.7 | 465.1 | 486.4 | 1.78 [1.62, 1.82] |
| wt-train-48-1569 | shared32_single/weights_only | 201.1 | 127.4 | 469.9 | 502.8 | 1.80 [1.70, 1.87] |
| wt-train-48-1569 | shared32_single/same | 136.5 | 75.5 | 287.1 | 320.1 | 1.10 [0.99, 1.24] |
| wt-train-48-1569 | shared32_single/rank | 139.0 | 76.3 | 288.1 | 325.7 | 1.11 [1.10, 1.23] |
| wt-train-48-1569 | shared32_single/gemm_rank | 134.2 | 79.0 | 281.7 | 302.2 | 1.08 [1.04, 1.16] |
| wt-train-49-2569 | native/native | 126.6 | 68.8 | 262.5 | 278.7 | 0.98 [0.85, 1.11] |
| wt-train-49-2569 | grouped_bf16/staged | 185.9 | 121.0 | 411.1 | 440.5 | 1.54 [1.50, 1.89] |
| wt-train-49-2569 | grouped_bf16/same | 127.9 | 70.2 | 267.3 | 270.4 | 1.00 [1.00, 1.00] |
| wt-train-49-2569 | rotated2/staged | 182.7 | 121.5 | 409.4 | 432.5 | 1.53 [1.41, 1.75] |
| wt-train-49-2569 | rotated2/same | 128.3 | 70.9 | 269.8 | 277.3 | 1.01 [0.88, 1.16] |
| wt-train-49-2569 | shared32_single/staged | 216.6 | 140.0 | 478.3 | 511.2 | 1.79 [1.74, 2.04] |
| wt-train-49-2569 | shared32_single/weights_only | 217.0 | 142.2 | 469.6 | 499.1 | 1.76 [1.73, 2.01] |
| wt-train-49-2569 | shared32_single/same | 144.8 | 85.8 | 316.0 | 324.4 | 1.18 [1.16, 1.35] |
| wt-train-49-2569 | shared32_single/rank | 142.1 | 86.9 | 315.1 | 317.7 | 1.18 [1.01, 1.36] |
| wt-train-49-2569 | shared32_single/gemm_rank | 139.4 | 80.9 | 300.3 | 301.8 | 1.12 [0.98, 1.25] |

## Controlled placement and arithmetic comparisons

| Prompt | Numerator | Denominator | Latency ratio [95%] |
|---|---|---|---|
| wt-train-48-1569 | shared32_single/weights_only | shared32_single/staged | 1.01 [0.97, 1.08] |
| wt-train-48-1569 | shared32_single/same | shared32_single/weights_only | 0.61 [0.57, 0.68] |
| wt-train-48-1569 | shared32_single/rank | shared32_single/same | 1.00 [0.90, 1.11] |
| wt-train-48-1569 | shared32_single/gemm_rank | shared32_single/same | 0.98 [0.88, 1.14] |
| wt-train-48-1569 | rotated2/same | grouped_bf16/same | 0.96 [0.88, 1.06] |
| wt-train-49-2569 | shared32_single/weights_only | shared32_single/staged | 0.98 [0.95, 1.03] |
| wt-train-49-2569 | shared32_single/same | shared32_single/weights_only | 0.67 [0.65, 0.68] |
| wt-train-49-2569 | shared32_single/rank | shared32_single/same | 1.00 [0.87, 1.00] |
| wt-train-49-2569 | shared32_single/gemm_rank | shared32_single/same | 0.95 [0.82, 0.97] |
| wt-train-49-2569 | rotated2/same | grouped_bf16/same | 1.01 [0.88, 1.16] |

[F] Staged mode runs the Phase 5 return path with CPU-side weights preloaded equally for all staged treatments. Weights-only mode keeps the two independent parameter replicas in their original custom Metal storage. Direct mode uses GPU-resident route plans, inputs, outputs, histories and reusable buffers. Rank mode then changes the owner expansion order; GEMM additionally uses batched FP32 input and sender-output projection. Direct and staged implementations use different plan shapes and queues, so their residual difference includes both orchestration and layout. The synchronized host intervals include the native router’s per-expert segment-count readback. Timed direct paths do no explicit CPU readback of codec data.

## Explicit codec data staging

| Prompt | Method | MPS → host MiB | Host → Metal MiB | Metal → host MiB | Host → MPS MiB |
|---|---|---|---|---|---|
| wt-train-48-1569 | grouped_bf16/staged | 5.28 | 4.27 | 0.66 | 0.66 |
| wt-train-48-1569 | rotated2/staged | 5.28 | 4.26 | 0.66 | 0.66 |
| wt-train-48-1569 | shared32_single/staged | 5.93 | 44.38 | 0.66 | 0.66 |
| wt-train-48-1569 | shared32_single/weights_only | 5.93 | 8.38 | 0.66 | 0.66 |
| wt-train-48-1569 | shared32_single/same | 0.00 | 0.00 | 0.00 | 0.00 |
| wt-train-49-2569 | grouped_bf16/staged | 5.28 | 4.24 | 0.66 | 0.66 |
| wt-train-49-2569 | rotated2/staged | 5.28 | 4.23 | 0.66 | 0.66 |
| wt-train-49-2569 | shared32_single/staged | 5.93 | 44.25 | 0.66 | 0.66 |
| wt-train-49-2569 | shared32_single/weights_only | 5.93 | 8.25 | 0.66 | 0.66 |
| wt-train-49-2569 | shared32_single/same | 0.00 | 0.00 | 0.00 | 0.00 |

[F] Both endpoints have permanent predictor installations in direct mode. The device still copies BF16 dispatch hidden vectors and sparse IDs/gates locally for sender-only access. All implementations also execute 24 native expert-count readbacks per model forward, for 18 KiB of logical count values across these three-token requests. These staging counters describe program transfers. Physical DRAM traffic and physical link bytes remain unmeasured.

## Development arithmetic check

| Candidate | Targets | ΔNLL vs direct | One-sided upper 95% | 0.01 screen | Logit RMSE | Route change | Matched greedy tokens |
|---|---|---|---|---|---|---|---|
| shared32_single/rank | 504 | +0.017792 | +0.049498 | unresolved | 0.70210 | 21.776% | 5/6 |
| shared32_single/gemm_rank | 504 | -0.027442 | +0.008421 | passes | 0.74602 | 30.390% | 5/6 |

[F] Each forward has separate evolving routes and newly zeroed history. The first two rows for the score aggregation use the short timing prompts; the other ten use up to 48 paired targets from each reused development document. Intervals resample documents with common draws and weight scored positions. The longer examples compare against the direct frozen-arithmetic implementation. For the short prompts, raw logit/route differences use the original staged codec. The documented direct/staged equality determines when those logit comparisons coincide. Reused development data provide an engineering check.

| Prompt | Path | NLL | RMSE vs own original | Changed top-8 | Prefill return B | Staged host → Metal B per request |
|---|---|---|---|---|---|---|
| wt-train-48-1569 | native/native | 2.1061 | 0.0000 | 0 | 0 | 0 |
| wt-train-48-1569 | instrumented/native | 2.1061 | 0.0000 | 0 | 0 | 0 |
| wt-train-48-1569 | grouped_bf16/staged | 2.0881 | 0.0000 | 0 | 2978352 | 4481040 |
| wt-train-48-1569 | grouped_bf16/same | 2.0881 | 0.0000 | 0 | 2978352 | 0 |
| wt-train-48-1569 | rotated2/staged | 2.3248 | 0.0000 | 0 | 576000 | 4470720 |
| wt-train-48-1569 | rotated2/same | 2.3248 | 0.0000 | 0 | 576000 | 0 |
| wt-train-48-1569 | shared32_single/staged | 2.2494 | 0.0000 | 0 | 575600 | 46539984 |
| wt-train-48-1569 | shared32_single/weights_only | 2.2494 | 0.0000 | 0 | 575600 | 8791248 |
| wt-train-48-1569 | shared32_single/same | 2.2494 | 0.0000 | 0 | 575600 | 0 |
| wt-train-48-1569 | shared32_single/rank | 2.1992 | 0.5565 | 33 | 574800 | 0 |
| wt-train-48-1569 | shared32_single/gemm_rank | 2.1473 | 0.6525 | 56 | 576400 | 0 |
| wt-train-49-2569 | native/native | 4.4327 | 0.0000 | 0 | 0 | 0 |
| wt-train-49-2569 | instrumented/native | 4.4327 | 0.0000 | 0 | 0 | 0 |
| wt-train-49-2569 | grouped_bf16/staged | 4.3749 | 0.0000 | 0 | 2945328 | 4443888 |
| wt-train-49-2569 | grouped_bf16/same | 4.3749 | 0.0000 | 0 | 2945328 | 0 |
| wt-train-49-2569 | rotated2/staged | 4.8217 | 0.0000 | 0 | 568800 | 4439760 |
| wt-train-49-2569 | rotated2/same | 4.8217 | 0.0000 | 0 | 568800 | 0 |
| wt-train-49-2569 | shared32_single/staged | 4.4646 | 0.0000 | 0 | 564400 | 46396640 |
| wt-train-49-2569 | shared32_single/weights_only | 4.4646 | 0.0000 | 0 | 564400 | 8647904 |
| wt-train-49-2569 | shared32_single/same | 4.4646 | 0.0000 | 0 | 564400 | 0 |
| wt-train-49-2569 | shared32_single/rank | 4.4646 | 0.0000 | 0 | 564400 | 0 |
| wt-train-49-2569 | shared32_single/gemm_rank | 4.2586 | 0.4910 | 67 | 566000 | 0 |

[F] The reported allocations include all simultaneously constructed diagnostic variants and both custom and Torch buffers. They are lower-bound snapshots of this harness and do not isolate deployed peak memory. [Raw repetitions, diagnostics, prompts and hashes](run.json) · [Latency and throughput](serving.csv)
