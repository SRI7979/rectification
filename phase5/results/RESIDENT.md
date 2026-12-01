# Granite inference with a resident M4 GPU model

[E] Relative to grouped BF16, median request latency for shared32 with a single EMA was 9.1% higher on the first prompt and 19.7% higher on the second. Rotated ordinary 2-bit latency was 2.4% lower and 0.3% lower, respectively. These are synchronized measurements on one Apple M4 with explicit host staging.

[F] The pretrained Granite model ran on MPS with BF16 parameters, automatic CPU operator fallback disabled, live routing in all 24 layers and a resident KV cache. One request supplied 12 prompt tokens and generated 3 tokens greedily. Prompt 1 is `wt-train-48-1569`. Prompt 2 is `wt-train-49-2569`. Both come from the published Phase 4 development set.

## Synchronized latency and throughput

[F] Each arm ran 2 warmups and 7 measured repetitions per prompt, in the table’s fixed arm order. TTFT covers prefill through greedy selection of the first token. ITL pools the 2 cached decode steps from each repetition. Request time covers prefill through the final token. Prefill and decode rates use median TTFT and ITL. Whole-request throughput divides generated tokens by median request time. Brackets show the 5th and 95th percentiles of per-request throughput across repeats. These tail estimates carry substantial sampling uncertainty.

| Prompt | Method | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Request p50 / p95 (ms) | Prefill / decode tok/s | Generated tok/s [p05, p95] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Native BF16 | 142.2 / 157.3 | 72.7 / 82.5 | 283.3 / 307.1 | 84.38 / 13.76 | 10.59 [9.77, 11.91] |
| 1 | Instrumented BF16 | 129.6 / 164.4 | 70.1 / 84.2 | 271.5 / 323.1 | 92.57 / 14.27 | 11.05 [9.32, 12.28] |
| 1 | Grouped BF16 | 195.4 / 217.9 | 125.7 / 178.7 | 455.2 / 549.8 | 61.43 / 7.95 | 6.59 [5.49, 7.43] |
| 1 | Rotated ordinary 2-bit | 206.4 / 223.7 | 122.0 / 149.2 | 444.2 / 490.3 | 58.14 / 8.19 | 6.75 [6.13, 7.28] |
| 1 | Shared32 + single EMA | 209.0 / 240.4 | 137.5 / 170.2 | 496.6 / 554.7 | 57.43 / 7.27 | 6.04 [5.42, 6.72] |
| 2 | Native BF16 | 165.2 / 195.2 | 97.7 / 169.0 | 371.3 / 501.8 | 72.63 / 10.23 | 8.08 [6.06, 10.78] |
| 2 | Instrumented BF16 | 142.2 / 157.5 | 84.5 / 91.0 | 307.7 / 331.8 | 84.38 / 11.83 | 9.75 [9.05, 11.00] |
| 2 | Grouped BF16 | 187.0 / 207.5 | 118.0 / 160.3 | 427.0 / 493.4 | 64.16 / 8.47 | 7.03 [6.09, 7.67] |
| 2 | Rotated ordinary 2-bit | 194.7 / 199.2 | 118.2 / 137.9 | 425.6 / 466.5 | 61.63 / 8.46 | 7.05 [6.44, 7.18] |
| 2 | Shared32 + single EMA | 227.1 / 242.9 | 142.8 / 163.2 | 511.0 / 552.7 | 52.85 / 7.00 | 5.87 [5.43, 6.25] |

## Numerical checks

[E] On both prompts, instrumented BF16 matched native MPS prefill logits and top-eight expert sets. Grouped BF16 with Metal returns matched the same MPS model with a CPU return implementation. The last column compares each Metal return path with its own CPU implementation on the same MPS body. Greedy agreement counts matching token positions after each method feeds back its own choices.

| Prompt | Method | NLL (nat/token) | Correct targets | Logit RMSE vs native | Changed top-8 sets | Greedy matches vs native | Logit RMSE vs own CPU codec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Native BF16 | 2.106 | 8/12 | 0.0000 | 0.0% | 3/3 | — |
| 1 | Instrumented BF16 | 2.106 | 8/12 | 0.0000 | 0.0% | 3/3 | — |
| 1 | Grouped BF16 | 2.088 | 8/12 | 0.0745 | 2.8% | 3/3 | 0 |
| 1 | Rotated ordinary 2-bit | 2.325 | 7/12 | 1.3962 | 49.7% | 2/3 | 0.7769 |
| 1 | Shared32 + single EMA | 2.249 | 7/12 | 0.7904 | 41.0% | 3/3 | 0.6745 |
| 2 | Native BF16 | 4.433 | 4/12 | 0.0000 | 0.0% | 3/3 | — |
| 2 | Instrumented BF16 | 4.433 | 4/12 | 0.0000 | 0.0% | 3/3 | — |
| 2 | Grouped BF16 | 4.375 | 4/12 | 0.1238 | 4.5% | 3/3 | 0 |
| 2 | Rotated ordinary 2-bit | 4.822 | 3/12 | 1.0082 | 47.6% | 3/3 | 0.6018 |
| 2 | Shared32 + single EMA | 4.465 | 4/12 | 0.6758 | 41.0% | 3/3 | 0.4633 |

## Staging and return volume

[F] The table shows median explicit copy sizes in MiB per complete request. MPS-to-host includes the gate-weighted expert vectors, slot order, gate weights and predictive input where used. The native router also materialized 18 KiB, 18 KiB of logical host-side expert counts per request on prompts 1 and 2. The shared-memory buffer interface counts actual program copies. Cache behavior and physical memory traffic require separate hardware measurements.

| Prompt | Method | MPS → host | Host → Metal buffers | Metal buffers → host | Host → MPS |
| --- | --- | --- | --- | --- | --- |
| 1 | Native BF16 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1 | Instrumented BF16 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1 | Grouped BF16 | 5.276 | 4.273 | 0.656 | 0.656 |
| 1 | Rotated ordinary 2-bit | 5.276 | 4.264 | 0.656 | 0.656 |
| 1 | Shared32 + single EMA | 5.932 | 44.384 | 0.656 | 0.656 |
| 2 | Native BF16 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 | Instrumented BF16 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 | Grouped BF16 | 5.276 | 4.238 | 0.656 | 0.656 |
| 2 | Rotated ordinary 2-bit | 5.276 | 4.234 | 0.656 | 0.656 |
| 2 | Shared32 + single EMA | 5.932 | 44.247 | 0.656 | 0.656 |

[E] Return KiB counts serialized records created on the device. Dispatch KiB uses the BF16 dispatch protocol and observed routing. Codec device time sums the timed Metal return-path command buffers across all layers and generation steps. Neither byte column measures traffic over a physical network.

| Prompt | Metal return method | Return KiB | Modeled dispatch KiB | Codec device ms |
| --- | --- | --- | --- | --- |
| 1 | Grouped BF16 | 3,404.4 | 3,411.2 | 2.69 |
| 1 | Rotated ordinary 2-bit | 657.8 | 3,401.1 | 3.87 |
| 1 | Shared32 + single EMA | 658.6 | 3,405.2 | 22.76 |
| 2 | Grouped BF16 | 3,368.1 | 3,375.0 | 2.39 |
| 2 | Rotated ordinary 2-bit | 652.0 | 3,371.0 | 3.68 |
| 2 | Shared32 + single EMA | 645.3 | 3,336.7 | 28.52 |

## Sampled memory and scope

[E] The model held 2,545.6 MiB of unique parameter storage during inference. The device transfer preserved the embedding and output-head alias. The following values are the largest sampled counters across measured repetitions and both prompts. PyTorch MPS and driver allocation counters have different scopes and overlap. Sampling at trial entry and after token steps gives lower bounds on their peaks.

| Method | Torch MPS MiB | Driver MiB |
| --- | --- | --- |
| Native BF16 | 2,550.1 | 3,198.9 |
| Instrumented BF16 | 2,550.1 | 3,198.9 |
| Grouped BF16 | 2,550.1 | 3,206.5 |
| Rotated ordinary 2-bit | 2,550.1 | 3,214.2 |
| Shared32 + single EMA | 2,550.1 | 3,221.8 |

[F] Fixed order, two reused development texts and single-device CPU staging limit the conclusions about serving performance and general language quality. Distributed speedups require separate physical multi-GPU runs.

[Raw samples and per-prompt tokens](../metal/resident-granite-run.json) · [Runner and reproduction](../metal/resident-granite.md) · [Report generator](../metal/resident_report.py). Input SHA-256 `818384582460183f3c7bd9cccc53cb015a19d0db94b77fec35d30fb9c89254f5`.
