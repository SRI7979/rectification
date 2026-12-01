# Pretrained two-rank Gloo inference

Joint FP8 dispatch and return reduced measured application bytes by **48.53% on Granite** and **48.87% on OLMoE** across two short requests per checkpoint. Both sharded BF16 models exactly matched the earlier grouped BF16 implementation. Both FP8 models exactly matched their independently encoded and decoded reference trajectories on prefill logits, routing and greedy tokens. The separately transported CPU shadow accepted all nine selected Granite codecs and all seven selected OLMoE codecs. [Granite joint run](live_joint_granite_gloo.json) · [OLMoE joint run](live_joint_olmoe_gloo.json) · [Granite shadow gate](granite_live/eligible.json) · [OLMoE shadow gate](olmoe_live/eligible.json)

## Measured bytes

Both ranks used an eight-token development prompt, generated two tokens with a fresh KV cache and routed each perturbed layer normally. The expert shards were contiguous, with 16 of 32 experts per rank on 24-layer Granite and 32 of 64 per rank on 16-layer OLMoE. Local experts consumed BF16. Each row below sums both ranks’ outbound bytes over prefill and one cached decode. Transport uses fixed-size records with a 40-byte dispatch prefix and 16-byte return prefix. FP8 includes one FP16 scale per block of 128. The dispatch column includes unused expert/gate padding. The count exchange contributes eight off-rank bytes per rank per layer per forward. Both joint codecs are stateless. [Model and packet formats](live_joint.md)

| Model | Both legs | Records per leg | Dispatch bytes / row | Return bytes / row | Dispatch B | Return B | Counts B | Total B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Granite | BF16 | 431 | 2,088 | 2,064 | 899,928 | 889,584 | 768 | 1,790,280 |
| Granite | FP8 | 431 | 1,080 | 1,056 | 465,480 | 455,136 | 768 | 921,384 |
| OLMoE | BF16 | 287 | 4,136 | 4,112 | 1,187,032 | 1,180,144 | 512 | 2,367,688 |
| OLMoE | FP8 | 287 | 2,120 | 2,096 | 608,440 | 601,552 | 512 | 1,210,504 |

## Local Granite timing

| Host condition | Codec on both legs | Request p50 / p95, ms | TTFT p50 / p95, ms | Inter-token p50 / p95, ms |
|---|---|---:|---:|---:|
| Awake replication | BF16 | 249.84 / 307.92 | 207.55 / 234.46 | 42.31 / 80.34 |
| Awake replication | FP8 | 253.10 / 288.61 | 209.79 / 243.56 | 43.35 / 46.69 |
| Initial run, power transitions | BF16 | 524.36 / 617.21 | 435.05 / 520.56 | 83.27 / 104.36 |
| Initial run, power transitions | FP8 | 521.21 / 689.85 | 432.54 / 587.11 | 83.04 / 109.75 |

On the awake M4 CPU, the median **paired** FP8-minus-BF16 request difference was **+3.20 ms** with a 95% percentile bootstrap interval of **[−8.29, +4.24] ms**. With 48.53% fewer application bytes, the interval spans both faster and slower requests. Each run used three warmups, 12 interleaved repetitions per arm, the same randomized arm order and synchronized rank maxima. The table shows marginal percentiles for each arm. [Awake paired timings](live_joint_granite_gloo_awake.json)

An initial run gave a paired difference of +10.35 ms [+0.21, +22.63]. The macOS power log recorded three sleep and three dark-wake transitions during that run, prompting an engineering replication with `caffeinate -i`. The replication had zero recorded sleep/wake transitions. All per-rank quality metrics, routes measured against the reference, generated IDs, and application-byte counts reproduced exactly. The two timing studies are reported separately. Physical GPU latency remains open. OLMoE collected numerical results only. [Initial paired timings](live_joint_granite_gloo.json) · [Power windows and report hashes](live_joint_granite_power.json)

## Numerical checks

Each model scored only 16 development targets. Granite native, grouped BF16 and FP8 all predicted 2/16 correctly; OLMoE predicted 6/16 in every arm. The models’ grouped BF16 outputs can differ from native BF16 because the sender groups change the summation order. Granite logit RMSE versus native rose from 0.0835 under grouped BF16 to 0.2226 under FP8, and changed routing sets rose from 11/384 to 39/384. On OLMoE RMSE rose from 0.0884 to 0.1588 and changed routing sets rose from 10/256 to 24/256. Grouped BF16 matched all four native greedy positions on each model. FP8 matched three on Granite and four on OLMoE. These prompts test transport and model behavior. The held-out evaluations address quality. [Granite rank records](live_joint_granite_gloo.json) · [OLMoE rank records](live_joint_olmoe_gloo.json) · [Separate held-out joint comparison](../sideinfo/FRESH_RESULTS.md)

All selected return codecs passed the separately transported live shadow. Both ranks compared independently encoded returns and home-side combinations at every layer of both forwards. Every selected candidate produced zero changed return bytes, header mismatches and out-of-tolerance output coordinates. Granite transported 431 rows per candidate. OLMoE transported 287 for most candidates and 288 for stateless shared-prediction P3 after the routing diverged. The single-ledger candidates used up to 8,448 bytes per rank on Granite and 16,896 bytes on OLMoE. This check exercises actual loopback communication and CPU codec arithmetic. CUDA eligibility requires the corresponding device runs. [Granite rank zero](granite_live/shadow0.json) · [Granite rank one](granite_live/shadow1.json) · [OLMoE rank zero](olmoe_live/shadow0.json) · [OLMoE rank one](olmoe_live/shadow1.json)

Both checkpoint runs consumed the 84-cell standalone Gloo FP8 gate. The joint verifier independently recomputed source hashes, record pitches, counts, quality metrics and the reported timing statistics. Each shadow eligibility file was also reproduced in a separate verifier invocation. [Reproduction commands](live_joint.md) · [Joint verifier](live_joint_verify.py) · [Shadow verifier](live_shadow.py) · [External packet gate](fp8_joint_gloo.json)
