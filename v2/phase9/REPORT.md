# Rectification V2 · Phase 9

**[E] Outcome: Fail.** The cross-model success criteria were missed. The decisions below show which individual model and arm claims passed. Fresh confirmation covered OLMoE: 416 articles, 26,208 targets; Granite: 368 articles, 28,516 targets. A's entire logit tensors were bit-identical to uncoded joint FP8 on every article. Counts are actual application bytes over both legs.

| Model | Arm | Total bytes | Fraction saved, 97.5% interval (%) | Excess NLL, 97.5% interval | Decision |
|---|---|---:|---:|---:|---|
| OLMoE | base | 8,599,079,358 | 0.00% [0.00, 0.00] | +0.00000 [+0.00000, +0.00000] | reference |
| OLMoE | A | 7,383,119,104 | 14.14% [14.13, 14.15] | +0.00000 [+0.00000, +0.00000] | pass |
| OLMoE | B | 6,739,464,848 | 21.63% [21.61, 21.64] | +0.00250 [-0.00008, +0.00508] | fail |
| Granite | base | 7,311,561,201 | 0.00% [0.00, 0.00] | +0.00000 [+0.00000, +0.00000] | reference |
| Granite | A | 6,681,876,352 | 8.61% [8.60, 8.63] | +0.00000 [+0.00000, +0.00000] | fail |
| Granite | B | 6,483,547,056 | 11.32% [11.31, 11.34] | +0.00267 [-0.00012, +0.00546] | fail |

[D] A requires a savings lower bound of at least 10%. B requires at least 15% and an excess-loss upper bound below ln(1.005) = 0.004988. Intervals use paired article influences with a Bonferroni-adjusted one-sided error of 0.0125. [Preregistered rule and power assumptions](PROTOCOL.md) · [Frozen methods](freeze.json)

![Quality and bytes compared with joint FP8](pareto.png)

| Model | Arm | Dispatch bytes | Combine bytes |
|---|---|---:|---:|
| OLMoE | base | 4,304,010,654 | 4,295,068,704 |
| OLMoE | A | 3,699,187,712 | 3,683,931,392 |
| OLMoE | B | 3,699,213,440 | 3,040,251,408 |
| Granite | base | 3,663,060,081 | 3,648,501,120 |
| Granite | A | 3,499,933,440 | 3,181,942,912 |
| Granite | B | 3,499,593,472 | 2,983,953,584 |

## Development selection

[F] Four table models shared the same four-state byte-rANS implementation. Each was calibrated on 24 separate articles. The 12 development articles were used only for selection. Smaller groups add position context within a layer and direction. The frequencies, cumulatives and inverse decode lookup are fixed before confirmation.

| Model | Channels per table | Total development saving | Frequency storage (MiB) | Runtime tables (MiB) |
|---|---:|---:|---:|---:|
| OLMoE | 2048 | 13.89% | 0.016 | 0.156 |
| OLMoE | 128 | 14.05% | 0.250 | 2.500 |
| OLMoE | 32 | 14.06% | 1.000 | 10.000 |
| OLMoE | 8 | 14.07% | 4.000 | 40.000 |
| Granite | 1024 | 7.42% | 0.023 | 0.234 |
| Granite | 128 | 8.26% | 0.188 | 1.875 |
| Granite | 32 | 8.35% | 0.750 | 7.500 |
| Granite | 8 | 8.52% | 3.000 | 30.000 |

[D] Sizes are per complete replica. Eight full replicas require eight times this storage. Installing seven additional replicas transfers seven frequency sets plus any deployment metadata. Online traffic excludes installation. Each FP8 record pays for its original header, routes, scales, four terminal states, a length and 128-byte alignment. The ordinary joint FP8 and fitted four-bit records retain their original unpadded pitches.

[E] The earlier exploratory coder reported 14.14% and 10.87% development savings. This experiment changed the calibration articles and used four interleaved states per packet. The smaller context groups improved savings within this format. The difference from the earlier study does not isolate the cost of either change. [Earlier exploratory report](../fp8_entropy/REPORT.md)

[E] OLMoE switched layers 1 predictive, 2 predictive, 3 predictive, 4 predictive, 8 predictive, 9 predictive, 11 predictive, 14 predictive. Granite switched layers 5 predictive, 6 predictive, 7 predictive, 23 predictive. Layer indices start at zero. Full-model development loss, including all downstream rerouting, determined eligibility. The distortion ranking is a local proxy computed on reconstructed FP8 development returns.

| Model | Switched returns | Excess NLL | Total bytes saved |
|---|---:|---:|---:|
| OLMoE | 1 | +0.00200 | 15.05% |
| OLMoE | 2 | -0.00127 | 16.04% |
| OLMoE | 3 | -0.00629 | 16.92% |
| OLMoE | 4 | -0.00352 | 17.83% |
| OLMoE | 6 | -0.00742 | 19.74% |
| OLMoE | 8 | -0.00084 | 21.64% |
| Granite | 1 | +0.00227 | 9.21% |
| Granite | 2 | +0.00583 | 10.08% |
| Granite | 3 | +0.00493 | 10.66% |
| Granite | 4 | -0.00039 | 11.29% |
| Granite | 6 | +0.00322 | 12.57% |
| Granite | 8 | +0.01077 | 13.88% |

## Apple M4 codec timing

| Model | Leg | Messages | Encode GB/s | Decode GB/s | Break-even link GB/s |
|---|---|---:|---:|---:|---:|
| OLMoE | dispatch | 96 | 0.075 | 0.060 | 0.005 |
| OLMoE | dispatch | 1024 | 1.264 | 1.183 | 0.086 |
| OLMoE | combine | 96 | 0.349 | 0.262 | 0.022 |
| OLMoE | combine | 1024 | 1.395 | 1.050 | 0.087 |
| Granite | dispatch | 96 | 0.303 | 0.245 | 0.009 |
| Granite | dispatch | 1024 | 1.378 | 1.212 | 0.036 |
| Granite | combine | 96 | 0.109 | 0.253 | 0.010 |
| Granite | combine | 1024 | 1.393 | 1.035 | 0.078 |

[E] Rates use original packet bytes divided by median M4 command-buffer time over 11 trials after three warm-ups. Layer 5 real development packets are replayed in homogeneous buckets (single-expert dispatch, grouped combine). Timings include sender packing and compaction, receiver offset scanning, decoding and side-field copies. The CPU and Metal encoders emitted identical packed bytes, including padding. The GPU decoder restored each input packet exactly. Allocation, model computation, transport and multi-rank scheduling are outside this microbenchmark.

| Model | Messages per leg | Equal-count two-leg break-even (GB/s) |
|---|---:|---:|
| OLMoE | 96 | 0.008 |
| OLMoE | 1024 | 0.087 |
| Granite | 96 | 0.010 |
| Granite | 1024 | 0.058 |

[D] With serial encode, transfer and decode, break-even bandwidth equals bytes saved divided by encode plus decode time. Coding reduces modeled time below a positive threshold; a nonpositive value offers no bandwidth advantage in that workload. Traffic mix, kernel integration and overlap can change the threshold. No NVIDIA or network performance was measured.

## Interpretation and closeout

[F] Phase 8's published finalists saved 12.26% and 11.17% at +0.00721 and +0.00809 nat/token on their own OLMoE and Granite panels. Both missed their quality margins. The gray markers show those published contrasts on separate data. Phase 9's paired intervals use only its fresh panel.

[F] Each source excerpt contained 64 OLMoE tokens. Granite used its own tokenizer on the same excerpt. The article intervals characterize short WikiText excerpts under eight virtual owners. Deployment table setup, lower-level network framing and transport behavior require a separate systems measurement.

[H] Generalization to larger models, fine-tuning with compression and NVIDIA decode speed remain future work. This closes Rectification algorithm development.
