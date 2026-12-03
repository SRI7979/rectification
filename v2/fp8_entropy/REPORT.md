# Are joint FP8 MoE packets losslessly compressible?

[E] Best observed static-table savings vs the actual joint-FP8 wire: OLMoE 14.14% (group, **marginal**); Granite 10.87% (group, **marginal**). The decision rule is **drop below 10%, marginal from 10% to below 15%, promising at 15% or above**. Marginal results are future work; a promising result warrants a GPU decode-speed test.

[F] We replayed the 12 designated development articles on each pretrained model, one article per forward. Both legs used the Phase 8 FP8 codec and subsequent layers routed on its reconstructed outputs. The recorder intercepted the serialized records, including repeated sends to different owners. Per-leg byte and message counts matched the model instrumentation in every layer of every article. Static tables used the other 11 development articles for calibration in each fold. No confirmation articles were used.

| Model | Coding table | Dispatch bytes (saving) | Combine bytes (saving) | Both-leg saving |
|---|---|---:|---:|---:|
| OLMoE | Static by layer | 80,361,216 (+13.92%) | 79,981,696 (+14.15%) | +14.04% |
| OLMoE | Static by layer + group | 80,273,408 (+14.02%) | 79,881,984 (+14.26%) | +14.14% |
| OLMoE | Per-packet | 93,784,064 (-0.45%) | 91,783,040 (+1.49%) | +0.52% |
| Granite | Static by layer | 87,629,440 (+4.09%) | 78,680,704 (+13.54%) | +8.80% |
| Granite | Static by layer + group | 84,473,728 (+7.54%) | 78,065,536 (+14.21%) | +10.87% |
| Granite | Per-packet | 110,231,552 (-20.65%) | 102,238,720 (-12.35%) | -16.51% |

[E] OLMoE: 186,527,762 raw bytes across 44,450 dispatch/return pairs. Granite: 182,362,746 raw bytes across 86,174 dispatch/return pairs. Positive savings mean fewer bytes.

| Model | Leg | H(byte) | H(sign) | H(exponent) | H(mantissa) | H(byte given layer) | H(byte given layer, group) |
|---|---|---:|---:|---:|---:|---:|---:|
| OLMoE | dispatch | 6.651 | 1.000 | 2.705 | 2.983 | 6.646 | 6.620 |
| OLMoE | combine | 6.550 | 1.000 | 2.610 | 2.982 | 6.542 | 6.532 |
| Granite | dispatch | 6.760 | 1.000 | 2.808 | 2.983 | 6.752 | 6.678 |
| Granite | combine | 6.579 | 1.000 | 2.636 | 2.982 | 6.568 | 6.550 |

[D] Entropies are empirical bits per code, weighted by symbol counts. Sign, exponent and mantissa are separate marginal entropies of the 1/4/3 fields; their sum would discard field dependence. A channel group is a fixed contiguous set of 128 hidden coordinates. Detailed layer and group values are in each model’s summary JSON.

[F] The size model uses actual byte-rANS renormalization counts, a 4-byte terminal state and a 4-byte compressed-length field per packet. It retains every original 16-byte header, expert ID, BF16 gate and FP16 block scale verbatim, then rounds the complete coded packet up to 128 bytes. The denominator is the actual unpadded Phase 8 record. If the original records also had to be independently padded to 128 bytes, best static savings would be OLMoE 17.21%, Granite 18.13%. A fixed experiment-wide format selects the method; there are no adaptive packet mode tags. Transport-layer costs and timing are outside the estimate.

[D] Static results assume preinstalled 256-entry uint16 frequency tables, selected by layer, direction and optionally group index. For a cold eight-owner deployment, seven additional replicas per table give OLMoE layer: 114,688 bytes per table installation, +13.30% saving if reinstalled for every article; OLMoE group: 1,835,008 bytes per table installation, +2.33% saving if reinstalled for every article; Granite layer: 172,032 bytes per table installation, +7.67% saving if reinstalled for every article; Granite group: 1,376,256 bytes per table installation, +1.81% saving if reinstalled for every article. Per-packet tables instead charge a 32-byte presence bitmap and two bytes per present symbol on every packet. The frequency total is 4,096. Block scales are transmitted unchanged in every variant.

[F] The C++ sample decoder checked every recovered code, exact stream consumption and terminal state on the first packet of each layer/leg/record-width bucket in every article and mode. A separate Python framer and parser rebuilt complete original packets byte-for-byte in 2880 real packet/mode comparisons, covering both directions and every article and layer. It independently matched the native stream lengths. Bit identity preserves the inputs to the original dequantizer; quality preservation here is by construction, not a new perplexity measurement.

[D] Static encoding takes one table lookup, an integer quotient/remainder update and byte-renormalization per symbol. A production decoder can use a 4,096-entry inverse lookup, one multiply/add and renormalization per symbol. The reference decoder binary-searches the cumulative table. At the observed layer entropies, approximately 0.82–0.84 renormalization bytes per code are expected in long streams (entropy/8). The state dependency is serial within a packet; packets can run in parallel. Per-packet tables also require a histogram pass and normalization. [H] GPU throughput and whether reduced bytes repay these costs remain unmeasured.

Reproduce or resume on the study Mac with `./v2/fp8_entropy/run.sh`. Raw packet files are atomically published in `captures/MODEL/NN.npz`. Existing articles skip the forward; histogram and coded-size checkpoints resume separately under `results/`. The JSON summaries include raw byte counts, round-trip sample counts and per-layer/group entropies.
