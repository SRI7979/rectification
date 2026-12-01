# When do fewer return bits reduce total communication?

[D] One remote token–expert-owner pair sends one dispatch and one return. The measured wire dimension is H=2,048 on OLMoE or 1,024 on Granite, divisible by 128. Each message has a 16-byte header. Dispatch also carries k selected expert IDs (one byte each) and their k BF16 gates (two bytes each). Local work bypasses the wire. The application counts in this study use these records without transport envelopes, interconnect padding, retransmits or collective scheduling. Any additional bytes in a deployed protocol change its threshold.

| Payload | Bytes for H coordinates, excluding headers and routes |
|---|---:|
| BF16 | 2H |
| Block FP8 E4M3 | H + 2H/128 |
| NVFP4-style E2M1 | H/2 + H/16 + 4 |
| MXFP4-style E2M1 | H/2 + H/32 |
| Signed INT4, group 32, FP16 scales | H/2 + 2H/32 |
| Fitted group-64 four-bit, FP16 slope and intercept | H/2 + 4H/64 |
| Rotated group-64 three-bit, FP16 slope and intercept | 3H/8 + 4H/64 |

[D] Let D=16+3k+P_dispatch, and R=16+P_return. A 10% reduction requires Σ(D_candidate+R_candidate) ≤ 0.9 Σ(D_primary+R_primary). The sums use the actual active groups and routing fields on each arm. Only on identical routes and the same dispatch does this simplify to an allowable average complete return size of 0.9 R_primary − 0.1 D. For joint FP8 this is 1,676.8−0.3 mean(k) bytes on OLMoE and 844.8−0.3 mean(k) on Granite. For a fitted four-bit return with FP8 dispatch as the reference, the respective limits are 841.6−0.3 mean(k) and 427.2−0.3 mean(k). An entropy-coded return includes its 16-byte header, 4-byte length, 4-byte terminal state, emitted bytes, alignment to 4 bytes and the applicable per-layer table setup charge. Fitted scale and intercept values travel alongside the entropy-coded indices.

[D] For the historically important BF16-dispatch comparison, retaining BF16 dispatch beats joint FP8 at equal routes only if the *entire* return record R < 16+4(H/128). That means less than 80 bytes on OLMoE or 48 bytes on Granite. These are strict break-even thresholds, with one BF16 FP8 scale per 128 elements per leg and the identical expert metadata. A speedup also depends on codec work, communication implementation, overlap and hardware. [Phase 7 derivation](../../phase7/mechanism/THEORY.md)

## Static predictor installation

[F] The online comparison assumes model-specific predictor constants are installed alongside the weights. OLMoE R1 uses one 64 × 2,048 BF16 expert-mean table at each of layers 0, 4 and 15 (zero-indexed). These total 786,432 tensor bytes or 786,672 bytes as three released safetensors files. Granite A1 has no predictor constants. Both finalists use zero bytes of persistent error-ledger state. The encoder, decoder and intermediate activations still require workspace.

[D] As a separate deployment convention, distributing one complete R1 tensor set to each of eight initially empty owners would transfer 6,291,456 payload bytes once, before file or transport headers. Amortized over the 96,768 OLMoE confirmation targets, that is about 65 additional bytes per target. The registered online estimates exclude this hypothetical installation. The entropy development gate separately charged the histogram and fixed step per directed link on each independent forward, as preregistered. [Frozen method](../design/methods/olmoe.json) · [Fit and packet accounting](../schedules/README.md)
