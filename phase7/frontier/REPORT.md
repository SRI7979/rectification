# WP1 · Does compensation improve on joint FP8 at a lower total byte budget?

[E] The registered decision was **FAIL** at the 488-article look. Neither ordinary four-bit nor a compensated protocol established the required operating point on both architectures. [Frozen design](../design/PROTOCOL.md) · [Terminal decision and exact bounds](../design/looks/look00488.json)

[F] Each method used its actual routed trajectory. The sample unit was one article, with the original source retokenized for Granite. All configurations were frozen before collecting results. Each candidate had to pass its joint-FP8 quality and byte bounds. Compensated arms also had to beat the matched ordinary codec within the registered byte tolerance; three-bit compensation additionally had to beat ordinary four-bit while using fewer total bytes. A futility stop could retire an arm across both models. Early looks could never declare success. [Complete protocol and multiplicity](../design/PROTOCOL.md)

## All ten protocols on the same 64 articles

[E] The tables and plot below compare exactly the same first 64 independent articles, with one window per model and article. PPL is exp(total token NLL / targets). Accuracy, logit RMSE and changed route sets use teacher-forced positions. RMSE and changed routes reference grouped BF16. Both-leg columns sum actual variable-size dispatch and return buffers per scored target. Dotted lines in the figure connect the nondominated point estimates. Dashed guides are the 20% byte-reduction and 0.5% relative-perplexity targets. [Frontier plot](results/frontier.png) · [Bootstrap estimates](results/descriptive.json)

### OLMOE · 4,032 scored targets

| Protocol | PPL | NLL minus joint FP8 [nominal 95%] | Correct | Logit RMSE | Changed route sets | Dispatch + return KiB/target | Bytes/joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped BF16 | 19.006 | +0.0004 [-0.0036, +0.0044] | 45.01% | 0.000 | 0.00% | 629.73 | 1.961 |
| Joint FP8 | 18.998 | +0.0000 [+0.0000, +0.0000] | 44.92% | 0.155 | 9.55% | 321.06 | 1.000 |
| Ordinary 4-bit | 19.379 | +0.0199 [+0.0097, +0.0299] | 45.09% | 0.360 | 20.37% | 250.12 | 0.779 |
| Temporal 4-bit | 19.118 | +0.0063 [-0.0003, +0.0132] | 44.84% | 0.276 | 17.90% | 250.07 | 0.779 |
| Prediction 4-bit | 19.119 | +0.0064 [-0.0002, +0.0130] | 44.72% | 0.273 | 18.03% | 250.12 | 0.779 |
| Prediction + temporal 4-bit | 19.163 | +0.0086 [+0.0017, +0.0159] | 44.54% | 0.237 | 16.21% | 250.16 | 0.779 |
| Ordinary 3-bit | 20.185 | +0.0606 [+0.0412, +0.0790] | 43.97% | 0.571 | 30.98% | 230.51 | 0.718 |
| Temporal 3-bit | 19.369 | +0.0194 [+0.0071, +0.0317] | 44.82% | 0.416 | 26.72% | 230.49 | 0.718 |
| Prediction 3-bit | 19.373 | +0.0195 [+0.0062, +0.0336] | 44.37% | 0.452 | 27.83% | 230.48 | 0.718 |
| Prediction + temporal 3-bit | 19.127 | +0.0068 [-0.0030, +0.0161] | 44.25% | 0.373 | 24.60% | 230.56 | 0.718 |

[E] The observed frontier in order of increasing bytes was Prediction 3-bit, Temporal 3-bit, Prediction + temporal 3-bit, Temporal 4-bit, Joint FP8. Nominal uncertainty may change this ranking.

| Matched-rate contrast, ΔNLL [nominal paired 95%] | Three bits | Four bits |
|---|---:|---:|
| Prediction alone − ordinary | -0.0411 [-0.0602, -0.0208] | -0.0135 [-0.0249, -0.0022] |
| Temporal alone − ordinary | -0.0413 [-0.0564, -0.0264] | -0.0136 [-0.0229, -0.0041] |
| Adding prediction to temporal | -0.0126 [-0.0245, -0.0009] | +0.0023 [-0.0057, +0.0104] |
| Adding temporal to prediction | -0.0128 [-0.0242, -0.0018] | +0.0023 [-0.0057, +0.0107] |
| Both − ordinary | -0.0538 [-0.0719, -0.0353] | -0.0112 [-0.0230, +0.0006] |
| Interaction, both − prediction − temporal + ordinary | +0.0285 [+0.0099, +0.0463] | +0.0158 [+0.0044, +0.0272] |

### Granite · 4,933 scored targets

| Protocol | PPL | NLL minus joint FP8 [nominal 95%] | Correct | Logit RMSE | Changed route sets | Dispatch + return KiB/target | Bytes/joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped BF16 | 16.177 | -0.0027 [-0.0068, +0.0014] | 46.81% | 0.000 | 0.00% | 488.96 | 1.953 |
| Joint FP8 | 16.220 | +0.0000 [+0.0000, +0.0000] | 46.75% | 0.197 | 9.37% | 250.42 | 1.000 |
| Ordinary 4-bit | 16.891 | +0.0405 [+0.0294, +0.0519] | 46.26% | 0.500 | 20.23% | 195.55 | 0.781 |
| Temporal 4-bit | 16.577 | +0.0217 [+0.0136, +0.0303] | 46.40% | 0.431 | 20.99% | 195.56 | 0.781 |
| Prediction 4-bit | 16.445 | +0.0138 [+0.0053, +0.0224] | 46.22% | 0.356 | 18.28% | 195.53 | 0.781 |
| Prediction + temporal 4-bit | 16.353 | +0.0081 [+0.0004, +0.0160] | 46.10% | 0.344 | 19.80% | 195.51 | 0.781 |
| Ordinary 3-bit | 17.295 | +0.0641 [+0.0482, +0.0813] | 45.77% | 0.705 | 32.12% | 180.44 | 0.721 |
| Temporal 3-bit | 17.180 | +0.0575 [+0.0423, +0.0733] | 45.71% | 0.649 | 34.62% | 180.41 | 0.720 |
| Prediction 3-bit | 17.110 | +0.0534 [+0.0403, +0.0671] | 45.96% | 0.606 | 29.78% | 180.38 | 0.720 |
| Prediction + temporal 3-bit | 16.972 | +0.0453 [+0.0296, +0.0617] | 45.73% | 0.603 | 32.85% | 180.38 | 0.720 |

[E] The observed frontier in order of increasing bytes was Prediction + temporal 3-bit, Prediction + temporal 4-bit, Joint FP8, Grouped BF16. Nominal uncertainty may change this ranking.

| Matched-rate contrast, ΔNLL [nominal paired 95%] | Three bits | Four bits |
|---|---:|---:|
| Prediction alone − ordinary | -0.0107 [-0.0304, +0.0084] | -0.0268 [-0.0381, -0.0159] |
| Temporal alone − ordinary | -0.0067 [-0.0250, +0.0111] | -0.0188 [-0.0312, -0.0059] |
| Adding prediction to temporal | -0.0121 [-0.0313, +0.0079] | -0.0136 [-0.0244, -0.0025] |
| Adding temporal to prediction | -0.0081 [-0.0249, +0.0095] | -0.0056 [-0.0152, +0.0043] |
| Both − ordinary | -0.0188 [-0.0389, +0.0021] | -0.0324 [-0.0451, -0.0197] |
| Interaction, both − prediction − temporal + ordinary | -0.0014 [-0.0261, +0.0232] | +0.0132 [-0.0010, +0.0279] |

## Registered endpoints on their actual samples

[F] N is the article count for each endpoint, which may differ after prospective futility stops. Positive excess NLL favors joint FP8. The formal test requires the upper bound below ln(1.005). The table gives the fixed-N upper t bound at planned decision size. At an interim futility stop it instead gives the multiplicity-adjusted lower t bound, explicitly marked L. Companion-model retirement carries no independent negative test. The decision JSON retains the bootstrap sensitivity check, every ordinary-comparison endpoint and the sequence of completed batch hashes.

| Model | Protocol | Actual / planned N | State | ΔNLL vs joint | Directional bound | Bytes/joint | Deciding endpoints |
|---|---|---:|---|---:|---:|---:|---|
| olmoe | Ordinary 4-bit | 64 / 488 | stopped_other_model | +0.01987 | L -0.00198 | 0.779 | — |
| olmoe | Temporal 4-bit | 128 / 488 | stopped_other_model | +0.01146 | L +0.00108 | 0.779 | — |
| olmoe | Prediction 4-bit | 488 / 488 | failed | +0.00652 | U +0.00988 | 0.779 | excess_nll |
| olmoe | Prediction + temporal 4-bit | 488 / 488 | failed | +0.00461 | U +0.00782 | 0.779 | excess_nll |
| olmoe | Ordinary 3-bit | 64 / 2,352 | futile | +0.06061 | L +0.02015 | 0.718 | excess_nll |
| olmoe | Temporal 3-bit | 64 / 2,352 | stopped_other_model | +0.01935 | L -0.00676 | 0.718 | — |
| olmoe | Prediction 3-bit | 64 / 2,352 | stopped_other_model | +0.01955 | L -0.00953 | 0.718 | — |
| olmoe | Prediction + temporal 3-bit | 64 / 2,352 | stopped_other_model | +0.00678 | L -0.01394 | 0.718 | — |
| granite | Ordinary 4-bit | 64 / 2,360 | futile | +0.04053 | L +0.01637 | 0.781 | excess_nll |
| granite | Temporal 4-bit | 128 / 2,360 | futile | +0.02530 | L +0.01118 | 0.781 | excess_nll |
| granite | Prediction 4-bit | 488 / 2,360 | stopped_other_model | +0.00368 | L -0.00370 | 0.781 | — |
| granite | Prediction + temporal 4-bit | 488 / 2,360 | stopped_other_model | +0.00666 | L -0.00026 | 0.781 | — |
| granite | Ordinary 3-bit | 64 / 5,928 | futile | +0.06413 | L +0.02833 | 0.721 | excess_nll |
| granite | Temporal 3-bit | 64 / 5,928 | futile | +0.05745 | L +0.02438 | 0.720 | excess_nll |
| granite | Prediction 3-bit | 64 / 5,928 | futile | +0.05338 | L +0.02460 | 0.720 | excess_nll |
| granite | Prediction + temporal 3-bit | 64 / 5,928 | futile | +0.04531 | L +0.01089 | 0.720 | excess_nll |

## Persistent memory

[D] A q8 history allocates B × L padded token positions, seven non-home sender slots per position, d signed bytes per slot, and d/64 two-byte scales per slot. Capacity is 7BL(d + 2d/64) bytes for either temporal arm. Ordinary and stateless prediction allocate zero history bytes. The table gives the largest completed single-arm allocation for each model. Batch width rounds the longest article token count up to a multiple of eight, matching the scoring entry point. Grouped inputs are padded solely for batch execution, and the wire metrics exclude masked positions. The archive checks the formula against Store.nbytes on a three-position fixture and sums actual BF16 predictor tensor extents across layers.

| Model | q8 B per padded position | Largest padded positions in any temporal-arm batch | Peak persistent q8 per such arm | Static BF16 shared32 parameters per endpoint replica |
|---|---:|---:|---:|---:|
| olmoe | 14,784 | 512 | 7,569,408 B | 10,485,760 B |
| granite | 7,392 | 896 | 6,623,232 B | 6,291,456 B |

[F] The per-replica parameter payload includes the shared input/output factors, expert matrices and biases. Nonpredictive arms need zero predictor parameters. Each concurrently evaluated compensation arm has its own state; the emulation can share static immutable parameters locally. Independent replicated endpoints would each store the predictor. Scratch for projection, FP8 conversion, grouping, peer packets, logits and model weights is outside these persistent figures. Total process RSS and deployment GPU memory were outside the WP1 measurement. [Memory audit for every arm](results/descriptive.json)

[E] The audit verified 5,648 model–arm–article observations and reconstructed the dispatch and return costs, identifiers, valid positions and layer counts from each completed record. The plotted intervals are descriptive and pointwise. Two-model conclusions are restricted to this corpus, placement, predictor, quantizer and frozen acceptance rule. Physical link latency and deployment throughput require their own experiment. [Scorer, formats and reproduction](README.md)
