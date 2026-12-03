# Every Bit Counts

## Two-leg expert-parallel communication on pretrained mixture-of-experts models

## The earlier confirmatory result

[E] Phase 7 reported that on 488 fresh OLMoE articles, FP8 dispatch plus predictive four-bit return with feedback saved 22.1% total bytes at +0.00461 nat/token excess loss against joint FP8. The t and bootstrap upper limits were +0.00782 and +0.00778, above the +0.00499 margin. The matched ordinary comparison favored prediction plus feedback by 0.01939 nat/token. Feedback added no measurable benefit over stateless prediction at four bits. These are the published Phase 7 values. [Sealed prior report](../../phase7/REPORT.md)

## The final prospective experiment

[F] Phase 8 retained both pretrained architectures, eight virtual owners and dynamic routing throughout every perturbed forward. The search compared real floating four-bit joint controls, lossless entropy coding, fixed-step entropy coding, static layer schedules and selective prediction. The decision rule elected the lowest development loss among realized policies saving at least 10% of full packet bytes. It allowed ordinary policies to win. Joint FP8 remained the primary on both architectures. No Phase 7 article or unused reserved Phase 7 article was eligible for the fresh confirmation panels. [Registration](../../phase8/design/PROTOCOL.md) · [Selection](../../phase8/design/confirm-lock.json)

**[E] Both finalists saved at least 10% of total bytes versus joint FP8. Neither met the preregistered quality margin. The strong-success criteria were missed.** The frozen OLMoE schedule used route-weighted expert means on three layers. Granite selected an ordinary mixed-precision schedule. Both finalist codecs took longer than joint FP8 in the preregistered Apple M4 device test. All quality tests used actual downstream routing on pretrained models. [Fresh paired estimates](../../phase8/results/confirm.json) · [Frozen comparison](../../phase8/design/confirm-lock.json)

| Model / finalist | Fresh articles · targets | Excess NLL vs FP8 | Upper t · bootstrap | Total bytes saved (paired 95% interval) | Quality · bytes |
|---|---:|---:|---:|---:|---|
| OLMoE / R1 | 1,536 · 96,768 | +0.00721 | +0.00929 · +0.00926 | 12.26% (12.25, 12.27%) | fail · pass |
| Granite / A1 | 2,048 · 159,157 | +0.00809 | +0.00980 · +0.00981 | 11.17% (11.16, 11.17%) | fail · pass |

[D] Lower loss is better. Both upper limits must be below ln(1.005) = 0.00498754 nat/token. The byte endpoint tests whether the upper limits on finalist bytes minus 0.90 times primary bytes per target are at most zero. Each architecture had one finalist. The unit of resampling was a whole article. The nominal 95% intervals describe effect size. The confirmatory one-sided limits use α=0.00625. [All endpoints, accuracy, logit and routing metrics](../../phase8/paper/CONFIRM_TABLES.md)

- **OLMoE.** [E] Finalist minus matched ordinary loss was -0.00281 nat/token (paired 95% interval -0.00459 to -0.00106). The superiority upper bounds were -0.00056 and -0.00056. The matched-cost gate recorded pass. The matched comparison supports a quality benefit from the route-only predictor on this panel.

- **Granite.** [E] Finalist minus matched ordinary loss was +0.00000 nat/token (paired 95% interval +0.00000 to +0.00000). The superiority upper bounds were +0.00000 and +0.00000. The matched-cost gate recorded pass. The winner and its control are the same frozen policy.

[F] Claim labels mark facts [F], derivations [D], empirical results [E] and hypotheses [H]. [H] The preregistered claim was noninferior loss with at least 10% fewer bytes on both architectures.

## Final Phase 9 experiment on coded joint FP8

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

## What development selected

- [E] None of the joint NVFP4-style, MXFP4-style and INT4 baselines fell within the development point margin of joint FP8. The closest was NVFP4-style on both models, at +0.02235 and +0.05602 nat/token, respectively. All eight step-1 controls have complete packet and native timing measurements. [Baseline table](../../phase8/codec/BASELINES.md)
- [E] Fitted-index rANS saved 1.27% on OLMoE and 0.70% on Granite. Replacing fitted scales with fixed layer steps saved 14.80% and 15.58% of end-to-end development bytes against the uncoded four-bit predictor, including tables. The fixed-step losses rose to 4.1980 and 3.7980, respectively, and the encoded path was slower. The entropy treatment failed. [Emitted lengths, empirical entropies, and controls](../../phase8/schedules/README.md) · [Native E2 test](../../phase8/metal/entropy_gate.json)
- [E] Selective shared-rank prediction removed 75.4% and 91.6% of the matrix MACs in the same-format S2 test. It retained 41.4% and 82.9% of the full predictor’s development loss gain over ordinary. These ratios use only 12 articles per model. Local distortion guided the fixed schedules. Full-model development NLL selected each finalist. [Development records](../../phase8/schedules/results)
- [F] OLMoE R1 has 11 FP8/FP8 layers, one FP8/fitted-four layer and four NVFP4-style/fitted-four layers. Three of the latter predict from gate-weighted calibrated expert means. Granite A1 uses FP8 dispatch in all 24 layers, fitted four-bit ordinary return in 12 and FP8 return in 12. Neither finalist stores an interlayer error ledger. [OLMoE selection](../../phase8/design/selection/olmoe.json) · [Granite selection](../../phase8/design/selection/granite.json)

## Measured M4 latency

[E] Layer-traffic-weighted median device time in microseconds per 1,024 remote message pairs follows. Matched rounds compare both complete legs on identical replay routes.

| Model | Primary | Finalist | Matched ordinary | Paired difference · upper 95% |
|---|---:|---:|---:|---:|
| OLMoE | 1,155.4 | 1,513.3 | 1,274.6 | +359.8 · +361.5 |
| Granite | 615.6 | 681.5 | 681.5 | +64.7 · +65.9 |

[F] The timing includes packed code, scales, both prediction endpoints when active, reconstruction and combine. Host-synchronized timing, 8/96-message results, numerical parity and raw trials are archived. The route-only implementation reconstructed a retained dispatch view even though its algebra needs only expert IDs and gates. This is a measured implementation cost. No physical interconnect was involved. [Raw M4 timings](../../phase8/metal/results/final) · [Protocol](../../phase8/metal/PROTOCOL.md)

## Robustness after confirmation

| Model | Additional panel | Articles · targets | ΔNLL vs primary | ΔNLL vs ordinary | Bytes saved vs primary |
|---|---|---:|---:|---:|---:|
| OLMoE | WikiText, 512 | 4 · 2,044 | +0.00388 | -0.00346 | 12.21% |
| OLMoE | WikiText, 2,048 | 2 · 4,094 | +0.00486 | +0.00183 | 12.19% |
| OLMoE | CPython source | 12 · 1,524 | +0.00471 | +0.00487 | 12.54% |
| Granite | WikiText, 512 | 4 · 2,044 | +0.01139 | +0.00000 | 11.16% |
| Granite | WikiText, 2,048 | 2 · 4,094 | +0.00390 | +0.00000 | 11.14% |
| Granite | CPython source | 12 · 1,364 | +0.01065 | +0.00000 | 11.30% |

[E] Four and two articles at each context length provide descriptive sensitivity checks. The 12 Python source files evaluate teacher-forced source likelihood. Granite retokenizes the same source excerpts, which can produce different token counts. These panels have no confirmatory margin. [Detailed intervals and secondary metrics](../../phase8/paper/ROBUST_TABLES.md)

## Decisions and release

- [F] V1.5 development ends here. The two-leg byte threshold, implementation, native latency and complete fresh outcomes are available for external checking. [Exact threshold](../../phase8/paper/BYTE_THRESHOLD.md) · [Pareto plot](../../phase8/paper/figures/pareto.png) · [Paired quality effects](../../phase8/paper/figures/paired_confirmation.png)
- [E] The release supports a reproducible quality-and-mechanism study, including its negative results. A local Apple GPU codec latency, a CPU quality simulation and vLLM fake quantization each answer a different question. Physical NVIDIA performance and DeepSeek-V2-Lite were deferred. The vLLM release includes an upstream Model Optimizer hook control and an opt-in backend-specific grouped finalist adapter. Both passed local contract and CPU tests. GPU execution remains unverified. [Public evaluation](../../phase8/open/vllm/README.md) · [Hardware handoff](../../phase8/open/DEFERRED.md)
- [F] The candidate budget was eight IDs per architecture, the two models used untouched title panels, and no earlier confirmatory test was reopened. The release was assembled locally for distribution. [One-command reproduction](../../phase8/REPRODUCE.md) · [Technical audit](../../phase8/paper/AUDIT_GUIDE.md) · [AI assistance and verification](../../phase8/paper/AI_USE.md) · [Novelty review](../../phase8/paper/NOVELTY.md)
