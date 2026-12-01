# Every Bit Counts

Low-bit compression of Mixture-of-Experts (MoE) expert-parallel communication: a preregistered study of error feedback and shared prediction.

**Main finding:** On OLMoE-1B-7B and Granite MoE, FP8 on both dispatch and combine was a hard baseline to beat. With BF16 dispatch, the four-bit return codec combining shared prediction and error feedback removed roughly 80% of ordinary four-bit quantization’s excess perplexity at the same return packet size. It passed the preregistered 2% near-BF16 perplexity test on both models. Across the tested approaches, none established joint-FP8 quality within the preregistered margin while saving at least 10% of total bytes on both models. [Near-BF16 test](phase6/quality/REPORT.md) · [Joint-FP8 test](phase8/REPORT.md)

## Key results

| Setting (BF16 dispatch) | OLMoE perplexity | Granite perplexity |
|---|---:|---:|
| Native BF16 | 20.869 | 16.472 |
| Ordinary 4-bit return | 21.086 (+1.04%) | 16.922 (+2.73%) |
| Predictive 4-bit return with feedback | 20.906 (+0.18%) | 16.575 (+0.63%) |

Percentages are relative to native BF16 within each model on the Phase 6 evaluation. The figure below shows the separate Phase 8 comparison against joint FP8. Its frozen finalists saved 12.26% of total bytes on OLMoE and 11.17% on Granite. Both exceeded the permitted loss increase. [Phase 8 paired results](phase8/paper/CONFIRM_TABLES.md)

![Quality versus total dispatch and combine bytes on OLMoE and Granite](phase8/paper/figures/pareto.png)

## Measurement scope

- Quality results use real pretrained models with simulated multi-GPU communication. Each model layer routes the perturbed outputs from the preceding layer.
- Codec latency was measured on an Apple M4 GPU. Physical multi-GPU speedup remains unmeasured.
- The reports cover the joint-FP8 comparison, codec overhead and sensitivity to disagreement between the sender and receiver predictors.

## Links

- [Paper — Every Bit Counts](phase8/paper/Every_Bit_Counts.md)
- [One-command reproduction](phase8/REPRODUCE.md). From this GitHub checkout, first run `git clone phase8/release/rectification-v15.bundle ../rectification-v15-release`, then run the reproduction command inside that release checkout.
- [Technical audit guide](phase8/paper/AUDIT_GUIDE.md)
- [AI assistance and verification](phase8/paper/AI_USE.md)
- [Novelty review](phase8/paper/NOVELTY.md)
- [Original synthetic pilot README](https://github.com/SRI7979/rectification/blob/52f7ffd/README.md)

## Author

Sri Challa. Independent research. Implementation was AI-assisted. [AI assistance and verification](phase8/paper/AI_USE.md)
