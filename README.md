# Every Bit Counts

Low-bit compression of Mixture-of-Experts (MoE) expert-parallel communication: a preregistered study of error feedback and shared prediction.

**Main finding:** On OLMoE-1B-7B and Granite MoE, FP8 on both dispatch and combine was a hard baseline to beat. With BF16 dispatch, the four-bit return codec combining shared prediction and error feedback removed roughly 80% of ordinary four-bit quantization’s excess perplexity at the same return packet size. It passed the preregistered 2% near-BF16 perplexity test on both models. Across the tested approaches, none established joint-FP8 quality within the preregistered margin while saving at least 10% of total bytes on both models. [Near-BF16 test](phase6/quality/REPORT.md) · [Joint-FP8 test](phase8/REPORT.md)

## Key results

| Setting (BF16 dispatch) | OLMoE perplexity | Granite perplexity |
|---|---:|---:|
| Native BF16 | 20.869 | 16.472 |
| Ordinary 4-bit return | 21.086 (+1.04%) | 16.922 (+2.73%) |
| Predictive 4-bit return with feedback | 20.906 (+0.18%) | 16.575 (+0.63%) |

Percentages are calculated from the displayed Phase 6 perplexities as `100 × (codec / native BF16 − 1)`, rounded to two decimals. [Quality report](phase6/quality/REPORT.md)

### Phase 9 · total bytes versus joint FP8

The lossless arm reproduced every logit on all 416 fresh OLMoE articles and all 368 fresh Granite articles. The hybrid used four-bit returns on selected layers. Brackets give paired 97.5% intervals. Total bytes include dispatch and combine.

| Model | Arm | Total bytes saved | Excess loss (nat/token) | Registered outcome |
|---|---|---:|---:|---|
| OLMoE | Lossless | 14.14% [14.13, 14.15] | 0 (bit-identical) | Passed |
| OLMoE | Hybrid | 21.63% [21.61, 21.64] | +0.00250 [-0.00008, +0.00508] | Missed quality margin |
| Granite | Lossless | 8.61% [8.60, 8.63] | 0 (bit-identical) | Missed byte target |
| Granite | Hybrid | 11.32% [11.31, 11.34] | +0.00267 [-0.00012, +0.00546] | Missed both endpoints |

Lossless coding required a savings lower bound of at least 10%. The hybrid required at least 15% savings and an excess-loss upper bound below 0.004988 nat/token. OLMoE passed the lossless test. Both cross-model success criteria were missed. [Phase 9 report](v2/phase9/REPORT.md)

![Fresh-panel quality versus total bytes on OLMoE and Granite](v2/phase9/pareto.png)

## Phases

| Study | What it tested | Outcome |
|---|---|---|
| [Synthetic pilot](archive/pilot/README.md) | Error feedback on repeated synthetic sends | Outstanding residuals accounted for accumulated communication error. The nonlinear example showed the limit of that identity for model outputs. |
| [Pretrained OLMoE pilot](olmoe/FINDINGS.md) | Per-token, per-sender feedback under live routing | Feedback improved perplexity in most matched comparisons and reduced logit error in all of them. |
| [Rectification v1](rectification_v1/FINDINGS.md) | Feedback strength and ledger storage on fresh WikiText | Two-bit feedback improved quality at similar return traffic. The four-bit test was inconclusive. |
| [Phase 3](phase3/REPORT.md) | Fitted two-bit feedback on LAMBADA | Feedback beat ordinary quantization. The comparison with compact Echo remained unresolved. |
| [Phase 4](phase4/REPORT.md) | Shared prediction and the role of error history | Shared prediction improved quality at fixed return size on both models. |
| [Phase 5](phase5/REPORT.md) | Predictive codec quality and execution cost | Prediction beat ordinary two-bit returns on both models. Grouped BF16 was faster in the M4 codec and Granite CPU loopback tests. |
| [Phase 6](phase6/REPORT.md) | Predictive returns against native BF16 | Four-bit prediction met the near-BF16 quality target on both models. The selected three-bit predictors missed it. |
| [Phase 7](phase7/REPORT.md) | Prediction and feedback against joint FP8 | Prediction beat ordinary four-bit returns at matched cost. The OLMoE finalist missed the joint-FP8 quality margin. |
| [Phase 8](phase8/REPORT.md) | Joint four-bit formats and layer-wise schedules | Both finalists cleared the byte target and missed the quality margin against joint FP8. |
| [Exploratory FP8 entropy study](v2/fp8_entropy/REPORT.md) | Lossless coding of real dispatch and combine packets | Shared tables saved bytes on both development panels. Transmitting per-packet tables consumed most of the savings. |
| [Phase 9](v2/phase9/REPORT.md) | Frozen lossless and hybrid codecs against joint FP8 | Only lossless OLMoE met its registered endpoint. |

## Measurement scope

- Quality results use real pretrained models with simulated multi-GPU communication. Each model layer routes the perturbed outputs from the preceding layer.
- Codec latency was measured on an Apple M4 GPU. Physical multi-GPU speedup remains unmeasured.
- The reports cover the joint-FP8 comparison, codec overhead and sensitivity to disagreement between the sender and receiver predictors.

## Links

- [Paper (PDF) — Every Bit Counts](paper/Every_Bit_Counts.pdf) · [Markdown source](v2/phase9/Every_Bit_Counts.md)
- [Phase 9 reproduction and seal verification](v2/phase9/README.md)
- [Phase 8 one-command reproduction](phase8/REPRODUCE.md). From this GitHub checkout, first run `git clone phase8/release/rectification-v15.bundle ../rectification-v15-release`, then run the reproduction command inside that release checkout.
- [Technical audit guide](phase8/paper/AUDIT_GUIDE.md)
- [AI assistance and verification](phase8/paper/AI_USE.md)
- [Novelty review](phase8/paper/NOVELTY.md)
- [Synthetic pilot instructions](archive/pilot/README.md) · [Script](archive/pilot/errorledger.py) · [Saved results](archive/pilot/results.csv) · [Run log](archive/pilot/run.log)

## Author

Sri Challa. Independent research. Implementation was AI-assisted. [AI assistance and verification](phase8/paper/AI_USE.md)


## Cite

```bibtex
@misc{challa2026everybitcounts,
  author = {Sri Challa},
  year = {2026},
  title = {Every Bit Counts: Causal Rectification for Efficient Low-Bit Communication in Large Language Models}
}
```
