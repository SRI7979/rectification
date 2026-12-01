# Every Bit Counts

**Causal Rectification improved two-bit language-model quality on untouched WikiText at essentially the same simulated return traffic as ordinary quantization. The prespecified four-bit test was inconclusive.** The clearest four-bit engineering result was state compression: a 28.88 MiB INT8 residual store met the prespecified loss margin against the same configuration using 128 MiB of FP32 state.

The freeze used only 12 WikiText-2 validation windows. Final WikiText evaluation used two nonoverlapping 128-token windows from each of 32 test articles, excluding every article touched by the original pilot. An independent token-offset audit found 15 distinct pilot articles and zero shared articles with the 32 new ones. The two windows within each article were resampled together. The 8,128 scored targets are four times the pilot's 2,032. All arms used the same pretrained checkpoint, contiguous eight-rank placement and input IDs. Subsequent routing used the model's actual perturbed hidden states. [Protocol](protocol.md) · [Frozen settings and development hashes](results/freeze.json) · [Input manifest](results/wiki_inputs.json) · [Article isolation audit](results/article_audit.json)

## Held-out WikiText

RMSE and changed top-eight expert sets use native BF16 as their reference. Return KiB/target includes actual counts of remote groups, packed values, scales and a 16-byte message header. Ledger MiB is peak persistent state for the same batch of 2,048 input positions.

| Bits | Method | Perplexity | Next-token accuracy | Logit RMSE | Changed sets | Return KiB/target | Ledger MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| BF16 | Native model | 14.208 | 48.60% | 0 | 0% | — | 0 |
| BF16 | Grouped return | 14.195 | 48.81% | 0.098 | 5.04% | 311.60 | 0 |
| 4 | Ordinary, matched codec | 14.410 | 48.44% | 0.344 | 19.4% | 88.49 | 0 |
| 4 | Ordinary, development winner | 14.347 | 48.35% | 0.292 | 17.1% | 98.22 | 0 |
| 4 | Pilot ordinary | 14.349 | 48.43% | 0.346 | 19.6% | 98.19 | 0 |
| 4 | Pilot rectification | 14.253 | 48.56% | 0.275 | 17.5% | 98.24 | 128 |
| 4 | Echo adaptation | 14.348 | 48.35% | 0.277 | 17.4% | 88.51 | 256 |
| 4 | **Optimized Causal Rectification** | **14.317** | **48.55%** | **0.275** | **17.6%** | **88.52** | **28.88** |
| 2 | Ordinary, matched and development winner | 17.252 | 45.88% | 0.996 | 50.2% | 59.42 | 0 |
| 2 | Pilot ordinary | 24.899 | 40.62% | 1.426 | 67.2% | 59.43 | 0 |
| 2 | Pilot rectification | 20.175 | 42.99% | 1.252 | 64.2% | 59.40 | 128 |
| 2 | Echo adaptation | 15.959 | 46.48% | 0.830 | 46.2% | 59.43 | 256 |
| 2 | **Optimized Causal Rectification** | **15.791** | **46.79%** | **0.806** | **45.3%** | **59.43** | **56** |

**Four bits, primary.** Optimized minus matched ordinary NLL was **−0.00651 nats/token**, with a 95% paired article-bootstrap interval of **[−0.01314, +0.00032]**. The point estimate favors rectification. Against the best screened ordinary format, the difference was −0.00210 [−0.00928, +0.00511], with about 9.9% fewer realized return bytes. Against the Echo adaptation it was −0.00219 [−0.00694, +0.00291]. A consistent loss advantage over either competitor remains uncertain. The immutable pilot's rectified configuration produced slightly lower perplexity on these articles while using more bytes and more state.

**Two bits, secondary.** Optimized minus matched ordinary NLL was **−0.08850 [−0.11022, −0.06819]**, and accuracy increased by 0.91 percentage points. Both used the same 784-byte packet. Routing differences changed total traffic by about 9 bytes per target. The optimized configuration also improved on pilot rectification by −0.24504 [−0.27640, −0.21376] nats/token. Part of this gain came from the stronger affine codec: ordinary affine already scored 17.252 versus 24.899 for pilot ordinary. The matched comparison measures the additional gain from feedback. The Echo adaptation was competitive, with optimized minus Echo at −0.01060 [−0.02674, +0.00395]. Two-bit quality remains below native BF16.

The original pilot's four-bit, eight-rank perplexities were 13.497 ordinary and 13.265 rectified on different windows. Its two-bit figures were 23.924 and 19.575. The “pilot” rows above rerun those algorithms on the new inputs and use the new study's FP64 scorer and header accounting for fair comparison. [Original results](../olmoe/FINDINGS.md) · [Independent audit](AUDIT.md)

## What the optimization changed

At four bits, validation selected gain 1, symmetric groups of 32, FP16 scales and INT8 residuals with an FP16 scale per 64 state channels. At two bits it selected gain .75, affine groups of 32 with two FP16 parameters, and compact BF16 residuals. The four-bit packet shrank from 1,296 to 1,168 bytes relative to the pilot under common framing. The two-bit packet stayed at 784 bytes. Local sends are omitted in every case. The Echo adaptation used two FP32 averages for each token–sender pair and independently selected its gain and codec on validation. [Gain, group-size, storage and Echo ablations](DEVELOPMENT.md)

**Storage noninferiority.** Against otherwise identical FP32 state, the four-bit INT8 store had held-out ΔNLL +0.00290 [−0.00149, +0.00724]. The two-bit BF16 store had ΔNLL −0.00758 [−0.01899, +0.00433]. Both upper endpoints were below the prespecified 0.02-nat degradation margin. Persistent memory fell **77.4% and 56.25%**, respectively, relative to dense pilot FP32. This supports the storage change for this sample and margin. It does not establish identical logits or task accuracy. Sparse BF16 offered no end-of-forward saving on validation because every eligible pair was eventually visited. Two-bit INT8 storage failed the development margin and was dropped.

Across the four WikiText forwards, the optimized four-bit arm accounted for **736,775,568 return bytes**: 645,940,224 code bytes, 80,742,528 scale bytes and 10,092,816 header bytes. The two-bit arm accounted for **494,602,080 bytes**, including 161,502,720 affine-parameter bytes and 10,093,920 header bytes. The timed store reads and updates took 4.27 s of 274.27 s of four-bit forward execution and 2.62 s of 271.72 s at two bits. Matched ordinary forwards took 267.15 s and 267.18 s. These are single-machine implementation timings without a distributed transport.

**One bit, exploratory.** Mean-magnitude sign coding was evaluated only on development. Perplexity fell from 703.91 to 149.91 with feedback, while native BF16 scored 17.42 on the same development text. No one-bit setting advanced to final evaluation. [One-bit measurements](DEVELOPMENT.md)

## Transfer to other benchmarks

Only the frozen four-bit families advanced to the additional benchmarks. The comparisons below use the codec-matched ordinary arm. Exact-word and answer-choice accuracy are item-level metrics; passage perplexity scores all valid next-token targets.

| Sample | Native BF16 | Ordinary | Causal Rectification | Paired accuracy difference [95% interval] |
|---|---:|---:|---:|---:|
| LAMBADA English, exact last word | 35/48 | 33/48 | 34/48 | +2.08 pp [0.00, +6.25] |
| ARC-Easy, zero-shot answer letter | 73/96 | 73/96 | 73/96 | 0.00 pp [−4.17, +4.17] |

On 3,755 LAMBADA passage targets, perplexity fell from **15.933 to 15.757**. Paired ΔNLL was −0.01107 [−0.01863, −0.00332]. This secondary sample supports improved passage prediction. The final-word NLL difference was −0.00837 [−0.04924, +0.03283], and the exact-word accuracy difference amounted to one passage.

On ARC-Easy, ordinary and rectified models both answered **73 of 96** questions correctly. Answer-choice NLL moved from 0.6562 to 0.6283, with a paired difference of −0.02789 [−0.06442, +0.00590]. There is no demonstrated reasoning-accuracy gain on these questions. Prompt perplexity describes the science-question text and answer options. The reported answer scores use only the valid next-token letters. [All benchmark arms, costs and intervals](results/TABLES.md)

## Routing, outstanding error and depth

At four bits, the mean fraction of remote sends revisiting a token–sender pair was 0% at layer 0, 96.1% at layer 3, 99.98% at layer 7 and 100% at layer 15 on the frozen WikiText run. RMS outstanding **stored** residual per visited pair/channel at those layers was 0.000133, 0.000226, 0.000346 and 0.004956. At two bits, the corresponding final RMS was 0.015693. Activations have different scales across layers, so raw RMS is not a depth-normalized error measure. The final-layer window-level Spearman correlation between outstanding RMS and the final NLL benefit was −0.12 at four bits and +0.14 at two bits. Neither provides a general predictor.

In the four-bit development intervention, stopping low-bit communication after 4, 8 or 16 layers gave rectified-minus-ordinary final NLL differences of −0.00453, −0.00831 and −0.00228. The remaining layers used grouped BF16. At 32 virtual ranks the revisit fraction fell from about 91% to 74%, yet the observed full-depth benefit on that development sample increased. Placement changes message composition as well as revisit frequency. These probes support a mechanism for reusing residuals and demonstrate variation in downstream sensitivity. They supply no bound on end-to-end model error. [Per-window development measurements](results/dev)

## Evidence and remaining uncertainty

- **Supported within the frozen evaluation.** Two-bit feedback reduced next-token loss versus the strongest screened ordinary codec on the new WikiText articles. Both compact residual stores passed the declared loss margin, and their byte savings follow from the actual allocated tensors.
- **Exploratory.** Four-bit passage loss improved on the LAMBADA sample. The prefix, placement and one-bit experiments explain why some configurations were retained or rejected, but they were run on development text.
- **Unresolved.** The primary four-bit WikiText interval crosses zero. The data establish neither a general quality advantage over the dual-EMA Echo adaptation nor improved reasoning accuracy. Longer contexts, other checkpoints and physical distributed return traffic were outside this evaluation.

![Paired WikiText contrasts for the frozen arms](results/heldout_contrasts.png)

## Scope

The OLMoE CPU emulation was run locally on the 16 GiB M4. No paid compute was used. Reported wire savings cover the modeled expert-return packets. Dispatch, network transport, accelerator kernels and multi-host throughput require separate measurements. The study uses one checkpoint, one primary placement and short contexts. “Untouched” refers to project development and pilot scoring. Pretraining exposure to public benchmarks is unknown. Development selection used a small split and a targeted search. The final primary interval was prespecified. Secondary intervals are descriptive and unadjusted for multiplicity. The evidence does not establish novelty or superiority over the original tensor-parallel Echo implementation. [Implementation and reproduction commands](README.md)
