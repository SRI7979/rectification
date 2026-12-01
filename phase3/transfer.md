# Cross-checkpoint development probe

## Design

This experiment applies configurations chosen on the January OLMoE base checkpoint to the September 2024 base weights. The September model has 16 layers, 64 experts, eight selected experts and width 2,048. The two checkpoints share a pretraining lineage. Ai2 describes an updated annealing data mix for January. Transfer between these releases tests sensitivity to weights within the OLMoE family. It leaves transfer to independently pretrained architectures open. [September revision](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/6d84c48581ece794365f2b8e9cfb043c68ade9c5) · [OLMoE paper, Appendix I](https://arxiv.org/html/2409.02060v2#A9)

The sample comprises the four WikiText-2 validation windows used in the January Phase 3 screen, each cropped to its first 64 tokens (252 targets). Keeping the text fixed isolates the checkpoint change. The development-only status follows from the previous use of these windows. Encoder tables, rotation, storage and gains all come from January. The packet format, contiguous eight-rank placement, cyclic homes, gate calculation and combination order also carry over. Every intervention recomputes later routing and starts with fresh state.

The publisher stores September weights directly in BF16. The downloader checks Git blob IDs for pinned JSON files and publisher SHA-256 digests for every original shard. The evaluation checks both vocabularies and tokenizes the entire pinned validation text with each checkpoint. It compares all 252,481 IDs and verifies each study prefix. It also compares effective architecture parameters and fingerprints samples of corresponding router, expert and attention tensors. An eight-token identity check runs the native and instrumented quantization-disabled paths and requires bitwise agreement for logits, top-eight expert IDs and gate weights. January and September are evaluated with their own native references.

Each arm uses identical inputs. Reported paired intervals enumerate all 256 ordered resamples of the four windows and take the 2.5th and 97.5th percentiles. Each window contributes 63 targets. The windows were already used in January screening and some span article boundaries, so the intervals describe variability under window resampling. They cannot establish population-level superiority or equivalence.

## Results

All seven forwards completed on the local M4 CPU. The September native reference scored 26.438 perplexity. The two January-selected CR arms improved average loss, full-vocabulary logit RMSE and routing agreement against their respective ordinary codecs. Both had one development window whose loss worsened under feedback. The two-bit arm also had slightly higher mean loss than frozen v1. [Per-window metrics](transfer_results/raw) · [Aggregates and paired differences](transfer_results/summary.json)

| Method | Mean NLL | Perplexity | Next-token accuracy | Logit RMSE | Changed top-8 sets | Return KiB/target | State MiB | Active CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 | 3.27479 | 26.438 | 44.44% | 0 | 0% | — | 0 | 29.20 |
| Grouped BF16 | 3.27239 | 26.374 | 43.65% | 0.080 | 5.22% | 313.44 | 0 | 4.95 |
| Frozen v1, 2-bit CR | 3.35455 | 28.633 | 42.46% | 0.649 | 44.70% | 59.73 | 7.00 | 5.07 |
| 2-bit fitted affine, ordinary | 3.47112 | 32.173 | 42.06% | 0.790 | 46.19% | 59.76 | 0 | 5.13 |
| 2-bit fitted affine, CR | 3.37134 | 29.118 | 44.44% | 0.617 | 41.63% | 59.80 | 3.61 | 5.14 |
| 3-bit fitted affine, rotation, ordinary | 3.31361 | 27.484 | 43.65% | 0.425 | 29.44% | 69.56 | 0 | 29.73 |
| 3-bit fitted affine, rotation, CR | 3.28998 | 26.842 | 44.05% | 0.324 | 25.68% | 69.58 | 3.61 | 5.71 |

The 2-bit packet has 784 bytes and uses unrotated 32-channel groups. The 3-bit packet has 912 bytes and uses 64-channel groups after a signed 128-channel Hadamard transform. Both use two FP16 affine parameters per group and a 16-byte header. The matched controls reproduce the complete wire codec. New CR uses gain 0.75 and block-INT8 state. Realized return traffic differs slightly between paired arms because their routes can change. Compared with the grouped BF16 run, the new CR arms sent 80.92% and 77.80% fewer return bytes. State is measured for these 256 input positions. Active CPU time sums timed work per arm inside the layer-interleaved harness. Page faults and earlier arms warming the same weights affect these values, making comparisons of relative execution speed unreliable.

| Paired difference, CR minus comparator | ΔNLL | Descriptive 95% window-bootstrap interval |
|---|---:|---:|
| 2-bit minus matched ordinary | −0.09978 | [−0.16918, −0.01414] |
| 2-bit minus frozen 2-bit v1 | +0.01679 | [−0.07677, +0.10169] |
| 2-bit minus native BF16 | +0.09655 | [+0.02638, +0.15005] |
| 3-bit minus matched ordinary | −0.02364 | [−0.07324, +0.03384] |
| 3-bit minus frozen 2-bit v1 | −0.06458 | [−0.10114, −0.03661] |
| 3-bit minus native BF16 | +0.01519 | [+0.00327, +0.03606] |

The three-bit CR point estimate was 1.53% above native perplexity, at 16.4% more bytes per target than two-bit CR. The descriptive one-sided 95% upper ΔNLL bound was +0.02871, outside the study’s ln(1.02) margin. The four windows support a follow-up with more text on other checkpoints. They leave superiority over frozen v1, reasoning transfer and generalization to other architectures unresolved.

All logits, gates and selected experts in the native/off control agreed bitwise. The layer-interleaved native and frozen v1 paths also exactly reproduced their corresponding whole-model logits and expert IDs on the same eight tokens. [Control output](transfer_results/identity.json) · [Pinned configurations, samples, architecture and source fingerprints](transfer_results/plan.json) · [Original shard hashes](transfer_results/checkpoint.json)

## Reproduction

From the repository root, in the same pinned environment as January, run the following after January expanded development is complete. For an independent rerun, choose a fresh output directory with the first line. The preparer requires about 12.9 GiB of persistent space in a separate model cache. The second consumes January selection artifacts and fits no parameters.

```sh
export RECT_TRANSFER="$PWD/phase3-transfer-repeat"
PYTHONDONTWRITEBYTECODE=1 ~/Library/Caches/errorledger-env/bin/python phase3/transfer_prepare.py
PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false ~/Library/Caches/errorledger-env/bin/python phase3/transfer.py
```

Both scripts accept `--cache /path/to/september`. The primary cache and development evidence are read through the shared Phase 3 path configuration.
