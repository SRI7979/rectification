# Granite secondary transfer protocol

[F] Before transfer scoring, freeze the primary OLMoE selections. Use exactly the first 32 confirmation articles in the OLMoE manifest in its original, seeded order. Re-encode each stored passage from its Unicode text with Granite's pinned tokenizer, with no added BOS/EOS. This preserves the text across architectures. Granite and OLMoE can have different vocabularies, target counts and absolute NLLs. Use Granite's own native output as the reference. No Granite quality results enter primary selection.

[F] Freeze the two-bit fitted and rotated ordinary families, frozen CR, fitted dual-EMA Echo adaptation, the OLMoE-selected strong ordinary, one-history and dual-EMA baselines, their selected codec, and the overall primary configuration. If the OLMoE live predictor gate opens, include the predictive finalist and its matched predictive stateless, CR and dual-EMA companions even if the primary uses another structure. Also measure grouped BF16. All transfers use eight contiguous ranks, four experts per rank, and the same packet, book and feedback settings as OLMoE. For a checkpoint-specific selected predictor or conditional decoder, fit only on the separate Granite-tokenized fit documents with its OLMoE-selected structure. Label any such calibration. Baseline scalar codebooks transfer verbatim. No Granite hyperparameter sweep.

[F] Bootstrap the paired articles 16,000 times with seed 41022. Report token-weighted NLL and accuracy, perplexity, logit RMSE against native, top-8-set changes, exact serialized bytes including packet headers and scale/offsets, actual state-tensor bytes per padded position, and logical state read/write bytes. Report paired 95% intervals relative to ordinary, single-history, dual-history and native. These secondary intervals are exploratory and have no multiplicity adjustment. Architecture-level conclusions depend on these specific checkpoints and protocols. Host timings describe simulation only.

[F] Run on CPU in BF16 after verifying unmodified HF vs the codec-disabled adapter at the LM-head and all 24 actual router outputs. No retraining or separate weight compression. Contiguous groups require a rank count dividing 32. For every independent batch and arm, allocate a fresh ledger. Process through native decoder layers so even one changed return affects all later router inputs. Include grouped BF16 to measure the change in summation order/BF16 rounding separately from codec disablement.

[F] The supplementary predictor probe uses the 12 development articles. It measures ordinary and predictively coded SSE on the *same* grouped BF16 returns. The centered denominator sums squared deviations from the held-out per-layer remote-message mean vector. The uncentered denominator sums squared target values. Each endpoint independently reconstructs its BF16 dispatch, expert IDs and gates. Confirmation also archives the actual uint8 top-8 route IDs at every layer of every arm, the right-padding mask, and native BF16 gate words. The report independently counts route changes, remote unique sender groups, local groups and remote dispatched expert slots from those arrays. The physical predictor tables are fit once on the 48 calibration articles, with at most the first 64 Granite tokens per fit passage. Use these probe results descriptively without changing transferred structures.

## Reproduction

Run from the project root using the environment from the historical pilot (PyTorch 2.7.1, Transformers 4.48.1). The first command streams and SHA-checks both public FP32 shards and stages BF16 files under the local user cache. The frozen results package stores fitted proxy weights, per-document observations, splits, hashes and summary statistics.

```sh
export PYTHONDONTWRITEBYTECODE=1
export GRANITE_THREADS=1
py="$HOME/Library/Caches/errorledger-env/bin/python"
"$py" phase4/granite_prepare.py
"$py" phase4/granite_native.py
"$py" phase4/granite_canonical.py
"$py" phase4/granite_fit.py
"$py" phase4/granite_probe.py
"$py" phase4/granite_plot.py
"$py" phase4/granite_eval.py --smoke
# After generating the sealed OLMoE freeze and confirm manifests
"$py" phase4/granite_eval.py
"$py" phase4/granite_report.py
```

## Optional architectures and compute envelope

[F] The M4 has 16 GiB of unified memory. The staged 1B Granite checkpoint uses 2.77 GB of BF16 safetensors. Larger checkpoints have separate memory and placement requirements. Publisher state on November 29, 2026 is pinned below. Only the Granite 1B weights were fetched in Phase 4.

| Candidate | Published weight entries and minimum BF16 tensor storage | Eight-rank placement and implementation consequence |
|---|---|---|
| [Granite 3B revision 142d2c](https://huggingface.co/ibm-granite/granite-3.0-3b-a800m-base/tree/142d2c8e3f7fb8844011cfa5565f0e520f0824b9) | 3,374,286,336 F32 weight values. Rounded BF16 storage 6.75 GB. | 40 routed experts, top-8, 32 layers and width 1,536. Five contiguous experts per rank. An isolated memory-mapped M4 run is plausible. Staging uses 6.75 GB free persistent disk plus temporary overhead. |
| [DeepSeek-V2-Lite revision 604d56](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/tree/604d5664dddd88a0433dbae533b7fe9472482de0) | 15,706,484,224 BF16 values, 31.41 GB. | 64 routed experts, top-6 and two shared experts. Skip the first dense block, keep shared experts outside the routed return codec, and verify native parity of its architecture. Eight routed experts per rank. |
| [Qwen1.5-MoE revision 1a758c](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/tree/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9) | 14,315,784,192 BF16 values, 28.63 GB. | 60 routed experts, top-4 and a shared component. Eight equal contiguous groups are impossible. Use e.g. 10 ranks of six or define and test a 7/8-expert nonuniform eight-rank partition. |

[D] A single 48 GB device with scratch and logits bounded by microbatching is a plausible *emulation* target for either larger BF16 model. It still cannot measure eight-rank network performance. For an actual communication benchmark, use multiple GPUs with known topology, measure both dispatch and combine at prefill/decode batch sizes, and collect a GPU-hour quote for the required runs before any paid allocation. Neither a device-hour price nor wall-clock GPU-hours have been measured in this experiment. The local model and public downloads incurred no paid allocation.
