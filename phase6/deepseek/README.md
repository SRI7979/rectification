# DeepSeek-V2-Lite

[F] Revision `c85be81dea5f8ef0c4c2056e7b2a714b3584847e` requires 31,412,968,448 tensor bytes (29.26 GiB), before temporary tensors, tokenizer or execution state. The available Mac has 16 GiB unified memory and had 9.51 GiB free disk at inspection. Its four unmodified BF16 shards exceed both capacities. We verified publisher metadata and pinned the source, model configuration, index and file digests. [Pinned publisher configuration](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/c85be81dea5f8ef0c4c2056e7b2a714b3584847e/config.json) · [Manifest](manifest.json) · [Local hardware](../results/hardware.json)

[F] The publisher model has width 2,048, 27 decoder layers, one initial dense MLP, 26 MoE layers, 64 routed experts, top six, a routed intermediate width of 1,408 and two shared experts. The wrapper intercepts the routed expert inference method. Attention, the dense first MLP, router, shared experts, shared branch addition, residuals and model weights use the publisher’s code. Gates are FP32 on this implementation. Each virtual remote dispatch includes its 16-byte header, complete BF16 input, one byte per selected expert identity and four bytes per gate. Compound return bytes come from the physical packet encoder. Uncompressed no-intervention reruns must exactly match the native pretrained forward and routing on each scored document. Grouped BF16 has its own rounding boundary and is reported separately. [Publisher model implementation](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/c85be81dea5f8ef0c4c2056e7b2a714b3584847e/modeling_deepseek.py)

[E] The local test instantiated the pinned publisher class at random reduced dimensions with its native gate, dense first layer, two routed layers, top-six selection and shared branch. Its no-intervention logits and route IDs agreed exactly, and independently reconstructed endpoint predictions agreed in every tested pass. It exercised calibration, packed returns, ledger reset and live routing. This is an operator/serialization test. Pretrained DeepSeek quality, third-architecture generalization and physical transport remain unmeasured. [Probe](probe.json)

## Reproduction

Use the dependencies in the Phase 5 environment, including Transformers 4.48.1. The harness provides the legacy Torch-version flag imported by the pinned checkpoint code. Public metadata alone suffices for the local operator check. Use a fresh output path.

```sh
export PYTHONDONTWRITEBYTECODE=1
python -B phase6/deepseek/fetch.py /tmp/rect-deepseek-meta
python -B phase6/deepseek/experiment.py probe --checkpoint /tmp/rect-deepseek-meta --output /tmp/rect-deepseek-probe
```

[F] On an already available machine, allow at least 40 GiB disk, substantial host RAM for model loading and calibration, and sufficient accelerator memory for the full BF16 model. An 80 GB device gives headroom. The example runs a quality reference on one device with eight virtual expert owners. It deliberately uses the exact CPU reference packet routines and independent endpoint reconstructions. It is unsuitable for throughput estimates. Fit V, U, expert C and b using only the 48 independently sealed calibration articles, then bind their digests, checkpoint revision and implementation in the fit manifest. The OLMoE-confirmation text is retokenized by DeepSeek. The finalist choices are frozen on the other two architectures. DeepSeek would be an external replication with descriptive paired results, outside the registered two-model primary family.

```sh
export PYTHONDONTWRITEBYTECODE=1
modeldir=/fast/DeepSeek-V2-Lite
fitdir=/fast/deepseek-predictor-and-results
python -B phase6/deepseek/fetch.py "$modeldir" --weights
python -B phase6/deepseek/experiment.py fit --checkpoint "$modeldir" --output "$fitdir" --device cuda:0 --fit phase4/results/fit.json --documents phase6/quality/results/olmoe/confirmation_inputs.json
python -B phase6/deepseek/experiment.py score --checkpoint "$modeldir" --output "$fitdir" --device cuda:0 --fit phase4/results/fit.json --documents phase6/quality/results/olmoe/confirmation_inputs.json --freeze phase6/quality/results/freeze.json
```

[F] The scorer atomically checkpoints each completed article and verifies its calibration, freeze, source text and candidate list on resume. All four original shards and the pinned tokenizer are hash-checked before full scoring. Aggregate the resulting per-article records using the command below. It reports 20,000-draw paired article intervals for likelihood, perplexity ratio, next-token accuracy, logit error, routing and bytes. The aggregate step accepts only pretrained checkpoint results.

```sh
python -B phase6/deepseek/summary.py "$fitdir/scores.json" --output "$fitdir/summary.json"
```
