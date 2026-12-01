# FP8 dispatch and side-information study

[F] This study evaluates changed inputs to remote expert MLPs, two-endpoint predictive precision, and conditional predictors using gate information. [Experiment protocol](PROTOCOL.md) · [Results and paired comparisons](REPORT.md) · [Raw records](results)

[F] **Development window correction.** The initial protocol described 64 OLMoE IDs per article. The code caps each supplied span at 64 IDs. All 12 sealed Phase 4 development spans actually contain 48 IDs. The scorer evaluated 564 next-token targets, and all development PPL and uncertainty estimates use that denominator. The fresh secondary uses 48 newly sampled 64-token spans and 3,024 targets. [Sealed development inputs](../../phase4/results/dev.json) · [Scoring code](evaluate.py) · [Independent fresh design](FRESH.md)

## Reproduction

[F] Use the pinned Phase 5 Python environment, both BF16 checkpoints and the Phase 4 OLMoE fit/development trace caches. `RECT_CACHE` and `RECT_PRED_TRACE` can override their existing paths. Execute from the repository root in a working copy. The live OLMoE run requires approximately 14 GB of mapped checkpoint files. Sequential model jobs avoid competing for unified memory on the 16 GiB host.

```sh
export PATH="$HOME/Library/Caches/errorledger-env/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 GRANITE_THREADS=1
python -B phase6/sideinfo/routefit.py
python -B phase6/sideinfo/evaluate.py wire
python -B phase6/sideinfo/intervention_check.py
python -B phase6/sideinfo/fixed.py
python -B phase6/sideinfo/timing.py
python -B phase6/sideinfo/evaluate.py all
python -B phase6/sideinfo/granite.py
python -B phase6/sideinfo/report.py
python -B phase6/sideinfo/frontier.py
```

[F] The frozen fitted, ordinary rotated and temporal return encoders come from Phases 3–4. OLMoE and Granite have separate cached predictor weights. The new block-FP8 encoder includes stored FP16 scales, independent owner reconstruction, variable-size expert list metadata, explicit little-endian headers and real E4M3FN value bytes. The FP8 return comparator uses the same block representation. A separate scalar nearest-even E4M3FN implementation checks real unsplit expert outputs. The application codec and timing code run on CPU. DeepEP independently supports a BF16 or FP8-plus-scales dispatch interface. [ONNX FP8 specifications](https://onnx.ai/onnx/technical/float8.html) · [DeepEP dispatch API](https://github.com/deepseek-ai/DeepEP) · [Local expert intervention check](intervention_check.py)

[F] The router-only path consumes the sender’s local slots, gates and fitted parameters. The eight-feature alternative sends the home projection as eight additional BF16 values to each active remote sender. The relaxed oracle uses the full home router logits at both ends. Its records preserve actual base-protocol byte lengths but exclude this unauthorized-by-protocol information. The human-readable comparisons mark the oracle's deployable byte budget as undefined.

[D] A hypothetical variant sending all 64 OLMoE BF16 router scores would add 128 bytes per active remote destination before transport alignment. The measured paid eight-feature variant adds 16 bytes per destination. On the 44,445-message fixed trace, those increments would be 5,688,960 and 711,120 bytes, respectively. Only the eight-feature payload was serialized and evaluated as a deployable alternative. [Trace totals](results/fixed.json)

[D] The OLMoE dispatch format costs 16 + 3k + 4096 bytes for BF16 or 16 + 3k + 2048 + 32 bytes for the block-FP8 variant, with k selected experts at the destination. Granite substitutes 2,048 BF16 bytes or 1,024 FP8 values plus 16 scale bytes. The paid PCA features add 16 bytes at either width. Variable record boundaries require a framing/batching agreement. The emulation groups equal-length records in-process and does not claim collective padding, wire framing or interconnect traffic.

## Independent process packet gate

[F] The two-process check uses captured real OLMoE dispatch records from historical homes 0 and 1. A process opens only its home activation tensors. Counts, contiguous uint8 payload and the receiver’s independently decoded expert metadata and BF16 activations are checked against the offline digests over three order/split scenarios. The two physical processes exercise a subset of the eight-rank placement used in the development model. [Gloo measurements](results/transport-gloo.json) · [Packet gate](transport.py)

```sh
python -B phase6/sideinfo/transport.py prepare
GLOO_SOCKET_IFNAME=lo0 torchrun --nnodes=1 --node-rank=0 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29843 phase6/sideinfo/transport.py gloo
# Existing Linux allocation with two visible SM80+ GPUs and a CUDA/NCCL Torch build
torchrun --standalone --nproc-per-node=2 phase6/sideinfo/transport.py nccl --out /tmp/rectification-fp8-nccl.json
```

[F] The Linux run can use the small included fixture directly. Python imports additionally require Transformers, NumPy and safetensors at the repository’s pinned versions. The portable correctness path checks emitted and decoded device-buffer bytes and uses explicit host header inspection. A physical performance benchmark would require a fused GPU rank-major layout and a matched optimized production transport.

## Fresh joint-precision secondary

[F] Five explicitly frozen OLMoE paths reuse the first 48 prespecified Phase 6 quality-confirmation article IDs. The comparator, joint statistical rule, rate convention, and stopping rule were written before scoring. Once the separate quality study materializes its frozen manifests, execute the following in the same environment. [Design](FRESH.md) · [Results](FRESH_RESULTS.md)

```sh
python -B phase6/sideinfo/secondary.py freeze
python -B phase6/sideinfo/secondary.py run
python -B phase6/sideinfo/secondary_report.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B phase6/sideinfo/verify.py
```

[F] The final verifier requires both complete development panels, both greedy continuations, the six fresh batches, the protocol checks, fitted weights and scenario digests. It recomputes movement totals and paired intervals from individual documents. A completed secondary batch is retained only when its input manifest, arm set and study freeze match. The same command resumes unfinished batches after an interruption.
