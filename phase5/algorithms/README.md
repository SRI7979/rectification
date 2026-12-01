# Prediction reliability and predictor cost

[F] This directory contains the Phase 5 fixed-trace screen and full-model quality experiment. Both checkpoints use BF16 decoder parameters, live downstream routing and contiguous expert placement across eight virtual ranks. Each forward starts with an empty history. Source tensors, physical packets, score calculation and development selection use the existing Phase 3/4 implementation where applicable. The optimization applies to the expert-return leg only. [Protocol](PROTOCOL.md)

## Reproduction

[F] Use the pinned environment, BF16 OLMoE and Granite caches, WikiText cache, and the Phase 4 OLMoE fit/dev per-layer captures. A scratch checkout can regenerate those captures with the Phase 4 procedure. The published parameters and reports remain in their original directories. The commands below describe a fresh run in a separate experiment copy with empty algorithm results and a fresh algorithm freeze. Set `PY` to the environment's Python executable. The two fit and two screen commands are independent across models. Raw caches are per-layer and live outside the repository. [Prior environment and capture preparation](../../phase4/README.md)

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false GRANITE_THREADS=1
for model in olmoe granite; do
    "$PY" phase5/algorithms/fit.py "$model"
    "$PY" phase5/algorithms/screen.py "$model"
    "$PY" phase5/algorithms/live5.py "$model" dev
done
"$PY" phase5/algorithms/replication.py
"$PY" phase5/algorithms/verify.py
"$PY" phase5/algorithms/strata.py
"$PY" phase5/algorithms/trace_intervals.py
"$PY" phase5/algorithms/benchmark.py
"$PY" phase5/algorithms/reuse.py
"$PY" phase5/algorithms/analyze.py dev
"$PY" phase5/algorithms/analyze.py freeze
"$PY" phase5/study.py validation
for model in olmoe granite; do
    "$PY" phase5/algorithms/live5.py "$model" validation
    "$PY" phase5/algorithms/margin.py "$model"
done
"$PY" phase5/algorithms/final_audit.py
"$PY" phase5/algorithms/analyze.py validation
"$PY" phase5/algorithms/report.py
```

[F] To recalculate timing-bearing evidence, use a separate experiment copy containing the Phase 1–4 sealed files and Phase 5 source and frozen systems registry. Retain the published run for score/weight comparisons. Start its algorithm output directory empty and materialize a new algorithm freeze and validation manifest after complete development. The 48 validation article selections and identifiers are deterministic, while new wall times change provenance digests. The sealed live-run source adds dispatch/MAC counters, packet-header validation and an empty-remote edge case after the development jobs were launched. Those jobs recorded quality and return bytes. Development decisions used their original article records, which are bound by hash. Replaying with the final source supplies the additional counters. An existing run checks its manifests, input IDs, arms and physical weights before reuse. Granite validation can also process disjoint 16-article batches concurrently with `granite_batch.py 1` and `granite_batch.py 2` after the main runner writes its plan. Each worker verifies the same freeze, stages complete measurements outside the source tree and publishes them atomically.

## Implementation

[F] Each sender sums actual selected, gate-weighted expert contributions for a token, rounds the group to BF16, and calls the fitted four-level encoder. Both endpoints use the same immutable predictor parameters. The sender reconstructs hidden vectors, sender-local expert IDs and BF16 gates from actual serialized dispatch records. The home computes its predictions independently. Flag 0x04 in the 16-byte return header requests bypass, 0x08 requests half strength, and zero requests the full prediction. Reserved combinations or mismatched context cause a decoding failure. Flags consume no extra packet bytes in this version. The fitted return carries a 16-byte header, two-bit codes for each channel, and FP16 scale plus offset for each group of 32. OLMoE sends 784 bytes per 2,048-channel row (3.0625 bits/channel). Granite sends 400 bytes per 1,024-channel row (3.125 bits/channel). [Packet implementation](predict.py)

[D] For a contribution and its prediction, the residual has no greater squared norm when twice their dot product exceeds or equals the squared norm of the prediction. The three-level rule chooses the energy-minimizing strength among 0, ½, and 1. Other screens compare groupwise squared range, quantization on a deterministic eighth of groups, or the actual SSE of two complete encodes. These objectives concern local reconstruction. Downstream routes respond to perturbed activations. A bound on model loss would require additional assumptions about those nonlinear operations. [Fit and independent trace evaluation](screen.py)

[F] Frozen fit-layer maps use mean reconstruction error divided by source energy for each remote message. Random controls use per-layer energy pass rates estimated on fit data and a seeded per-token/sender/layer hash in live inference. On fixed development traces a second control permutes the adaptive masks within each layer, exactly preserving realized counts. Live random rates match in expectation and can diverge on perturbed trajectories. Static disabled layers skip both endpoint predictions. Other live reference policies compute both predictions, even if the return later bypasses them. Stateless reference accounting includes a redundant sender-side residual decode that supports parity with history arms. The codec microbenchmark includes a single-encode timing with no redundant reconstruction. [Live runner](live5.py) · [Microbenchmarks](benchmark.py)

[F] Rank 8/16 use the Phase 4 shared input and output projection estimator with expert-specific latent coefficients and bias. The physical INT8 version quantizes all parameters in blocks of 64, stores signed codes plus FP16 scales, and separately reconstructs BF16 parameters at each endpoint before FP32 products. It measures quality of the reconstructed weights and serialized storage. The reference incurs BF16 temporary materialization and FP32 coefficient conversions. The latent diagnostic rounds input and combined latent activations to BF16, then promotes them to FP32 for the next operation. It measures the numerical effect and retains the full parameter and MAC budget. The output projection runs once per sender group after expert-weighted latent accumulation. [Parameters and hashes](results/) · [Projection implementation](predict.py)

[D] At width `d`, rank `r`, `M` remote messages and `S` participating remote expert slots, independent endpoint prediction requires `2[2Mdr + S(d + r² + r)]` MACs when active on every message. A reference model with no cross-message parameter reuse reads `2[2Mdr + S(d + r²)]` coefficient values. Store/read FP16 block scales for INT8 as well. The recorded counts refer to the algorithm, and actual DRAM reads depend on cache and kernel structure. Shared input projection across same-token senders can save `dr` MACs for every redundant home projection if both endpoints agree on numerical results. [Weight and four-layer parity audit](results/verification.json)
