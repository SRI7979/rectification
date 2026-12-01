# Every Bit Counts · Phase 6

This directory contains the study of efficient predictive expert returns, higher-rate near-BF16 quality and FP8 dispatch. The full report gives the confidence bounds, hardware scope and deployment decision. The earlier pilot and Phases 1–5 remain sealed. [Research report](REPORT.md) · [Publication decision and outline](PUBLICATION.md) · [Negative results](LIMITATIONS.md)

## Reproduction

[F] Run from the repository root. The original local environment used the Python executable below. The pinned BF16 OLMoE and Granite checkpoints, WikiText corpus and calibration caches are the same as in Phase 5. The communication weights and small rank fixtures are included in the repository. Use an isolated copy or fresh result/scratch directories when rerunning a writer over a sealed artifact. CPU timings are sensitive to competing jobs, memory pressure and clocks. [Hardware and package versions](results/hardware.json) · [Checkpoint and cache setup](../phase5/README.md)

```sh
export PATH="$HOME/Library/Caches/errorledger-env/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
python -B phase6/baseline.py
python -B phase6/verify.py --engineering
python -B phase6/quality/audit_quality.py
python -B phase6/sideinfo/verify.py
python -B phase6/verify.py
python -B phase6/seal.py check
```

[F] The completed comparisons are available in the [frozen model-quality tables](quality/REPORT.md), [joint quality–bytes figure](results/matched_bytes.png), [quality–latency figure](results/quality_latency_frontier.png), and [pretrained two-rank execution report](nvidia/LIVE_RESULTS.md). Regenerate the two figures in a working copy with `python -B phase6/frontiers.py` and `python -B phase6/performance.py`. [Integrated audit](results/audit.json) · [Phase 6 checksum manifest](sha256.json)

| Experiment | Reproduction, raw observations and definitions |
|---|---|
| Frozen development selection, untouched three-/four-bit evaluation and two-bit controls | [Full commands and inputs](quality/README.md) · [Statistical protocol](quality/PROTOCOL.md) |
| Direct MPS interoperability, residence, rank-space reordering and GEMMs | [GPU implementation](resident/README.md) · [Component measurements](resident/results/KERNELS.md) · [Full model](resident/results/SERVING.md) |
| Gate/up and down projection folding | [Pretrained one-layer experiment](folding/README.md) |
| FP8 dispatch, sender/owner mismatch, sparse router information and new 48-article audit | [Protocol, calibration and runs](sideinfo/README.md) · [Frozen secondary](sideinfo/FRESH.md) |
| Portable rank correctness, compiled CUDA kernels and physical campaign | [Native instructions](nvidia/README.md) · [Production library baselines](nvidia/VENDOR.md) |
| DeepSeek-V2-Lite BF16 external replication | [Pinned revision, requirements and commands](deepseek/README.md) |
| Matched quality–bytes and quality–latency figures | [Same-document design](MATCHED.md) · [Measured request frontier and conditional bandwidth](results/PERFORMANCE.md) |

[F] `performance.py` regenerates the complete-request frontier and conditional bandwidth table from raw M4 observations. `frontiers.py` joins the two OLMoE studies on the same fresh 48 articles after both are complete. The group-level sizes include code bits and physical quantizer parameters. The higher-rate quality study directly measures return buffers and derives compact BF16 dispatch bytes from active slots/groups. The FP8 study serializes both legs. Gloo/NCCL programs separately account for padded dispatch and size exchange. Physical-link traffic is a further measurement. [Metric comparison](MATCHED.md)

[F] Labels distinguish established facts [F], derivations [D], empirical findings [E], and hypotheses [H]. Every performance result names the hardware, unit and execution path. [Research positioning](PRIOR_WORK.md) · [Hardware availability and approval estimate](HARDWARE.md)
