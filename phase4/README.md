# Every Bit Counts · Phase 4

[F] This directory contains the new research on predictive coding of grouped MoE returns and the mechanism of Causal Rectification. Historical pilot, v1 and Phase 3 evidence retain their original paths and hashes. The current research question is whether reduced loss at a specified communication budget justifies extra parameters, endpoint computation or token state.

| Read | Contents |
|---|---|
| [Research report](REPORT.md) | Decision, untouched comparisons, architecture transfer and remaining uncertainty |
| [Numerical methods](METHOD.md) and [protocol](PROTOCOL.md) | Communication path, information availability, recurrences, split and selection rules |
| [Predictor study](PREDICTION.md) and [artifacts](prediction_results/) | Fit and development capture manifests, per-layer/per-expert scores, deployment parameters, endpoint parity and CPU costs |
| [Mechanism report](attribution.md) and [artifacts](attribution_results/) | Delay-capped replay, signed-error distributions, interventions, full-model checks and independent audits |
| [Granite transfer](granite_report.md) and [failure diagnosis](granite_addendum.md) | Native parity, checkpoint-specific calibration and frozen-structure comparison |
| [Competing baselines](COMPETITORS.md) | Same-codec comparisons, BF16 and INT8 histories, cheaper scales and packet budgets |
| [Prior-work matrix](PRIOR_WORK.md) and [cost model](COST.md) | Primary papers, information paths, component timings, and a parameterized GPU critical-path model |
| [Frozen roles and power](results/freeze.json) | Algorithms, binding hashes, family, effect size, margins and planned article count |
| [Development and selection](results/development.csv) | All live selection and screening results |
| [Final tables](results/TABLES.md), [machine-readable metrics](results/summary.csv), [absolute intervals](results/intervals.csv) and [paired contrasts](results/paired.csv) | Source denominators, serialized byte costs, resource use and uncertainty |
| [Hypothesis register](HYPOTHESES.md) and [historical replay](results/historical.json) | Negative findings, scope and Phase 3 reference numbers |
| [Verification](results/verification.json) and [integrity manifest](sha256.json) | Independent reaggregation, wire accounting and prior-artifact verification |

## Reproduce

[F] The recorded environment uses a 10-core Apple M4, 16 GiB unified memory, macOS 26.3 arm64, Python 3.12.14, torch 2.7.1, transformers 4.48.1, safetensors 0.5.3, NumPy 2.5.5, PyArrow 20.0.0 and matplotlib 3.10.3. The two checkpoints, source revisions and data hashes are pinned in their manifests. The locally cached OLMoE weighs about 14 GB in decimal units. Granite uses the same BF16 weights for every arm. The licensed upstream data and external activation caches can be regenerated from their manifests. [OLMoE publisher](https://huggingface.co/allenai/OLMoE-1B-7B-0125/tree/9b0c1aa87e34a20052389dce1f0cf01da783f654) · [Granite publisher](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/tree/d91cbed802d85eb1b32374623331f6ab2b37403a)

[F] From the repository root, verify the delivered evidence without rerunning a model.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
unset RECT_RUN
PY="$HOME/Library/Caches/errorledger-env/bin/python"
"$PY" phase4/history4.py
"$PY" phase4/test4.py
"$PY" phase4/attribution_test.py
"$PY" phase4/verify4.py --seal
```

[F] For a clean end-to-end reproduction, use a separate checkout or copy of the repository. Copy all historical directories, the Phase 4 source files and protocol documents, and initialize new empty Phase 4 results directories there. Keep the existing published evidence for comparison. All commands below run in that isolated copy. Use the pilot preparation command and cached data sources described in the Phase 3 README if preparing a machine from scratch. Set RECT_CACHE if the primary cache is elsewhere. A separate RECT_PRED_TRACE can hold streamed layer traces. Predictions use the archived fitted weights for verification or the indicated fit commands for a new run. New wall times, freeze timestamps and timing-bearing hashes will differ. Compare scores, inputs, parameter tensors and roles separately from those run-specific fields. [Phase 3 prerequisites](../phase3/README.md)

```sh
"$PY" phase4/documents4.py
"$PY" phase4/attribution_delay.py
"$PY" phase4/attribution_next.py
"$PY" phase4/prediction_capture.py --batch 12
"$PY" phase4/prediction_fit.py --threads 2
"$PY" phase4/prediction_report.py
"$PY" phase4/prediction_budget.py
"$PY" phase4/prediction_validate.py
"$PY" phase4/prediction_parity.py
"$PY" phase4/prediction_cost.py
"$PY" phase4/prediction_replay.py
"$PY" phase4/prediction_scales.py
"$PY" phase4/gate4.py
"$PY" phase4/attribution_bias.py fit
"$PY" phase4/attribution_bias.py eval
"$PY" phase4/attribution_projection.py
"$PY" phase4/attribution_strata.py
"$PY" phase4/attribution_bench.py
"$PY" phase4/attribution_audit.py
"$PY" phase4/cost4.py
"$PY" phase4/study4.py dev
"$PY" phase4/study4.py dev_extra
"$PY" phase4/study4.py select
"$PY" phase4/attribution_live_summary.py
"$PY" phase4/analysis4.py development
"$PY" phase4/confirm4.py freeze
"$PY" phase4/confirm4.py inputs
"$PY" phase4/confirm4.py confirm
"$PY" phase4/confirm4.py arc
"$PY" phase4/analysis4.py final
"$PY" phase4/figures4.py
"$PY" phase4/tables4.py
```

[F] The independent-article confirmation sampler enforces a saved freeze. The batch runner checks resumable outputs against the complete ordered input hash and exact arm configuration. The two final workloads can run concurrently after the freeze. In the recorded run, spare CPU capacity after ARC finished scored WikiText batches 17–19 through the same frozen runner, with each batch validated before publication. A cancellation between batches leaves complete atomic JSON records.

```sh
"$PY" phase4/granite_prepare.py
"$PY" phase4/granite_native.py
"$PY" phase4/granite_canonical.py
"$PY" phase4/granite_fit.py
"$PY" phase4/granite_probe.py
"$PY" phase4/granite_plot.py
"$PY" phase4/granite_eval.py
"$PY" phase4/granite_report.py
"$PY" phase4/granite_companions.py
"$PY" phase4/granite_diagnostic.py
"$PY" phase4/granite_channel.py
"$PY" phase4/granite_layer5.py
"$PY" phase4/granite_channel.py --quartiles
"$PY" phase4/granite_diag_report.py
"$PY" phase4/granite_addendum.py
"$PY" phase4/verify4.py
```

[F] The quality/byte plots and tables use live perturbed forwards. The cost figure uses host active-forward seconds and separately shows total replicated predictor/codec parameters plus outstanding token state at a standardized batch size. All wire savings concern the specified virtual-rank protocol. Actual cluster latency, memory traffic and kernel occupancy require a distributed experiment.
