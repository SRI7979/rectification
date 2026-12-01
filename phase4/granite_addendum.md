# Granite transfer · Development-only mechanism diagnostic

[F] This follow-up was prompted by the frozen mean-predictor/dual-EMA transfer failure. All additional forwards used the 12 previously used development articles (723 next-token targets). We froze the existing fitted codec and proxy weights. The layer interventions followed inspection of the development routing jump and the fit-only mean tensors. The bootstrap is paired by article, with 16,000 draws and exploratory 95% intervals. [Diagnostic plan](granite_results/posthoc_dev/plan.json) · [Layer intervention plan](granite_results/posthoc_dev/layer5_plan.json)

## Full-model outcomes

| Arm | NLL | PPL | NLL minus fitted plain [95%] | Next-token accuracy | Top-8 changed at L5 | Top-8 changed at L6 |
|---|---:|---:|---:|---:|---:|---:|
| native BF16 | 2.964 | 19.37 | -0.348 [-0.461, -0.232] | 44.4% | 0.0% | 0.0% |
| ordinary fitted | 3.311 | 27.43 | +0.000 [+0.000, +0.000] | 40.9% | 64.9% | 60.0% |
| fitted dual | 3.192 | 24.33 | -0.120 [-0.205, -0.021] | 41.5% | 72.9% | 64.9% |
| mean stateless | 4.496 | 89.62 | +1.184 [+0.696, +1.735] | 28.8% | 62.9% | 85.0% |
| mean + CR | 4.075 | 58.86 | +0.764 [+0.518, +1.037] | 30.0% | 73.2% | 87.8% |
| mean + dual | 4.030 | 56.25 | +0.718 [+0.402, +1.063] | 31.1% | 68.3% | 85.7% |
| shared32 stateless | 3.132 | 22.92 | -0.179 [-0.285, -0.075] | 42.5% | 59.9% | 57.1% |
| mean except layer 5 | 3.262 | 26.11 | -0.049 [-0.120, +0.019] | 41.1% | 62.9% | 58.1% |
| mean only at layer 5 | 4.771 | 118.01 | +1.459 [+0.979, +2.067] | 26.7% | 64.9% | 85.7% |

[E] Mean prediction with a stateless codec changed NLL by +1.184 [+0.696, +1.735] nat/token. The corresponding comparison with matched dual histories was +0.838 [+0.521, +1.171]. The failure reproduced with an empty history and persisted with both feedback rules. The layer-5-only intervention versus plain was +1.459 [+0.979, +2.067]. Enabling mean at all other layers versus plain was -0.049 [-0.120, +0.019]. Under these schedules, enabling the mean at layer 5 alone was sufficient to reproduce a large penalty. Removing it there eliminated the observed large penalty. The evidence pertains to this checkpoint and these previously inspected articles.

![Granite routing by layer and paired development loss contrasts](granite_results/posthoc_dev/layer5.png)

## Which coordinates dominated the squared-error metric

[E] The two layers with the largest absolute fit-only mean coefficients were selected for a common-input replay. All codecs saw the same grouped BF16 trajectory. The far-right column aggregates the other 31 coordinates in the same 32-coordinate quantization group. Ratios smaller than one indicate lower squared reconstruction error than the ordinary fitted codec. [Per-region sums, counts and exposure strata](granite_results/posthoc_dev/channel.json)

| Layer | Expert with largest fit mean | Channel | Fitted mean | Mean energy in channel | Predictor | Extreme channel SSE ratio | Other groups SSE ratio | Same-group neighbor SSE ratio |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 5 | 4 | 1018 | +6752 | 99.36% | mean | 0.2612 | 0.1969 | 0.1916 |
| 5 | 4 | 1018 | +6752 | 99.36% | shared32 | 0.0941 | 0.0097 | 0.0051 |
| 23 | 21 | 1018 | -6944 | 98.40% | mean | 43.9082 | 0.3438 | 0.3069 |
| 23 | 21 | 1018 | -6944 | 98.40% | shared32 | 10.9351 | 0.2324 | 0.2512 |

## Low-energy returns at layer 5

[E] The four strata below use the same true remote sender sums and the same source-RMS cut points for every codec in a grouped-BF16 replay at zero-based layer 5. Dividing each stratum’s squared reconstruction error by its own true signal energy exposes errors that receive little weight in a global SSE. All three codecs use the same 400-byte packet format. [Fixed-trajectory stratified counts and squared errors](granite_results/posthoc_dev/channel_quartiles.json)

| Source RMS quartile | Remote packets | Packets including expert 4 | Fitted ordinary error/energy | Mean error/energy | Shared32 error/energy |
|---|---:|---:|---:|---:|---:|
| 1 | 894 | 38 | 0.11589 | 41.619 | 0.37766 |
| 2 | 894 | 25 | 0.11524 | 18.62 | 0.23081 |
| 3 | 894 | 28 | 0.11666 | 16.014 | 0.18652 |
| 4 | 894 | 42 | 0.00062488 | 0.00010345 | 5.4416e-06 |

[E] Only 38 packets in the quietest quartile included expert 4 on that sender. They contributed 99.71% of mean-predicted squared error in that quartile versus 3.43% with ordinary fitted coding.

[H] The expert-specific mean can overshoot an unusually small return from a high-amplitude expert. Coding the difference at two bits can leave a large error relative to a quiet message. The layer switch directly tests a cause of model loss. A causal split between individual channels or expert identities would require a different intervention.

[E] In the fixed-input replay, the exceptional coordinate represented only 0.013% of the ordinary codec’s layer-23 squared error. Its ratio therefore has a small denominator. Error outside an extreme coordinate matters because the router and later layers read the complete vector.

## Numerical and information-flow checks

[E] Across the 2,812,480 coded groups in the mean-stateless run, all scales, offsets, reconstructions and output logits were finite. Zero-scale nonconstant groups totaled 0 across the diagnostic codec arms. Reconstructions obtained from the packet codes and FP16 slope/intercept agreed exactly with the codec output. The code extraction helper is shared. Independent per-slot recomputation of sender-scoped, gate-weighted means agreed exactly with the two endpoints in all three mean arms. Stored INT8-state group scales were finite. Fully independent route and return-budget recounts for the original sealed transfer are in its report. [All diagnostic numbers](granite_results/posthoc_dev/summary.json)

[E] The overall direct squared error divided by live target energy was 0.00253 for ordinary fitted and 0.00077 for mean stateless. The live inputs can diverge between arms. The fixed-input channel comparison above removes that confound for local reconstruction. Each metric weights different aspects of the signal. A smaller sum of squared errors and exact endpoint agreement can coexist with a larger language-model loss.

[E] The already scored frozen shared32 arms also allow a matched temporal comparison. On the original 32-article transfer, primary minus shared32 dual had ΔNLL +0.0050 [-0.0214, +0.0324], and primary minus shared32 stateless had -0.0225 [-0.0566, +0.0128]. Shared32 stateless minus rotated ordinary had -0.0464 [-0.0864, -0.0066]. These supplementary exploratory contrasts reuse the frozen forwards. Every new intervention in this addendum uses development documents only. [Frozen companion contrasts](granite_results/paired_companions.json)

## Reproduce

[F] Run the following after producing the fit and development inputs and the separately sealed transfer.

```sh
export PYTHONDONTWRITEBYTECODE=1 GRANITE_THREADS=1
py="$HOME/Library/Caches/errorledger-env/bin/python"
"$py" phase4/granite_companions.py
"$py" phase4/granite_diagnostic.py
"$py" phase4/granite_channel.py
"$py" phase4/granite_layer5.py
"$py" phase4/granite_channel.py --quartiles
"$py" phase4/granite_diag_report.py
"$py" phase4/granite_addendum.py
```
