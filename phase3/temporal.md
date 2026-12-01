# Temporal Rectification and finite depth

A fixed-message replay on actual OLMoE development activations identifies a finite-depth limitation. Many residuals receive another send opportunity, but the large residuals written late in the network often receive none. Counting visits alone considerably overpredicted the direct-error reduction on these messages. The full-model experiments below examine whether those direct sums predict model quality.

## Inputs and controls

The capture used the first two immutable v1 WikiText-2 validation windows, cropped to 48 tokens each. One grouped-BF16 forward recorded the eight actual gate-weighted BF16 expert contributions and their expert IDs at 24 positions across all 16 layers. The 12 positions per prefix are 2, 6, …, 46. Systematic sampling covers two home-rank residues at eight ranks. A supplementary reassignment cycles the same 24 positions over new home ranks at fixed expert contributions. Replay uses the exact v1 two-bit affine encoder, 32 channels per group and two physically rounded FP16 parameters. Trace metrics are descriptive across these two prefixes and exclude any model response to the altered messages. [Capture and exact input IDs](temporal_results/trace.pt) · [Replay results, full delay distributions and per-layer energies](temporal_results/replay.json)

The fixed-message interventions preserve each recorded gate-weighted contribution. At 8, 16, 32 and 64 contiguous placements the grouped sender vectors and local exclusions change. Separate experiments hold all sender vectors constant while changing their synthetic state assignments. Within each token, the first, second and subsequent remote messages of a layer are sorted by sender ID. One synthetic schedule chains the same ordinal across layers. Two more create chains of length two, pairing adjacent events within an ordinal sequence or pairing events from the first and second halves of that sequence. An odd terminal singleton has no partner. Thus the near and far schedules have exactly the same number of states, sends and chain lengths, with changed pairing, delay and energy at the subsequent send. A unique-state control gives every message a new owner. No two messages in the same layer share a synthetic owner. Synthetic ownership assumes unavailable cross-rank access and serves as a mechanism control.

## Fixed-message evidence

The RMS ratio is ordinary accumulated error divided by compensated accumulated error, first summing all direct errors per token and then measuring the RMS over tokens and channels. These rows use full gain and FP32 residuals so that the telescoping identity applies to arithmetic precision. A value of 1 means unchanged direct RMS.

| Contiguous ranks | Sends | Visited pairs | Mean gap, layers | States reused, by updates | Written energy reused | Count model √(N/K) | Measured ratio | Measured energy model |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1,823 | 168 | 1.42 | 90.8% | 39.1% | 3.294 | 1.230 | 1.232 |
| 16 | 2,472 | 360 | 2.10 | 85.4% | 33.7% | 2.620 | 1.197 | 1.193 |
| 32 | 2,833 | 733 | 3.17 | 74.1% | 22.4% | 1.966 | 1.119 | 1.114 |
| 64 | 3,014 | 1,333 | 4.33 | 55.8% | 13.9% | 1.504 | 1.066 | 1.065 |

![Accumulated error reduction and the fraction of residuals receiving a later opportunity](temporal_results/trace.png)

- Measuring ordinary increment energies and terminal residual energies explains most of the discrepancy in these runs. The aggregate cross terms increased ordinary error energy by 3.2–4.2% relative to the independent sum and compensated terminal-state energy by 2.9–4.5%. The close agreement between the two energy ratios is retrospective. It requires the terminal states of the actual compensated replay. [Derivation](temporal_math.md)
- As a separate predictive check, each validation prefix supplied layer-specific ratios of ordinary and compensated residual energy to input energy. On the other prefix, the predictor used only actual message norms and the finite-depth schedule to estimate ordinary total energy and terminal residual energy. It could not see that prefix's quantizer outputs. The eight held-aside-prefix/rank predictions differed from observed direct ratios by 0.004–0.059, versus errors of 0.42–2.08 for the count model. For example, fitting the first prefix at eight ranks predicted 1.287 on the second, versus observed 1.273. This cross-fit used two short prefixes from the same validation corpus, and the terminal schedule is available only retrospectively.
- Normalizing each outgoing message to unit component RMS, with all grouping and visit order fixed, moved the eight-rank direct ratio from 1.230 to 2.910. The 32-rank ratio moved from 1.119 to 1.792. This changes quantization scale and removes message-norm variation. The measured ratio still falls short of the equal-variance count model. Cycling home ranks over the fixed captured rows gave ratios 1.250, 1.192, 1.120 and 1.066.
- At eight ranks, the synthetic near-pair and far-pair schedules had mean gaps of 1.16 and 7.81 layers. Their measured ratios were 1.129 and 1.006. At 32 ranks the corresponding ratios were 1.150 and 1.005. All four unique-owner controls gave exactly 1. Intervening idle layers alone cannot change a constant-gain direct recurrence. Moving a future correction to a differently scaled message and leaving different terminal errors changes the measured sum.
- Nested regrouping used exactly the expert slots remote under the eight-rank placement. Refining each such sender into two, four or eight child ranks changed its number of transmitted vectors. A synthetic shared parent split its incoming residual evenly among active children and summed their new residuals. The coarse token–owner opportunities were identical on every layer. As the packet count rose from 1,823 to 2,655, the direct RMS ratio moved from 1.230 to 1.265. This isolates a grouping/scale effect conditional on shared residual availability. Group-level BF16 rounding follows the new child partition. Distributing parent residuals would need an additional mechanism.
- At 32 ranks, gain .75 with compact BF16 storage gave a direct ratio of 1.115. Multiplying gain by 0.8 for every extra idle layer gave 1.101. Capping gain according to the current-to-previous message-norm ratio gave 1.076, and discarding residuals older than three layers gave 1.099. The four settings encode the same 784-byte affine packets. Scale capping and outright discards ended at replay. The age rule advanced for a direct test of downstream loss because the raw sum omits intervening transformations.
- A stateless block-mean sketch added 34 bytes per message, an increase of 4.34%. Its ratios against ordinary decoding were 1.007 at eight ranks and 1.008 at 32. This particular projection yielded little error reduction for the extra bandwidth. It stopped at replay. Receiver-side exact error recovery is impossible for the demonstrated many-to-one packet collision without further information. [Information model, collision proof and sketch costs](temporal_math.md)

Each ordinary or compensated residual in the replay is measured relative to that sender's actual group vector before receiver accumulation. The maximum numerical closure error across the 48 interventions was below 7 × 10⁻⁸ times the corresponding ordinary direct RMS. These measurements say nothing by themselves about final perplexity.

## Live model at 32 ranks

Four additional WikiText validation prefixes used 48 input positions each and 188 scored next tokens in total. The model recomputed every downstream gate and expert from the perturbed hidden states. The frozen two-bit affine recipe was transplanted to 32 contiguous ranks. Each remote return physically passed through the packet encoder and decoder. Compact BF16 state used token–sender indexing, initialized independently for each forward. Age feedback stored one extra signed byte for each eligible pair, 5,952 extra bytes in this batch. The .52 constant control matches the trace-predicted average gain among actual revisits under decay. The realized mean on this live trajectory was .5210.

| Configuration | NLL | Perplexity | Next-token accuracy | Logit RMSE vs native | Changed top-eight sets | Return KiB/target | State MiB | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native BF16 | 3.47002 | 32.138 | 43.62% | 0 | 0% | — | 0 | 26.9 |
| Grouped BF16 | 3.46542 | 31.990 | 43.09% | 0.1110 | 7.58% | 482.11 | 0 | 28.5 |
| Ordinary affine | 3.77423 | 43.564 | 40.43% | 0.9989 | 51.92% | 91.93 | 0 | 27.7 |
| Frozen constant .75 | 3.54706 | 34.711 | 40.96% | 0.8351 | 49.25% | 91.98 | 23.250 | 31.0 |
| Constant .52 | 3.62687 | 37.595 | 40.43% | 0.8883 | 50.16% | 92.02 | 23.250 | 33.8 |
| Age decay | 3.66798 | 39.173 | 39.89% | 0.8800 | 50.07% | 91.95 | 23.256 | 29.1 |

Relative to frozen constant gain, decay increased mean development NLL by 0.12093 nats, with an exploratory paired-window 95% bootstrap interval of [−0.04311, 0.28682]. Against the mean-gain-matched .52 constant, the difference was +0.04111 [−0.09203, 0.17425]. These four windows give imprecise differences. The rule failed the development screen and was discarded. The constant .75 intervention improved over ordinary by −0.22717 [−0.38696, −0.08390] in this sample. Each interval uses the full 4⁴ empirical bootstrap distribution, with windows as resampling units. The probes are exploratory and the intervals are unadjusted for multiplicity. Timing covers one full CPU forward per setting. Kernel-level efficiencies and network speeds were outside this probe. [Per-forward artifacts](temporal_results/live) · [Aggregates and all paired differences](temporal_results/live_summary.json)

## Transport of the same perturbation at different depths

A second controlled intervention used the same four prefixes and a grouped-BF16 trajectory. Layers are zero indexed. At layer 4 we formed the exact difference between the combined BF16 MoE output after two-bit communication and the combined BF16 output on the same input. We either injected this perturbation alone, or subtracted that very vector after layer 5, 8 or 12. The later subtraction occurs before the local cast back to BF16. A separate run added the positive vector only at layer 8. The model recomputed all subsequent attention, normalization and expert selection after each injection. This development-only oracle has access to the full unquantized combined output. Its saved FP32 perturbation occupied 1.50 MiB for this batch. The experiment does not furnish a practical receiver algorithm.

| Intervention | NLL | Logit RMSE vs grouped BF16 | Changed top-eight sets vs grouped |
|---|---:|---:|---:|
| Quantize only layer 4 | 3.49929 | 0.2522 | 17.94% |
| Subtract the same vector after 1 layer | 3.47745 | 0.1929 | 14.36% |
| Subtract after 4 layers | 3.50057 | 0.2282 | 17.48% |
| Subtract after 8 layers | 3.49785 | 0.2497 | 17.84% |
| Inject only at layer 8 | 3.46586 | 0.1368 | 5.31% |

At lag four, the full-vocabulary responses to the same positive vector applied at the two depths had cosine 0.392. Subtracting the separately measured responses predicted logit RMSE 0.2351. The actual paired injection produced 0.2282, but its difference from that predicted response vector had RMSE 0.1355. Similar aggregate norms therefore hide substantial nonlinear or quantization-dependent changes in direction. Using the oracle responses in a one-parameter least-squares fit gives an optimal linear feedback multiplier of 0.723 and projected RMSE 0.2320, compared with 0.2351 for unit feedback. This fitted scalar uses future logits and the same four prefixes. Its value neither validates a deployable gain nor characterizes infinitesimal Jacobians. Accounting for different downstream sensitivity maps is necessary for a first-order explanation and still leaves a finite-amplitude discrepancy.

## Reproduction

Use the existing pinned CPU environment. Run from the repository root. A new directory keeps the original trace and per-arm results available for verification.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
REP=phase3-temporal-repeat
mkdir -p "$REP"
"$PY" phase3/temporal_test.py
"$PY" phase3/temporal_capture.py --output "$REP/trace.pt"
"$PY" phase3/temporal_trace.py --trace "$REP/trace.pt" --out "$REP/replay.json"
"$PY" phase3/temporal_plot.py --input "$REP/replay.json" --out "$REP/trace.png"
"$PY" phase3/temporal_live.py --out "$REP/live"
"$PY" phase3/temporal_report.py --dir "$REP/live" --out "$REP/live_summary.json"
```

The tests compare live ordinary, grouped and constant-gain combine outputs exactly to v1 across 12 layers on an independent fixture. They also check state reset, age indexing, partial-gain and represented-state identities, synthetic ownership constraints, projection wire round trips, nested schedules and a concrete indistinguishable-packet collision. [Tests](temporal_test.py)
