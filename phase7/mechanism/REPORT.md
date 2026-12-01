# WP5 · Mechanisms of predictive and temporal compensation

[F] This is a descriptive test of a mechanism on frozen pretrained models. Each width comparison pairs the same articles. The architectures share some titles and are fitted separately. Article resampling preserves each model’s paired observations. Phase 7’s 12-article controlled development replay holds the affine quantizer, 64-channel groups, identity transform, FP8 dispatch, rank-32 predictor and empty temporal state fixed. Six arms vary only bit width and presence of prediction. Each pass routes its own perturbed outputs. Grouped BF16 and joint FP8 reproduce their archived development controls per article. [Design and proof](THEORY.md) · [Replay](matched.py) · [Raw batches](matched)

## Does an extra bit quarter the benefit?

[D] Fit a nonnegative coefficient $A$ to $B_b=A4^{2-b}$, where $B_b$ is ordinary minus predictive loss. Positive values favor prediction. The model approximates task loss locally under small errors, stable routing and sufficiently centered and isotropic innovations. The rate-specific paired bootstrap intervals reflect article variability. The three rates supply three points on a curve, so measures of fit alone convey little about extrapolation. [Estimator](squeeze.py) · [Rate-by-rate estimates, uncertainty and hashes](squeeze.json)

| Model and comparisons | Articles | Observed gain at 2 / 3 / 4 bits, nats | Fitted gain at 2 / 3 / 4 bits | RMSE, nats | Held-one-width-out predictions |
|---|---:|---|---|---:|---|
| OLMoE · Phase 6 | 208 | +0.0926 / +0.0439 / +0.0086 | +0.0976 / +0.0244 / +0.0061 | 0.0117 | +0.1733 / +0.0232 / +0.0061 |
| OLMoE · matched development | 12 | +0.1823 / +0.0688 / +0.0196 | +0.1882 / +0.0471 / +0.0118 | 0.0138 | +0.2773 / +0.0457 / +0.0117 |
| Granite · Phase 6 | 96 | +0.0764 / +0.0295 / +0.0207 | +0.0798 / +0.0199 / +0.0050 | 0.0108 | +0.1307 / +0.0193 / +0.0049 |
| Granite · matched development | 12 | +0.0846 / +0.0489 / +0.0238 | +0.0922 / +0.0231 / +0.0058 | 0.0187 | +0.2066 / +0.0214 / +0.0057 |

![Empirical and fitted rate curves with paired article uncertainty](squeeze.png)

[E] In the historical three-rate series, the two-bit comparison changes quantizer family, some predictive arms use feedback, and the four-bit format has 32-channel groups. The historical estimates describe complete operating points. The development replay isolates stateless prediction at each width on a common codec. The first 64 fresh WP1 articles provide a separate two-width factorial check under the actually registered formats, including the rotated three-bit method. [Historical configurations](../../phase6/quality/REPORT.md) · [WP1 factorial](../frontier/REPORT.md)

| Model | Controlled 2 / 3 / 4-bit gain and paired 95% intervals, nats | Fresh 3 / 4-bit gain and paired 95% intervals, nats |
|---|---|---|
| OLMoE | +0.1823 [+0.1017, +0.2881] / +0.0688 [+0.0217, +0.1190] / +0.0196 [+0.0024, +0.0359] | +0.0411 [+0.0213, +0.0598] / +0.0135 [+0.0025, +0.0247] |
| Granite | +0.0846 [+0.0287, +0.1463] / +0.0489 [+0.0053, +0.0871] / +0.0238 [-0.0190, +0.0623] | +0.0107 [-0.0088, +0.0301] / +0.0268 [+0.0160, +0.0380] |

[E] The tables below evaluate two assumptions separately. Excess loss uses the identical development FP8-dispatch, uncompressed grouped-BF16 return reference. Explained energy equals one minus the ratio of encoder-innovation energy to unpredicted-signal energy on each predictor trajectory. Changed routes are relative to grouped BF16 on both legs. A direct squared-error saving weights every channel equally. Log-loss curvature weights errors according to the downstream logits.

| Model | Ordinary excess NLL, 2 / 3 / 4 | Predictive excess NLL, 2 / 3 / 4 | Explained energy, 2 / 3 / 4 | Direct return-SSE reduction per target, 2 / 3 / 4 |
|---|---|---|---|---|
| OLMoE | +0.2756 / +0.0780 / +0.0241 | +0.0933 / +0.0093 / +0.0044 | +0.690 / +0.673 / +0.669 | +2.4205 / +0.7987 / +0.2101 |
| Granite | +0.3596 / +0.0892 / +0.0308 | +0.2750 / +0.0402 / +0.0070 | +0.988 / +0.989 / +0.988 | +6023.0308 / +2287.4916 / +1042.3216 |

[E] On OLMoE, the measured gain at the next width minus one quarter of the previous gain was +0.0232 [-0.0355, +0.0856], +0.0024 [-0.0137, +0.0195] nat for 2→3 and 3→4 respectively. The energy-adjusted rate model had residuals -0.0061 / +0.0228 / +0.0082 nat across the three rates. These diagnostics identify where the proposed scaling is inaccurate or weakly resolved.

[E] On Granite, the measured gain at the next width minus one quarter of the previous gain was +0.0278 [-0.0152, +0.0657], +0.0116 [-0.0328, +0.0501] nat for 2→3 and 3→4 respectively. The energy-adjusted rate model had residuals -0.0076 / +0.0258 / +0.0181 nat across the three rates. These diagnostics identify where the proposed scaling is inaccurate or weakly resolved.

[E] The fresh Granite results challenge a simple bit-count explanation. Prediction gained 0.0107 nat at three bits and 0.0268 at four. The observed four-bit gain exceeded one quarter of the three-bit gain by 0.0241 nat, nominal paired 95% [+0.0119, +0.0362]. The registered three-bit transform differs from the four-bit transform. This reversal limits generalization from the controlled development curve to a codec chosen for use.

## What a 10% endpoint mismatch did to OLMoE

[E] On 12 historical development articles and 564 targets, adding a deterministic receiver-only discrepancy of 10% of the predictor RMS increased NLL by +0.1604 [+0.0996, +0.2143] nat. Every target satisfies the exact logit identity. The signed linear term contributed -0.0933 [-0.1679, -0.0217] nat and the nonnegative KL term contributed +0.2537 [+0.2171, +0.2911] nat. The two terms sum on every individual article before averaging. This explains the observed loss numerically. A route flip and a continuous hidden-state change can occur together, so the replay cannot identify a causal percentage attributable to either. [Matched raw hidden-state and router observations](mismatch.json) · [Intervention design](MISMATCH_DESIGN.md)

| Layer | Relative disagreement after block | Changed top-k sets | Endpoint disagreement / quantization-innovation RMS |
|---:|---:|---:|---:|
| 1 | 2.41% | 0.00% | 0.201 |
| 4 | 9.80% | 42.71% | 1.720 |
| 8 | 10.27% | 55.73% | 0.108 |
| 12 | 11.11% | 43.23% | 0.171 |
| 16 | 33.39% | 51.22% | 0.227 |

![Hidden-stream and top-k trajectory changes under receiver-only perturbation](mismatch.png)

## Repayment after intervening nonlinear layers

[D] If a past error $e$ arrives at the later repayment layer as $Te$, a gain-$a$ correction along the original direction leaves $(T-aI)e$. Whether this helps depends on alignment in the downstream loss curvature. Residual addition alone cannot ensure that alignment survives normalization, attention, expert computation or a gate switch. The local ledger keeps the original error direction. [Transport derivation and two-leg threshold proposition](THEORY.md)

[E] The 24-position, 16-layer OLMoE replay recorded 1,156 next-layer reads and 1,655 reads with unlimited retention. The one-layer cap retained 84.3% of unlimited direct-error cancellation. Increasing the cap from one to two retained 97.2%. The one-layer-minus-unlimited live difference was −0.0058 [−0.0579, +0.0578] nat on 12 articles. Access to older entries changes the opportunity for repayment; these live data provide weak resolution of the marginal task benefit. [Actual per-layer visits and energies](../../phase4/attribution_results/delay_trace.json) · [Earlier paired live results](../../phase4/attribution.md)

[F] The mechanism measurements are complete. The tested distributions constrain these approximations. End-to-end quality, endpoint parity and bytes each have their own measurements. Rebuild this report and the two figures after running the commands in the phase report. [Computation](squeeze.py) · [Figures](figures.py)
