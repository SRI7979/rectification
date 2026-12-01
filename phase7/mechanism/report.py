"""Write the mechanism results from the measured titles, mismatch interventions and rate diagnostics."""
import json
from pathlib import Path

H=Path(__file__).resolve().parent


def read(p):return json.loads((H/p).read_text())


def arr(x,places=4):
    return " / ".join(f"{v:+.{places}f}" for v in x)


def ci(x):
    return f"[{x[0]:+.4f}, {x[1]:+.4f}]"


def main():
    s=read("squeeze.json")["results"]
    mis=read("mismatch.json")["summary"]
    text=["# WP5 · Mechanisms of predictive and temporal compensation",
          "[F] This is a descriptive test of a mechanism on frozen pretrained models. Each width comparison pairs the same articles. The architectures share some titles and are fitted separately. Article resampling preserves each model’s paired observations. Phase 7’s 12-article controlled development replay holds the affine quantizer, 64-channel groups, identity transform, FP8 dispatch, rank-32 predictor and empty temporal state fixed. Six arms vary only bit width and presence of prediction. Each pass routes its own perturbed outputs. Grouped BF16 and joint FP8 reproduce their archived development controls per article. [Design and proof](THEORY.md) · [Replay](matched.py) · [Raw batches](matched)",
          "## Does an extra bit quarter the benefit?",
          "[D] Fit a nonnegative coefficient $A$ to $B_b=A4^{2-b}$, where $B_b$ is ordinary minus predictive loss. Positive values favor prediction. The model approximates task loss locally under small errors, stable routing and sufficiently centered and isotropic innovations. The rate-specific paired bootstrap intervals reflect article variability. The three rates supply three points on a curve, so measures of fit alone convey little about extrapolation. [Estimator](squeeze.py) · [Rate-by-rate estimates, uncertainty and hashes](squeeze.json)",
          "| Model and comparisons | Articles | Observed gain at 2 / 3 / 4 bits, nats | Fitted gain at 2 / 3 / 4 bits | RMSE, nats | Held-one-width-out predictions |\n|---|---:|---|---|---:|---|"]
    for m in ("olmoe","granite"):
        for key,label in [("history","Phase 6"),("matched","matched development")]:
            a=s[m][key]
            text[-1]+=f"\n| {'OLMoE' if m=='olmoe' else 'Granite'} · {label} | {a['n_articles']} | {arr(a['benefit_nats'])} | {arr(a['predicted'])} | {a['RMSE']:.4f} | {arr(a['leave_one_width_out'])} |"
    text.extend(["![Empirical and fitted rate curves with paired article uncertainty](squeeze.png)",
                 "[E] In the historical three-rate series, the two-bit comparison changes quantizer family, some predictive arms use feedback, and the four-bit format has 32-channel groups. The historical estimates describe complete operating points. The development replay isolates stateless prediction at each width on a common codec. The first 64 fresh WP1 articles provide a separate two-width factorial check under the actually registered formats, including the rotated three-bit method. [Historical configurations](../../phase6/quality/REPORT.md) · [WP1 factorial](../frontier/REPORT.md)",
                 "| Model | Controlled 2 / 3 / 4-bit gain and paired 95% intervals, nats | Fresh 3 / 4-bit gain and paired 95% intervals, nats |\n|---|---|---|"])
    for m in ("olmoe","granite"):
        def display(k):
            a=s[m][k];return " / ".join(f"{v:+.4f} {ci(w)}" for v,w in zip(a["benefit_nats"],a["benefit_article_CI95"]))
        label="OLMoE" if m=="olmoe" else "Granite"
        text[-1]+=f"\n| {label} | {display('matched')} | {display('wp1')} |"
    text.extend(["[E] The tables below evaluate two assumptions separately. Excess loss uses the identical development FP8-dispatch, uncompressed grouped-BF16 return reference. Explained energy equals one minus the ratio of encoder-innovation energy to unpredicted-signal energy on each predictor trajectory. Changed routes are relative to grouped BF16 on both legs. A direct squared-error saving weights every channel equally. Log-loss curvature weights errors according to the downstream logits.",
                 "| Model | Ordinary excess NLL, 2 / 3 / 4 | Predictive excess NLL, 2 / 3 / 4 | Explained energy, 2 / 3 / 4 | Direct return-SSE reduction per target, 2 / 3 / 4 |\n|---|---|---|---|---|"])
    for m in ("olmoe","granite"):
        a=s[m]["matched"]
        label="OLMoE" if m=="olmoe" else "Granite"
        text[-1]+=f"\n| {label} | {arr(a['ordinary_excess_nll_fit']['observed'])} | {arr(a['predictive_excess_nll_fit']['observed'])} | {arr(a['uncentered_explained_signal_fraction'],3)} | {arr(a['return_SSE_reduction_per_target'])} |"
    for m in ("olmoe","granite"):
        a=s[m]["matched"]
        vals=", ".join(f"{d:+.4f} {ci(c)}" for d,c in zip(a["adjacent_excess_over_fourfold"],a["adjacent_excess_CI95"]))
        label="OLMoE" if m=="olmoe" else "Granite"
        text.append(f"[E] On {label}, the measured gain at the next width minus one quarter of the previous gain was {vals} nat for 2→3 and 3→4 respectively. The energy-adjusted rate model had residuals {arr(a['explained_energy_fourfold_fit']['errors'])} nat across the three rates. These diagnostics identify where the proposed scaling is inaccurate or weakly resolved.")
    g=s["granite"]["wp1"]
    text.append(f"[E] The fresh Granite results challenge a simple bit-count explanation. Prediction gained {g['benefit_nats'][0]:.4f} nat at three bits and {g['benefit_nats'][1]:.4f} at four. The observed four-bit gain exceeded one quarter of the three-bit gain by {g['adjacent_excess_over_fourfold'][0]:.4f} nat, nominal paired 95% {ci(g['adjacent_excess_CI95'][0])}. The registered three-bit transform differs from the four-bit transform. This reversal limits generalization from the controlled development curve to a codec chosen for use.")
    c=mis["ce"];layers=mis["layers"]
    def show(k):return f"{c[k]['point']:+.4f} {ci(c[k]['paired_bootstrap95'])}"
    text.extend(["## What a 10% endpoint mismatch did to OLMoE",
                 f"[E] On {mis['articles']} historical development articles and {mis['targets']} targets, adding a deterministic receiver-only discrepancy of 10% of the predictor RMS increased NLL by {show('loss_delta')} nat. Every target satisfies the exact logit identity. The signed linear term contributed {show('linear')} nat and the nonnegative KL term contributed {show('kl')} nat. The two terms sum on every individual article before averaging. This explains the observed loss numerically. A route flip and a continuous hidden-state change can occur together, so the replay cannot identify a causal percentage attributable to either. [Matched raw hidden-state and router observations](mismatch.json) · [Intervention design](MISMATCH_DESIGN.md)",
                 "| Layer | Relative disagreement after block | Changed top-k sets | Endpoint disagreement / quantization-innovation RMS |\n|---:|---:|---:|---:|"])
    for i in [0,3,7,11,15]:
        l=layers[i]
        text[-1]+=f"\n| {i+1} | {100*l['block_output_relative_rms']:.2f}% | {100*l['changed_topk_fraction']:.2f}% | {l['mismatch_to_innovation_rms']:.3f} |"
    text.extend(["![Hidden-stream and top-k trajectory changes under receiver-only perturbation](mismatch.png)",
                 "## Repayment after intervening nonlinear layers",
                 "[D] If a past error $e$ arrives at the later repayment layer as $Te$, a gain-$a$ correction along the original direction leaves $(T-aI)e$. Whether this helps depends on alignment in the downstream loss curvature. Residual addition alone cannot ensure that alignment survives normalization, attention, expert computation or a gate switch. The local ledger keeps the original error direction. [Transport derivation and two-leg threshold proposition](THEORY.md)",
                 "[E] The 24-position, 16-layer OLMoE replay recorded 1,156 next-layer reads and 1,655 reads with unlimited retention. The one-layer cap retained 84.3% of unlimited direct-error cancellation. Increasing the cap from one to two retained 97.2%. The one-layer-minus-unlimited live difference was −0.0058 [−0.0579, +0.0578] nat on 12 articles. Access to older entries changes the opportunity for repayment; these live data provide weak resolution of the marginal task benefit. [Actual per-layer visits and energies](../../phase4/attribution_results/delay_trace.json) · [Earlier paired live results](../../phase4/attribution.md)",
                 "[F] The mechanism measurements are complete. The tested distributions constrain these approximations. End-to-end quality, endpoint parity and bytes each have their own measurements. Rebuild this report and the two figures after running the commands in the phase report. [Computation](squeeze.py) · [Figures](figures.py)"])
    (H/"REPORT.md").write_text("\n\n".join(text)+"\n")


if __name__=="__main__":main()
