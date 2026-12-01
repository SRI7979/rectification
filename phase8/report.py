"""Assemble the terminal report and manuscript from released two-model measurements."""
from pathlib import Path
import collections
import json
import math
H=Path(__file__).resolve().parent
MODELS=("olmoe","granite")
NAMES=dict(olmoe="OLMoE",granite="Granite")
def read(p):return json.loads(p.read_text())
def write(path,s):
    s=s.strip()+"\n"
    if path.exists() and path.read_text()!=s:raise ValueError(f"Existing report differs: {path}")
    path.write_text(s)
def summarize():
    confirm=read(H/"results/confirm.json")["models"];rob=read(H/"results/robust.json")["models"]
    dev={m:read(H/"design/selection"/(m+".json")) for m in MODELS}
    timings={m:read(H/"metal/results/final"/m/"aggregate-n1024.json") for m in MODELS}
    quality=all(confirm[m]["endpoints"][k]["passed"] for m in MODELS for k in ("primary_nll","primary_cost"))
    fast=all(timings[m]["passed"] for m in MODELS)
    strength="Strong-success criteria passed." if quality and fast else "The strong-success criteria were missed."
    headline=("Both finalists saved at least 10% of total bytes versus joint FP8. Neither met the preregistered quality margin."
              if all(confirm[m]["endpoints"]["primary_cost"]["passed"] and not confirm[m]["endpoints"]["primary_nll"]["passed"] for m in MODELS)
              else ("Both models met the preregistered quality and byte thresholds." if quality else "The two-model quality and byte test failed."))
    intro=(f"**[E] {headline} {strength}** "
           "The frozen OLMoE schedule used route-weighted expert means on three layers. Granite selected an ordinary mixed-precision schedule. "
           "Both finalist codecs took longer than joint FP8 in the preregistered Apple M4 device test. "
           "All quality tests used actual downstream routing on pretrained models.")
    mat=["| Model / finalist | Fresh articles · targets | Excess NLL vs FP8 | Upper t · bootstrap | Total bytes saved (paired 95% interval) | Quality · bytes |",
         "|---|---:|---:|---:|---:|---|"]
    ordinary=[];timegrid=["| Model | Primary | Finalist | Matched ordinary | Paired difference · upper 95% |","|---|---:|---:|---:|---:|"];robgrid=["| Model | Additional panel | Articles · targets | ΔNLL vs primary | ΔNLL vs ordinary | Bytes saved vs primary |","|---|---|---:|---:|---:|---:|"]
    for m in MODELS:
        s=confirm[m];f=s["roles"]["finalist"];stat=s["endpoints"];r=stat["primary_nll"]
        q=s["paired"]["primary"]["fraction_bytes_saved"];lo,hi=q["ci95"];v=s["arms"][f]
        pf=lambda x:"pass" if x else "fail"
        mat.append(f'| {NAMES[m]} / {f} | {s["articles"]:,} · {v["targets"]:,} | {r["estimate"]:+.5f} | {r["upper_t"]:+.5f} · {r["upper_article_bootstrap"]:+.5f} | {100*q["estimate"]:.2f}% ({100*lo:.2f}, {100*hi:.2f}%) | {pf(r["passed"])} · {pf(stat["primary_cost"]["passed"])} |')
        o=stat["ordinary_nll"];oc=stat["ordinary_cost"];oz=s["paired"]["ordinary"]["nll"]["ci95"]
        ordinary.append(f'- **{NAMES[m]}.** [E] Finalist minus matched ordinary loss was {o["estimate"]:+.5f} nat/token (paired 95% interval {oz[0]:+.5f} to {oz[1]:+.5f}). The superiority upper bounds were {o["upper_t"]:+.5f} and {o["upper_article_bootstrap"]:+.5f}. The matched-cost gate recorded {pf(oc["passed"])}. '+("The winner and its control are the same frozen policy." if f==s["roles"]["ordinary"] else ("The matched comparison supports a quality benefit from the route-only predictor on this panel." if o["passed"] and oc["passed"] else "The registered comparison did not establish a quality gain attributable to the route-only predictor.")))
        t=timings[m];v=t["weighted_p50_us"];dif=t["differences"]["finalist_minus_primary"]
        timegrid.append(f'| {NAMES[m]} | {v[0][0]:,.1f} | {v[1][0]:,.1f} | {v[2][0]:,.1f} | {dif["median_us"]:+.1f} · {dif["upper95_us"]:+.1f} |')
        for g,name in [("wiki512","WikiText, 512"),("wiki2048","WikiText, 2,048"),("python","CPython source")]:
            u=rob[m][g];p=u["paired"]["primary"];o=u["paired"]["ordinary"]
            robgrid.append(f'| {NAMES[m]} | {name} | {u["articles"]} · {u["arms"][f]["targets"]:,} | {p["nll"]["estimate"]:+.5f} | {o["nll"]["estimate"]:+.5f} | {100*p["fraction_bytes_saved"]["estimate"]:.2f}% |')
    return intro,"\n".join(mat),"\n\n".join(ordinary),"\n".join(timegrid),"\n".join(robgrid)
def main():
    intro,main,ordinary,times,rob=summarize()
    report=f"""# Rectification · Phase 8

{intro} [Fresh paired estimates](results/confirm.json) · [Frozen comparison](design/confirm-lock.json)

{main}

[D] Lower loss is better. Both upper limits must be below ln(1.005) = 0.00498754 nat/token. The byte endpoint tests whether the upper limits on finalist bytes minus 0.90 times primary bytes per target are at most zero. Each architecture had one finalist. The unit of resampling was a whole article. The nominal 95% intervals describe effect size. The confirmatory one-sided limits use α=0.00625. [All endpoints, accuracy, logit and routing metrics](paper/CONFIRM_TABLES.md)

{ordinary}

[F] Claim labels mark facts [F], derivations [D], empirical results [E] and hypotheses [H]. [H] The preregistered claim was noninferior loss with at least 10% fewer bytes on both architectures.

## What development selected

- [E] None of the joint NVFP4-style, MXFP4-style and INT4 baselines fell within the development point margin of joint FP8. The closest was NVFP4-style on both models, at +0.02235 and +0.05602 nat/token, respectively. All eight step-1 controls have complete packet and native timing measurements. [Baseline table](codec/BASELINES.md)
- [E] Fitted-index rANS saved 1.27% on OLMoE and 0.70% on Granite. Replacing fitted scales with fixed layer steps saved 14.80% and 15.58% of end-to-end development bytes against the uncoded four-bit predictor, including tables. The fixed-step losses rose to 4.1980 and 3.7980, respectively, and the encoded path was slower. The entropy treatment failed. [Emitted lengths, empirical entropies, and controls](schedules/README.md) · [Native E2 test](metal/entropy_gate.json)
- [E] Selective shared-rank prediction removed 75.4% and 91.6% of the matrix MACs in the same-format S2 test. It retained 41.4% and 82.9% of the full predictor’s development loss gain over ordinary. These ratios use only 12 articles per model. Local distortion guided the fixed schedules. Full-model development NLL selected each finalist. [Development records](schedules/results)
- [F] OLMoE R1 has 11 FP8/FP8 layers, one FP8/fitted-four layer and four NVFP4-style/fitted-four layers. Three of the latter predict from gate-weighted calibrated expert means. Granite A1 uses FP8 dispatch in all 24 layers, fitted four-bit ordinary return in 12 and FP8 return in 12. Neither finalist stores an interlayer error ledger. [OLMoE selection](design/selection/olmoe.json) · [Granite selection](design/selection/granite.json)

## Measured M4 latency

[E] Layer-traffic-weighted median device time in microseconds per 1,024 remote message pairs follows. Matched rounds compare both complete legs on identical replay routes.

{times}

[F] The timing includes packed code, scales, both prediction endpoints when active, reconstruction and combine. Host-synchronized timing, 8/96-message results, numerical parity and raw trials are archived. The route-only implementation reconstructed a retained dispatch view even though its algebra needs only expert IDs and gates. This is a measured implementation cost. No physical interconnect was involved. [Raw M4 timings](metal/results/final) · [Protocol](metal/PROTOCOL.md)

## Robustness after confirmation

{rob}

[E] Four and two articles at each context length provide descriptive sensitivity checks. The 12 Python source files evaluate teacher-forced source likelihood. Granite retokenizes the same source excerpts, which can produce different token counts. These panels have no confirmatory margin. [Detailed intervals and secondary metrics](paper/ROBUST_TABLES.md)

## Decisions and release

- [F] V1.5 development ends here. The two-leg byte threshold, implementation, native latency and complete fresh outcomes are available for external checking. [Exact threshold](paper/BYTE_THRESHOLD.md) · [Pareto plot](paper/figures/pareto.png) · [Paired quality effects](paper/figures/paired_confirmation.png)
- [E] The release supports a reproducible quality-and-mechanism study, including its negative results. A local Apple GPU codec latency, a CPU quality simulation and vLLM fake quantization each answer a different question. Physical NVIDIA performance and DeepSeek-V2-Lite were deferred. The vLLM release includes an upstream Model Optimizer hook control and an opt-in backend-specific grouped finalist adapter. Both passed local contract and CPU tests. GPU execution remains unverified. [Public evaluation](open/vllm/README.md) · [Hardware handoff](open/DEFERRED.md)
- [F] The candidate budget was eight IDs per architecture, the two models used untouched title panels, and no earlier confirmatory test was reopened. The release was assembled locally for distribution. [One-command reproduction](REPRODUCE.md) · [Technical audit](paper/AUDIT_GUIDE.md) · [AI assistance and verification](paper/AI_USE.md) · [Novelty review](paper/NOVELTY.md)
"""
    write(H/"REPORT.md",report)
    title="# Every Bit Counts\n\n## Two-leg expert-parallel communication on pretrained mixture-of-experts models\n\n"
    intro7="""## The earlier confirmatory result

[E] Phase 7 reported that on 488 fresh OLMoE articles, FP8 dispatch plus predictive four-bit return with feedback saved 22.1% total bytes at +0.00461 nat/token excess loss against joint FP8. The t and bootstrap upper limits were +0.00782 and +0.00778, above the +0.00499 margin. The matched ordinary comparison favored prediction plus feedback by 0.01939 nat/token. Feedback added no measurable benefit over stateless prediction at four bits. These are the published Phase 7 values. [Sealed prior report](../../phase7/REPORT.md)

## The final prospective experiment

[F] Phase 8 retained both pretrained architectures, eight virtual owners and dynamic routing throughout every perturbed forward. The search compared real floating four-bit joint controls, lossless entropy coding, fixed-step entropy coding, static layer schedules and selective prediction. The decision rule elected the lowest development loss among realized policies saving at least 10% of full packet bytes. It allowed ordinary policies to win. Joint FP8 remained the primary on both architectures. No Phase 7 article or unused reserved Phase 7 article was eligible for the fresh confirmation panels. [Registration](../design/PROTOCOL.md) · [Selection](../design/confirm-lock.json)

"""
    body=report.split("# Rectification · Phase 8\n\n",1)[1]
    import re
    body=re.sub(r'\]\((?!https?://)([^)]+)\)',lambda m:'](../'+m[1]+')',body)
    body=body.replace("**;**","**").replace("**.**","**")
    write(H/"paper/Every_Bit_Counts.md",title+intro7+body)
if __name__=="__main__":main()
