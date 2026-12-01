"""Summarize the archived decisions and mechanism contrasts after the terminal look."""
import argparse
import math
from describe import audited_records
from model import HERE,METHODS,ROOT,shared

def label(name):
    if name=="fp8_fp8":return "Joint FP8"
    if name=="bf16_grouped":return "Grouped BF16"
    short=name.removeprefix("fp8_")
    method={"ordinary":"Ordinary","cr":"Temporal","pred":"Prediction","pred_cr":"Prediction + temporal"}[short[:-1]]
    return f"{method} {short[-1]}-bit"

def fmt(v):return f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"

def main(n):
    path=HERE.parent/"design/looks"/f"look{n:05d}.json";decision=shared.read(path)
    assert decision["stop"]
    desc=shared.read(HERE/"results/descriptive.json")
    assert desc["decision_sha256"]==shared.filehash(path)
    text=["# WP1 · Does compensation improve on joint FP8 at a lower total byte budget?",
          f"[E] The registered decision was **{decision['outcome']}** at the {n:,}-article look. "+
          {"SUCCESS":f"The selected operating point was **{label(decision['winner']) if decision['winner'] else '—'}**. Every required bound passed on both architectures.",
           "PARTIAL":"Ordinary four-bit qualified on both models. The compensated protocols did not establish all the additional requirements for a new operating point.",
           "FAIL":"Neither ordinary four-bit nor a compensated protocol established the required operating point on both architectures."}[decision["outcome"]]+
          f" [Frozen design](../design/PROTOCOL.md) · [Terminal decision and exact bounds](../design/looks/{path.name})",
          "[F] Each method used its actual routed trajectory. The sample unit was one article, with the original source retokenized for Granite. All configurations were frozen before collecting results. Each candidate had to pass its joint-FP8 quality and byte bounds. Compensated arms also had to beat the matched ordinary codec within the registered byte tolerance; three-bit compensation additionally had to beat ordinary four-bit while using fewer total bytes. A futility stop could retire an arm across both models. Early looks could never declare success. [Complete protocol and multiplicity](../design/PROTOCOL.md)",
          "## All ten protocols on the same 64 articles",
          "[E] The tables and plot below compare exactly the same first 64 independent articles, with one window per model and article. PPL is exp(total token NLL / targets). Accuracy, logit RMSE and changed route sets use teacher-forced positions. RMSE and changed routes reference grouped BF16. Both-leg columns sum actual variable-size dispatch and return buffers per scored target. Dotted lines in the figure connect the nondominated point estimates. Dashed guides are the 20% byte-reduction and 0.5% relative-perplexity targets. [Frontier plot](results/frontier.png) · [Bootstrap estimates](results/descriptive.json)"]
    for model in ["olmoe","granite"]:
        s=desc["studies"][model]
        text.extend([f"### {model.upper() if model=='olmoe' else 'Granite'} · {s['targets']:,} scored targets",
                     "| Protocol | PPL | NLL minus joint FP8 [nominal 95%] | Correct | Logit RMSE | Changed route sets | Dispatch + return KiB/target | Bytes/joint |\n|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name,r in s["methods"].items():
            text[-1]+=f"\n| {label(name)} | {r['ppl'][0]:.3f} | {fmt(r['excess_nll_vs_fp8'])} | {r['accuracy'][0]:.2%} | {r['rmse'][0]:.3f} | {r['changed_routing'][0]:.2%} | {r['total_kib'][0]:.2f} | {r['ratio_bytes_vs_fp8'][0]:.3f} |"
        text.append("[E] The observed frontier in order of increasing bytes was "+", ".join(label(k) for k in s["point_frontier"])+". Nominal uncertainty may change this ranking.")
        text.append("| Matched-rate contrast, ΔNLL [nominal paired 95%] | Three bits | Four bits |\n|---|---:|---:|")
        for k,about in [("pred_without_history","Prediction alone − ordinary"),("history_without_pred","Temporal alone − ordinary"),
                        ("pred_with_history","Adding prediction to temporal"),("history_with_pred","Adding temporal to prediction"),
                        ("both_minus_ordinary","Both − ordinary"),("interaction","Interaction, both − prediction − temporal + ordinary")]:
            text[-1]+=f"\n| {about} | {fmt(s['factorial']['3'][k])} | {fmt(s['factorial']['4'][k])} |"
    text+=["## Registered endpoints on their actual samples",
           "[F] N is the article count for each endpoint, which may differ after prospective futility stops. Positive excess NLL favors joint FP8. The formal test requires the upper bound below ln(1.005). The table gives the fixed-N upper t bound at planned decision size. At an interim futility stop it instead gives the multiplicity-adjusted lower t bound, explicitly marked L. Companion-model retirement carries no independent negative test. The decision JSON retains the bootstrap sensitivity check, every ordinary-comparison endpoint and the sequence of completed batch hashes.",
           "| Model | Protocol | Actual / planned N | State | ΔNLL vs joint | Directional bound | Bytes/joint | Deciding endpoints |\n|---|---|---:|---|---:|---:|---:|---|"]
    for m in ["olmoe","granite"]:
        for k,states in decision["candidates"].items():
            d=states[m];c=d["contrasts"]["excess_nll"]
            final=d["n"]==d["fixed_n"]
            v=c["upper_t"] if final else c["futility_lower_t"]
            text[-1]+=f"\n| {m} | {label(k)} | {d['n']:,} / {d['fixed_n']:,} | {d['state']} | {c['estimate']:+.5f} | {'U' if final else 'L'} {v:+.5f} | {d['bytes_ratio']:.3f} | {', '.join(d['reason']) or '—'} |"
    total={}
    for m in ("olmoe","granite"):
        rows=audited_records(m);total[m]={k:len(v) for k,v in rows.items()}
    text.extend(["## Persistent memory",
         "[D] A q8 history allocates B × L padded token positions, seven non-home sender slots per position, d signed bytes per slot, and d/64 two-byte scales per slot. Capacity is 7BL(d + 2d/64) bytes for either temporal arm. Ordinary and stateless prediction allocate zero history bytes. The table gives the largest completed single-arm allocation for each model. Batch width rounds the longest article token count up to a multiple of eight, matching the scoring entry point. Grouped inputs are padded solely for batch execution, and the wire metrics exclude masked positions. The archive checks the formula against Store.nbytes on a three-position fixture and sums actual BF16 predictor tensor extents across layers.",
         "| Model | q8 B per padded position | Largest padded positions in any temporal-arm batch | Peak persistent q8 per such arm | Static BF16 shared32 parameters per endpoint replica |\n|---|---:|---:|---:|---:|"])
    for m,h in desc["persistent_capacity"].items():
        arms=h["by_arm"]
        peak=max((k for k in arms if METHODS[k].feedback),key=lambda k:arms[k]["peak_q8_state_B"])
        z=arms[peak];param=max(v["static_bf16_predictor_B_per_replica"] for v in arms.values())
        text[-1]+=f"\n| {m} | {z['peak_q8_state_B']//z['peak_padded_positions']:,} | {z['peak_padded_positions']:,} | {z['peak_q8_state_B']:,} B | {param:,} B |"
    text.append("[F] The per-replica parameter payload includes the shared input/output factors, expert matrices and biases. Nonpredictive arms need zero predictor parameters. Each concurrently evaluated compensation arm has its own state; the emulation can share static immutable parameters locally. Independent replicated endpoints would each store the predictor. Scratch for projection, FP8 conversion, grouping, peer packets, logits and model weights is outside these persistent figures. Total process RSS and deployment GPU memory were outside the WP1 measurement. [Memory audit for every arm](results/descriptive.json)")
    text.append(f"[E] The audit verified {sum(sum(v.values()) for v in total.values()):,} model–arm–article observations and reconstructed the dispatch and return costs, identifiers, valid positions and layer counts from each completed record. The plotted intervals are descriptive and pointwise. Two-model conclusions are restricted to this corpus, placement, predictor, quantizer and frozen acceptance rule. Physical link latency and deployment throughput require their own experiment. [Scorer, formats and reproduction](README.md)")
    (HERE/"REPORT.md").write_text("\n\n".join(text)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--look",type=int,required=True);a=p.parse_args();main(a.look)
