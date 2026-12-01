"""Report the post-hoc development-only diagnostic separately from the sealed transfer."""
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from environment4 import read,save,HERE4
from granite_diagnostic import OUT,ROLES
from granite_prepare import RESULT

def main():
    d=read(OUT/"summary.json");roles=d["roles"];channel=read(OUT/"channel.json")["layers"]
    docs=read(OUT/"plan.json")["docs"];n=np.array([len(x["ids"])-1 for x in docs])
    draw=np.random.default_rng(41034).integers(len(n),size=(16000,len(n)))
    arms=[*ROLES,"mean_except_layer5","mean_only_layer5"]
    records={k:read(OUT/(k+".json"))["items"] for k in arms}
    ll={k:np.array([v["nll_sum"] for v in r]) for k,r in records.items()}
    for k,v in records.items():assert [i["id"] for i in v]==[i["id"] for i in docs]
    routes={k:np.array([i["layer_changed"] for i in r]).sum(0)/(n+1).sum() for k,r in records.items()}
    def contrast(a,b):
        v=ll[a]-ll[b];bs=v[draw].sum(1)/n[draw].sum(1)
        return dict(delta=float(v.sum()/n.sum()),paired95=np.quantile(bs,[.025,.975]).tolist())
    comparisons={k+" minus plain":contrast(k,"plain") for k in arms}
    comparisons["mean minus mean_except_layer5"]=contrast("mean","mean_except_layer5")
    comparisons["mean_dual minus dual"]=contrast("mean_dual","dual")
    save(OUT/"layer5_contrasts.json",dict(contrasts=comparisons,source="12 previously used development articles",seed=41034,resamples=16000))
    labels={"native":"native BF16","plain":"ordinary fitted","dual":"fitted dual","mean":"mean stateless","mean_cr":"mean + CR",
      "mean_dual":"mean + dual","shared":"shared32 stateless","mean_except_layer5":"mean except layer 5","mean_only_layer5":"mean only at layer 5"}
    sealed=read(RESULT/"paired_companions.json")["contrasts"]
    def frozen_pair(a,b):
        x=sealed[a+" minus "+b];lo,hi=x["paired95"]
        return f"{x['nll']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    def ci(x):return f"{x['delta']:+.3f} [{x['paired95'][0]:+.3f}, {x['paired95'][1]:+.3f}]"
    lines=["# Granite transfer · Development-only mechanism diagnostic","",
        f"[F] This follow-up was prompted by the frozen mean-predictor/dual-EMA transfer failure. All additional forwards used the 12 previously used development articles ({sum(n):,} next-token targets). We froze the existing fitted codec and proxy weights. The layer interventions followed inspection of the development routing jump and the fit-only mean tensors. The bootstrap is paired by article, with 16,000 draws and exploratory 95% intervals. [Diagnostic plan](granite_results/posthoc_dev/plan.json) · [Layer intervention plan](granite_results/posthoc_dev/layer5_plan.json)","",
        "## Full-model outcomes","","| Arm | NLL | PPL | NLL minus fitted plain [95%] | Next-token accuracy | Top-8 changed at L5 | Top-8 changed at L6 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k in arms:
        l=ll[k].sum()/n.sum();acc=sum(i["correct"] for i in records[k])/n.sum()
        lines.append(f"| {labels[k]} | {l:.3f} | {math.exp(l):.2f} | {ci(comparisons[k+' minus plain'])} | {acc:.1%} | {routes[k][5]:.1%} | {routes[k][6]:.1%} |")
    lines+=["",f"[E] Mean prediction with a stateless codec changed NLL by {ci(comparisons['mean minus plain'])} nat/token. The corresponding comparison with matched dual histories was {ci(comparisons['mean_dual minus dual'])}. The failure reproduced with an empty history and persisted with both feedback rules. The layer-5-only intervention versus plain was {ci(comparisons['mean_only_layer5 minus plain'])}. Enabling mean at all other layers versus plain was {ci(comparisons['mean_except_layer5 minus plain'])}. Under these schedules, enabling the mean at layer 5 alone was sufficient to reproduce a large penalty. Removing it there eliminated the observed large penalty. The evidence pertains to this checkpoint and these previously inspected articles.","",
        "![Granite routing by layer and paired development loss contrasts](granite_results/posthoc_dev/layer5.png)","",
        "## Which coordinates dominated the squared-error metric","","[E] The two layers with the largest absolute fit-only mean coefficients were selected for a common-input replay. All codecs saw the same grouped BF16 trajectory. The far-right column aggregates the other 31 coordinates in the same 32-coordinate quantization group. Ratios smaller than one indicate lower squared reconstruction error than the ordinary fitted codec. [Per-region sums, counts and exposure strata](granite_results/posthoc_dev/channel.json)","",
        "| Layer | Expert with largest fit mean | Channel | Fitted mean | Mean energy in channel | Predictor | Extreme channel SSE ratio | Other groups SSE ratio | Same-group neighbor SSE ratio |","|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for l in ("5","23"):
        row=channel[l];b=row["arms"]["plain"]["all"]
        for name in ("mean","shared32"):
            x=row["arms"][name]["all"];s=lambda reg:x[reg]["sse"]/b[reg]["sse"]
            lines.append(f"| {l} | {row['expert']} | {row['channel']} | {row['mean']:+.0f} | {row['fraction_mean_energy']:.2%} | {name} | {s('extreme'):.4f} | {s('other_groups'):.4f} | {s('neighbors'):.4f} |")
    quart=read(OUT/"channel_quartiles.json")["layers"]["5"]
    lines+=["","## Low-energy returns at layer 5","",
        "[E] The four strata below use the same true remote sender sums and the same source-RMS cut points for every codec in a grouped-BF16 replay at zero-based layer 5. Dividing each stratum’s squared reconstruction error by its own true signal energy exposes errors that receive little weight in a global SSE. All three codecs use the same 400-byte packet format. [Fixed-trajectory stratified counts and squared errors](granite_results/posthoc_dev/channel_quartiles.json)","",
        "| Source RMS quartile | Remote packets | Packets including expert 4 | Fitted ordinary error/energy | Mean error/energy | Shared32 error/energy |",
        "|---|---:|---:|---:|---:|---:|"]
    for k in range(1,5):
        cell=f"quartile{k}"
        def ratio(arm):
            region=quart["arms"][arm][cell]
            return sum(v["sse"] for v in region.values())/sum(v["energy"] for v in region.values())
        packets=quart["arms"]["plain"][cell]["extreme"]["n"]
        exposure=quart["arms"]["plain"][cell+"_exposed"]["extreme"]["n"]
        lines.append(f"| {k} | {packets:,} | {exposure} | {ratio('plain'):.5g} | {ratio('mean'):.5g} | {ratio('shared32'):.5g} |")
    def exposed_share(arm):
        a=quart["arms"][arm]
        return sum(v["sse"] for v in a["quartile1_exposed"].values())/sum(v["sse"] for v in a["quartile1"].values())
    lines+=["",f"[E] Only {quart['arms']['plain']['quartile1_exposed']['extreme']['n']} packets in the quietest quartile included expert 4 on that sender. They contributed {exposed_share('mean'):.2%} of mean-predicted squared error in that quartile versus {exposed_share('plain'):.2%} with ordinary fitted coding.",
            "","[H] The expert-specific mean can overshoot an unusually small return from a high-amplitude expert. Coding the difference at two bits can leave a large error relative to a quiet message. The layer switch directly tests a cause of model loss. A causal split between individual channels or expert identities would require a different intervention."]
    lines+=["","[E] In the fixed-input replay, the exceptional coordinate represented only %.3f%% of the ordinary codec’s layer-23 squared error. Its ratio therefore has a small denominator. Error outside an extreme coordinate matters because the router and later layers read the complete vector."%(100*channel["23"]["arms"]["plain"]["all"]["extreme"]["sse"]/sum(v["sse"] for v in channel["23"]["arms"]["plain"]["all"].values()))]
    lines+=["","## Numerical and information-flow checks","",
        f"[E] Across the {roles['mean']['nscales']:,} coded groups in the mean-stateless run, all scales, offsets, reconstructions and output logits were finite. Zero-scale nonconstant groups totaled {sum(v.get('zero_nonconstant',0) for v in roles.values())} across the diagnostic codec arms. Reconstructions obtained from the packet codes and FP16 slope/intercept agreed exactly with the codec output. The code extraction helper is shared. Independent per-slot recomputation of sender-scoped, gate-weighted means agreed exactly with the two endpoints in all three mean arms. Stored INT8-state group scales were finite. Fully independent route and return-budget recounts for the original sealed transfer are in its report. [All diagnostic numbers](granite_results/posthoc_dev/summary.json)","",
        f"[E] The overall direct squared error divided by live target energy was {roles['plain']['direct_to_source']:.5f} for ordinary fitted and {roles['mean']['direct_to_source']:.5f} for mean stateless. The live inputs can diverge between arms. The fixed-input channel comparison above removes that confound for local reconstruction. Each metric weights different aspects of the signal. A smaller sum of squared errors and exact endpoint agreement can coexist with a larger language-model loss.","",
        f"[E] The already scored frozen shared32 arms also allow a matched temporal comparison. On the original 32-article transfer, primary minus shared32 dual had ΔNLL {frozen_pair('primary','predict_dual')}, and primary minus shared32 stateless had {frozen_pair('primary','predict_stateless')}. Shared32 stateless minus rotated ordinary had {frozen_pair('predict_stateless','ordinary')}. These supplementary exploratory contrasts reuse the frozen forwards. Every new intervention in this addendum uses development documents only. [Frozen companion contrasts](granite_results/paired_companions.json)","",
        "## Reproduce","","[F] Run the following after producing the fit and development inputs and the separately sealed transfer.",""," ```sh".lstrip(),
        "export PYTHONDONTWRITEBYTECODE=1 GRANITE_THREADS=1",'py="$HOME/Library/Caches/errorledger-env/bin/python"','"$py" phase4/granite_companions.py','"$py" phase4/granite_diagnostic.py','"$py" phase4/granite_channel.py','"$py" phase4/granite_layer5.py','"$py" phase4/granite_channel.py --quartiles','"$py" phase4/granite_diag_report.py','"$py" phase4/granite_addendum.py',"```"]
    # Kept separate from the hashed transfer protocol, code and original report.
    (HERE4/"granite_addendum.md").write_text("\n".join(lines)+"\n")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.3),layout="constrained",gridspec_kw={"width_ratios":[1.35,1.]})
    names=["plain","mean","mean_except_layer5","mean_only_layer5"];colors=["#334c6c","#b74a26","#327461","#9c7342"]
    for k,color in zip(names,colors):
        ax.plot(np.arange(24),routes[k]*100,color=color,linewidth=1.65,marker=".",label=labels[k])
    ax.axvline(5,color="0.45",linestyle=":",linewidth=1)
    ax.set(xlabel="MoE layer (zero-based)",ylabel="Top-8 sets changed vs. native (%)",xlim=(-.5,23.5),ylim=(0,101))
    ax.legend(frameon=False,fontsize=8,loc="lower right",ncol=2);ax.set_title("Live routing",loc="left")
    for i,k in enumerate(names[1:]):
        c=comparisons[k+" minus plain"];point=c["delta"];lo,hi=c["paired95"]
        bx.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt="o",color=colors[i+1],capsize=4)
    bx.axvline(0,ls=":",c="0.45");bx.set(yticks=range(3),yticklabels=[labels[k] for k in names[1:]],xlabel="NLL minus fitted ordinary (nat/token)",ylim=(2.5,-.5))
    bx.set_title("Paired effects on 12 development articles",loc="left")
    for axis in (ax,bx):axis.spines[["top","right"]].set_visible(False);axis.grid(axis="x",alpha=.2)
    fig.savefig(OUT/"layer5.png",dpi=170);plt.close(fig)
if __name__=="__main__":main()
