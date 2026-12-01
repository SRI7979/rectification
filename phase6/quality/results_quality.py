"""Reconstruct development selection or frozen confirmation from paired article records."""
import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path
import numpy as np
from plan_quality import t_bound,HERE,ROOT,P,MODELS,ARMS,MARGIN,contrast,design,digest,filehash,ordered,parts4,paths,read,t975
from run_quality import save

LABELS={
    "native":"Native BF16","rotated2":"Rotated ordinary 2-bit","predictive2":"Frozen predictive 2-bit",
    "ordinary3":"Wide-group ordinary 3-bit","dual3":"Wide-group dual 3-bit","temporal3":"Wide-group CR 3-bit",
    "stateless3":"Wide-group stateless predictive 3-bit","predictive3":"Wide-group predictive single 3-bit",
    "p3ordinary3":"Phase 3 fitted rotated 3-bit","p3dual3":"Phase 3 fitted rotated 3-bit + dual",
    "p3temporal3":"Phase 3 fitted rotated 3-bit + CR","p3stateless3":"Fitted rotated stateless 3-bit",
    "p3predictive3":"Fitted rotated predictive single 3-bit","fit3":"Small-group fitted 3-bit",
    "fitpredict3":"Small-group fitted predictive single 3-bit","fit4":"Small-group fitted 4-bit",
    "fitpredict4":"Small-group fitted predictive single 4-bit"}
def bootstrap(x,n,draw):
    return np.r_[x.sum()/n.sum(),x[draw].sum(1)/n[draw].sum(1)]
def estimate(r,draw):
    arr=lambda k:np.array([z[k] for z in r])
    x,n=arr("nll_sum"),arr("n")
    return dict(nll=bootstrap(x,n,draw),accuracy=bootstrap(arr("correct"),n,draw),
                rmse=np.sqrt(bootstrap(arr("logit_sse"),arr("logits"),draw)),
                routing=bootstrap(arr("route_changed"),arr("routes"),draw),top1_change=bootstrap(arr("top1_diff"),n,draw))
def interval(values):
    return dict(point=float(values[0]),lower=float(np.quantile(values[1:],.025)),upper=float(np.quantile(values[1:],.975)))
def predictor_storage(model,layers):
    base=ROOT/"phase4"/("prediction_results" if model=="olmoe" else "granite_results")/"models/shared32"
    sizes=[]
    for i in range(layers):
        with (base/f"{i:02}.safetensors").open("rb") as f:
            header=json.loads(f.read(struct.unpack("<Q",f.read(8))[0]))
        assert set(header)=={"U","V","C","b"}
        for tensor in header.values():
            start,end=tensor["data_offsets"]
            assert tensor["dtype"]=="BF16" and end-start==2*math.prod(tensor["shape"])
            sizes.append(end-start)
    return sum(sizes)
def aggregate(m,stage):
    freeze=read(P/"freeze.json")
    cfg=freeze["models"][m]
    dest,_=paths(m,stage)
    names=cfg["arms"] if stage=="confirmation" else sorted({p.name.split("-",1)[-1][:-5] for p in dest.glob("batch000-*.json")})
    docs={k:ordered(m,stage,k) for k in names};n=len(docs["native"]);rng=np.random.default_rng(61048)
    draw=rng.integers(0,n,size=(20000,n),dtype=np.int32);data={k:estimate(rows,draw) for k,rows in docs.items()}
    layers=16 if m=="olmoe" else 24
    predictor_bytes=predictor_storage(m,layers)
    stats={};paired={}
    for k,q in data.items():
        records=docs[k]
        packets=[r["cost"] for r in records if "cost" in r]
        total=lambda key:int(sum(c[key] for c in packets))
        all_tokens=sum(r["n"] for r in records)
        a=ARMS[k];width=2048 if m=="olmoe" else 1024
        w=predictor_bytes if a.prediction else 0
        bits=parts4(a,width)
        sums={**{key:interval(v) for key,v in q.items()},"ppl":interval(np.exp(q["nll"]))}
        state_per_pos=int((2 if a.method=="echo" else int(a.method in ("single","rect")))*7*(width+2*(width//64)))
        dispatch,ret=total("base_dispatch"),total("encoded_bytes")
        bf16_on_same_routes=total("remote")*(16+2*width)
        sums.update(targets=all_tokens,documents=n,packet_bytes=sum(bits) if k!="native" else None,
                    payload_bytes=bits[0] if packets else None,metadata_bytes=bits[1] if packets else None,header_bytes=bits[2] if packets else None,
                    messages=total("remote"),return_bytes=ret,modeled_dispatch_bytes=dispatch,
                    both_legs_bytes=dispatch+ret,return_KiB_per_target=ret/1024/all_tokens,both_legs_KiB_per_target=(dispatch+ret)/1024/all_tokens,
                    same_route_bf16_return_bytes=bf16_on_same_routes,same_route_bf16_dispatch_plus_return_bytes=dispatch+bf16_on_same_routes,
                    return_fraction_saved_vs_same_route_bf16=(1-ret/bf16_on_same_routes if bf16_on_same_routes else None),
                    both_legs_fraction_saved_vs_same_route_bf16=(1-(ret+dispatch)/(bf16_on_same_routes+dispatch) if bf16_on_same_routes else None),
                    q8_ledger_readwrite_bytes=total("state_traffic"),ledger_aggregate_bytes_per_padded_position=state_per_pos,
                    replicated_predictor_bytes_per_rank=w,predictor_layers=layers,
                    zero_endpoint_error=all(c["endpoint_disagreement_sse"]==0 for c in packets))
        stats[k]=sums;paired[k]={}
        for j,z in data.items():
            row={met:interval(q[met]-z[met]) for met in q}
            row["ppl_ratio"]=interval(np.exp(q["nll"]-z["nll"]))
            paired[k][j]=row
    primary=cfg["primary"]
    primary_stats=contrast(docs[primary],docs["native"])
    primary_stats["bootstrap_upper"]=paired[primary]["native"]["nll"]["upper"]
    primary_stats["margin"]=MARGIN;primary_stats["primary"]=primary
    primary_stats["qualified"]=all(primary_stats[v]<MARGIN for v in ("upper","bootstrap_upper"))
    rate_tests={}
    for rate,k in cfg["rate_secondaries"].items():
        c=contrast(docs[k],docs["native"])
        u=c["nll_delta"]+t_bound(n-1,.0125)*c["standard_error"]
        bu=float(np.quantile((data[k]["nll"]-data["native"]["nll"])[1:],.9875))
        rate_tests[rate]=dict(arm=k,excess=c["nll_delta"],upper_t=u,upper_bootstrap=bu,passed=bool(max(u,bu)<MARGIN))
    result=dict(architecture=m,stage=stage,atoms="article",bootstrap_seed=61048,replicates=20000,freeze_sha256=filehash(P/"freeze.json"),analysis_sha256=filehash(Path(__file__)),
                absolute=stats,paired=paired,primary=primary_stats,rate_family=rate_tests,source_files={p.name:filehash(p) for p in sorted(dest.glob("batch*.json"))})
    save(P/m/(stage+"_summary.json"),result)
    return result
def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"|".join(["---"]*len(header))+"|",*["| "+" | ".join(map(str,row))+" |" for row in rows]])
def fmt(q):
    return f'{q["point"]:+.4f} [{q["lower"]:+.4f}, {q["upper"]:+.4f}]'
def plots(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    colors=plt.get_cmap("tab10")
    for row,m in enumerate(MODELS):
        r=data[m]["absolute"];norm=r["native"]["ppl"]["point"]
        for col,metric in enumerate(("packet_bytes","both_legs_KiB_per_target")):
            ax=axes[row,col]
            vals=[]
            for j,(name,x) in enumerate(r.items()):
                if name=="native":continue
                y=data[m]["paired"][name]["native"]["ppl_ratio"];c=colors((j-1)%10)
                xx=x[metric];ax.errorbar(xx,100*(y["point"]-1),yerr=[[100*(y["point"]-y["lower"])],[100*(y["upper"]-y["point"])]],color=c,ecolor=(*c[:3],.35),marker="o",capsize=2,ms=5,label=LABELS[name])
                vals.append((xx,y["point"],name))
            frontier=[]
            for xx,y,name in sorted(vals):
                if not frontier or y<frontier[-1][1]:
                    if frontier and xx==frontier[-1][0]:frontier.pop()
                    frontier.append((xx,y))
            ax.plot([x for x,y in frontier],[100*(y-1) for x,y in frontier],color="#333",ls=":",zorder=0,lw=1)
            ax.axhline(2,color="#333",ls="--",lw=.8)
            ax.grid(alpha=.16)
            if col==0:ax.set_ylabel(f"{m.upper() if m=='olmoe' else 'Granite'} · excess perplexity (%)")
            ax.set_xlabel("Actual bytes per remote return" if col==0 else "Return + modeled dispatch (KiB per scored token)")
            if col==1:ax.legend(fontsize=6.7,ncol=2,loc="upper right")
    fig.suptitle("Quality and serialized communication on fresh articles\nPaired article intervals and the 2% native margin",fontsize=14)
    fig.savefig(P/"quality_bytes.png",dpi=165);plt.close(fig)
def report():
    freeze=read(P/"freeze.json")
    out=["# Predictive three- and four-bit communication", "[F] Full pretrained models ran locally on CPU with ordinary downstream routing. The same BF16 dispatch semantics and grouped sender rounding apply to every compressed arm. Encoder packets contain their physical headers, values and scale/offset bytes. Sender-local histories reset on every forward pass. Both endpoints independently computed identical predictions for all recorded transmitted rows. Total communication combines serialized returns with calculated BF16 dispatch bytes. These observations contain no interconnect timing.",
         "[F] Candidate selection used 12 development articles per model. The Phase 5 800-byte OLMoE three-bit reference and the higher-quality Phase 3 912-byte reference are both included. The group-32 fitted variants add metadata. Every model has one frozen primary at family-wise α=.05 across two architectures. Its one-sided 97.5% upper bound on excess NLL must be below ln(1.02), with prespecified paired-bootstrap sensitivity. Secondary intervals are nominal. [Protocol](PROTOCOL.md) · [Historical comparator](HISTORICAL_CONTROL.md) · [Freeze](results/freeze.json)"]
    conf={}
    for m in MODELS:
        d=aggregate(m,"dev");r=aggregate(m,"confirmation");conf[m]=r;sel=freeze["models"][m];primary=sel["primary"]
        out+=["## "+("OLMoE" if m=="olmoe" else "Granite"),f'[F] Selected **{LABELS[primary]}** on development. The planned sample contained {sel["n"]} independent articles. The planning alternative was 1% excess perplexity and the target power was 80%. Development influence SD for the selected arm was {sel["development"][primary]["influence_sd"]:.4f} nat/token. The calculation yielded {sel["planning_n_before_inflation"]:.1f} articles before the 20% allowance and 96-article floor. Paired estimation weights individual predicted tokens, with articles as the independent resampling units.',
              "### Development screening",table(["Method","Bytes/return","PPL","Excess NLL vs native"],[[LABELS[k],v["packet_bytes"] or "—",f'{v["ppl"]["point"]:.3f}',fmt(d["paired"][k]["native"]["nll"])] for k,v in d["absolute"].items()]),
              "### Frozen confirmation",table(["Method","B/return","PPL","Accuracy","Logit RMSE","Changed route sets","Return KiB/target","Both legs KiB/target"],[
                [LABELS[k],v["packet_bytes"] or "—",f'{v["ppl"]["point"]:.3f}',f'{100*v["accuracy"]["point"]:.2f}%',f'{v["rmse"]["point"]:.3f}',f'{100*v["routing"]["point"]:.2f}%',f'{v["return_KiB_per_target"]:.3f}' if k!="native" else "—",f'{v["both_legs_KiB_per_target"]:.3f}' if k!="native" else "—"] for k,v in r["absolute"].items()])]
        q=r["primary"];verdict="passed" if q["qualified"] else "missed";native=r["absolute"]["native"];ppl=r["paired"][primary]["native"]["ppl_ratio"]
        out += [f'[E] The frozen primary {verdict} the 2% noninferiority test on {native["targets"]:,} targets. Its perplexity ratio to native was {ppl["point"]:.4f}. Excess loss was {q["nll_delta"]:+.5f} nat/token, upper t bound {q["upper"]:+.5f} and upper bootstrap bound {q["bootstrap_upper"]:+.5f} against a margin of {MARGIN:.5f}.',
                f'[E] Primary minus its matched ordinary codec had ΔNLL {fmt(r["paired"][primary][sel["ordinary"]]["nll"])}. Primary minus Phase 3 rotated fitted temporal CR had ΔNLL {fmt(r["paired"][primary]["p3temporal3"]["nll"])}. Point frontier rankings depend on the bytes counted and on sampling variation. [Full absolute and paired estimates](results/{m}/confirmation_summary.json) · [Development estimates](results/{m}/dev_summary.json)']
        out+=["### Prespecified secondary margin checks",
              "[F] This separate four-endpoint family applies one-sided 98.75% upper bounds per model and rate, with an upper bootstrap sensitivity check. The sample-size calculation targeted the original primary. Each prespecified family controls its own error rate. Claims pooled across both families would require a separate multiplicity argument.",
              table(["Rate","Selected predictor","Excess NLL","Upper t","Upper bootstrap","2% margin"],[
                   [rate,LABELS[v["arm"]],f'{v["excess"]:+.5f}',f'{v["upper_t"]:+.5f}',f'{v["upper_bootstrap"]:+.5f}',"Passed" if v["passed"] else "Missed"] for rate,v in r["rate_family"].items()])]
        three=sel["rate_secondaries"]["three"]
        comparator={"p3stateless3":"p3ordinary3","p3predictive3":"p3ordinary3","fitpredict3":"fit3","stateless3":"ordinary3","predictive3":"ordinary3"}
        pairs=[("predictive2","rotated2"),(three,comparator[three]),("fitpredict4","fit4")]
        out+=["### Predictive and ordinary paths at the same return size",
              "[E] These descriptive paired intervals resample articles at nominal 95% coverage. Negative changes in NLL favor the predictive path. Single-history arms change both prediction and feedback. At two bits the arms also use different quantizers. The matched higher-rate pairs use the same quantizer, and the OLMoE stateless three-bit pair isolates prediction at that rate. Live routes determine the number of messages for each method.",
              table(["Predictive codec","Ordinary comparator","B/return","ΔNLL [95%]","ΔPPL, % [95%]"],[
                  [LABELS[k],LABELS[o],r["absolute"][k]["packet_bytes"],fmt(r["paired"][k][o]["nll"]),
                   fmt({key:100*(v-1) for key,v in r["paired"][k][o]["ppl_ratio"].items()})] for k,o in pairs])]
        out+=["### What the wire and state cost",
              "[D] For each predictive path, the BF16 cost reference uses the same route counts, sender-group headers and dispatch metadata. BF16 return substitution isolates the format cost. An actual grouped-BF16 trajectory may route differently. The q8 history allocation excludes home pairs and includes its scales. Predictor bytes describe a complete calibrated replica per rank. Wire traffic omits physical collective and link framing.",
              table(["Method","Code / fit / header B","Return savings","Both legs savings","History B/padded position","Predictor MiB/rank"],[
                  [LABELS[k],f'{x["payload_bytes"]} / {x["metadata_bytes"]} / {x["header_bytes"]}',f'{100*x["return_fraction_saved_vs_same_route_bf16"]:.1f}%',
                   f'{100*x["both_legs_fraction_saved_vs_same_route_bf16"]:.1f}%',f'{x["ledger_aggregate_bytes_per_padded_position"]:,}',
                   f'{x["replicated_predictor_bytes_per_rank"]/2**20:.1f}'] for k,x in r["absolute"].items() if k in {p[0] for p in pairs}])]
    plots(conf)
    out+=["[F] The figure displays the observed compressed-candidate frontier and pointwise paired intervals. Native serves as quality reference. [Fresh quality versus bytes](results/quality_bytes.png) · [Scorer](run_quality.py) · [Sampling and test design](plan_quality.py)"]
    (HERE/"REPORT.md").write_text("\n\n".join(out)+"\n")
if __name__=="__main__":
    report()
