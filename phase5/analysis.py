"""Paired article estimates, Pareto sets, resource models and measured Metal timing tables."""
from pathlib import Path
import argparse
import csv
import json
import math
import os
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
R=HERE/"results"
def load(p):return json.loads(p.read_text())
def save(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
def table(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def med(data,key="path"):return data["components"][key]["gpu"]["p50_us"]
def p95(data,key="path"):return data["components"][key]["gpu"]["p95_us"]
def model_label(model):return "OLMoE" if model=="olmoe" else "Granite"
def banks(name):return 2 if name=="rotated_dual" else int(name.endswith("_single") or name in ("phase3_cr","shared32_single","shared32_cr","wide3_cr"))
def metaldict():
    return {(r["model"],r["name"],r["messages"]):r for sub in ["metal","challenger"] for p in (R/sub).glob("*.json") for r in [load(p)]}
def cost():
    rows=[];met=metaldict()
    counts={(r["model"],r["messages"]):r for r in load(R/"trace_counts.json")}
    allocations={(r["model"],r["name"],r["messages"]):r for r in load(R/"metal_allocations.json")}
    for (model,name,n),r in sorted(met.items()):
        base=met[model,"grouped_bf16",n];w=base["width"];t=base["participating_positions"]
        is_new=name.startswith("new_")
        bits=0 if name=="grouped_bf16" else (3 if "wide3" in name else 2)
        wire=(r["packet_bytes"] if not is_new else 16+w*3//8)
        history=banks(name);elapsed=med(r);extra=elapsed-med(base);saved=n*(base["packet_bytes"]-wire)
        weightlayer=r.get("weight_bytes_per_endpoint_layer",r.get("two_endpoint_model_weight_buffers",0)//2)
        L=16 if model=="olmoe" else 24;wt=weightlayer*L
        state=history*7*(w+w//32)
        pred=wt>0
        rank=(0 if "mean" in name else (8 if "shared8" in name else (16 if "shared16" in name else 32))) if pred else 0
        # Logical lower bounds: all received packets read once, all remote y and local sum output.
        ct=counts[model,n];assert ct["positions"]==t
        slots=ct["expert_slots"];unique=ct["unique_experts"]
        mac=(n+t)*w*rank+2*n*w*rank+2*slots*rank*rank
        param_value_reads=mac+2*slots*w if pred else 0
        coefficient_macs=2*slots*(rank+w) if pred else 0
        stored_bytes=1+2/64 if name=="new_int8" else 2
        parameter_reads=param_value_reads*stored_bytes
        # Two private copies; V/U shared and touched once in this ideal within-endpoint reuse scenario.
        unique_parameter_bytes=2*(2*w*rank+unique*(w+rank*rank))*stored_bytes if pred else 0
        stable_traffic=n*(2*w+2*wire)+t*2*w+history*n*2*(w+w//32)
        reserved=r["resident_buffer_bytes"]
        allocation=allocations[model,name,n]
        assert allocation["resident_after_staging_B"]==reserved
        baseline_delta=extra
        # Serialized M4 single-device calibration vs ideal overlapping independently ready home predictor.
        home_key="home" if is_new else "predict_home"
        home=med(r,home_key) if home_key in r["components"] else 0
        hidden_delta=extra-home
        be=lambda dt: saved/dt/1000 if dt>0 and saved else None
        rows.append(dict(model=model,arm=name,messages=n,positions=t,width=w,packet_B=wire,payload_B=w*(bits or 16)//8,
            params_B=wire-16-w*(bits or 16)//8,header_B=16,live_path_p50_us=elapsed,live_path_p95_us=p95(r),
            synchronized_host_p50_us=r["components"]["path"]["sync_host"]["p50_us"],kernel_count=r["components"]["path"]["kernels"],
            return_GBs=n*wire/elapsed/1000,returns_per_second=n*1e6/elapsed,model_weights_per_rank_B=wt,
            state_per_position_aggregate_B=state,state_512_aggregate_B=state*512,weight_state_512_aggregate_MiB=(wt*8+state*512)/2**20,
            logical_state_RW_B=n*2*history*(w+w//32),resident_fixture_B=reserved,layer_endpoint_weights_B=2*weightlayer,setup_peak_live_buffer_B=allocation["peak_live_MTLBuffer_B"],transient_setup_extra_B=allocation["excess_during_constructor_B"],
            nonstate_nonweight_fixture_B=reserved-state*t-2*weightlayer,
            minimum_path_logical_B=stable_traffic,minimum_logical_GBs=stable_traffic/elapsed/1000,
            selected_remote_expert_slots=slots,shared_projection_matrix_MACs=mac,predictor_gate_bias_MACs=coefficient_macs,
            predictor_bytes_no_parameter_reuse=parameter_reads,predictor_unique_parameter_bytes_two_endpoints=unique_parameter_bytes,
            predictor_FLOPs_per_logical_parameter_B_no_reuse=(2*(mac+coefficient_macs)/parameter_reads if parameter_reads else None),
            predictor_FLOPs_per_logical_unique_parameter_B=(2*(mac+coefficient_macs)/unique_parameter_bytes if unique_parameter_bytes else None),
            incremental_path_us=baseline_delta,saved_B=saved,break_even_serial_GBs=be(extra),
            overlapped_home_increment_us=hidden_delta,break_even_full_home_overlap_GBs=be(hidden_delta),
            break_even_half_network_exposed_GBs=be(extra)*.5 if be(extra) else None))
    table(R/"metal_cost.csv",rows)
    fields=["model","arm","messages","bandwidth_GBs","startup_us","exposure","elapsed_delta_us"]
    seg=[]
    for r in rows:
        for b in [1,5,12.5,25,50,100,400]:
            for f in [.25,1.]:
                seg.append(dict(zip(fields,[r["model"],r["arm"],r["messages"],b,5.,f,
                   r["incremental_path_us"]-f*r["saved_B"]/(b*1000)])))
    table(R/"scenarios.csv",seg);return rows
def pareto(rows,columns):
    return [r["arm"] for r in rows if not any(all(s[c]<=r[c] for c in columns) and any(s[c]<r[c] for c in columns) for s in rows)]
def plot_kernel(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True,layout="constrained")
    for ax,model in zip(axes,("olmoe","granite")):
        names=sorted({r["arm"] for r in rows if r["model"]==model})
        for j,name in enumerate(names):
            rr=[r for r in rows if r["model"]==model and r["arm"]==name]
            ax.plot([r["messages"] for r in rr],[r["live_path_p50_us"] for r in rr],marker='o',ms=2.3,label=name,ls="--" if name.startswith("new") else "-",color=plt.cm.tab20(j/len(names)))
        ax.set(xscale="log",yscale="log",xlabel="Remote returns per invocation",title=f"{model_label(model)} · {2048 if model=='olmoe' else 1024:,} channels");ax.grid(alpha=.15)
        ax.legend(fontsize=6,ncol=2)
    axes[0].set_ylabel("Median Metal codec + combine (µs)");fig.savefig(R/"kernel_scaling.png",dpi=175);plt.close(fig)
def estimate(model):
    files=sorted((R/"hybrid"/model).glob("batch*.json"));names=sorted({load(p)["name"] for p in files})
    docs=load(HERE/"inputs/validation.json")["items"];keys=[d["id"] for d in docs];timing_modes={};rng=np.random.default_rng(51046)
    ix=rng.integers(0,len(docs),size=(16000,len(docs)));data={};rows=[]
    def pair(x):
        x=np.array(x);return dict(point=float(x[0]),interval=np.percentile(x[1:],[2.5,97.5]).tolist())
    def ratio(v,d):
        return np.r_[v.sum()/d.sum(),v[ix].sum(1)/d[ix].sum(1)]
    for name in names:
        rec=[];wire=dispatch=0;peak=0;times={};refrows=[]
        for p in files:
            r=load(p)
            if r["name"]!=name:continue
            eng="native" if name=="native" else "metal"
            items=[z for z in r["rows"] if z["engine"]==eng];rec+=items
            if any("vs_reference" in z for z in items):
                old={z["id"]:z["vs_native"] for z in r["rows"] if z["engine"]=="reference"}
                for z in items:refrows.append(z["vs_reference"]|{"cpu_nll":old[z["id"]]["nll_sum"]})
            tm=r["timings"][eng];mode=tm.get("timing_mode","sequential complete eager forward")
            times.setdefault(mode,[]).append((tm["full_ms"],sum(z["vs_native"]["n"] for z in items)))
            for l in tm["wire"]:
                wire+=sum(l["returns"]);dispatch+=sum(l["dispatch"]);peak=max(peak,l["gpu_resident"])
        assert [r["id"] for r in rec]==keys,(name,len(rec))
        q=[r["vs_native"] for r in rec]
        val=lambda k:np.array([z[k] for z in q])
        n=val("n");N=n.sum();nll=ratio(val("nll_sum"),n)
        data[name]=dict(nll=nll,acc=ratio(val("correct"),n),rmse=np.sqrt(ratio(val("logit_sse"),val("logits"))),route=ratio(val("route_changed"),val("routes")))
        timing_modes[name]={mode:dict(batches=len(v),active_or_wall_p50_ms=float(np.median([p[0] for p in v])),
            active_or_wall_p95_ms=float(np.percentile([p[0] for p in v],95)),scored_targets_per_active_or_wall_s=sum(p[1] for p in v)*1000/sum(p[0] for p in v)) for mode,v in times.items()}
        single=next(iter(timing_modes[name].values())) if len(times)==1 else {}
        z=data[name];row=dict(model=model,arm=name,articles=len(q),targets=int(N),nll=z["nll"][0],perplexity=np.exp(z["nll"][0]),
            accuracy=z["acc"][0],logit_rmse=z["rmse"][0],route_change=z["route"][0],return_B=wire,dispatch_B=dispatch,measured_return_B_per_target=wire/N,
            resident_Metal_buffers_peak_B=peak,timing_mode=" | ".join(times),p50_forward_batch_ms=single.get("active_or_wall_p50_ms"),p95_forward_batch_ms=single.get("active_or_wall_p95_ms"),scored_targets_per_host_second=single.get("scored_targets_per_active_or_wall_s"),
            cpu_comparison_targets=sum(x["n"] for x in refrows),reference_relative_delta_nll=(sum(x["nll_sum"]-x["cpu_nll"] for x in refrows)/sum(x["n"] for x in refrows)) if refrows else None,
            reference_logit_rmse=(sum(x["logit_sse"] for x in refrows)/sum(x["logits"] for x in refrows))**.5 if refrows else None,
            reference_argmax_change=sum(x["top1_diff"] for x in refrows)/sum(x["n"] for x in refrows) if refrows else None,
            reference_route_change=sum(x["route_changed"] for x in refrows)/sum(x["routes"] for x in refrows) if refrows else None)
        rows.append(row)
    save(R/f"{model}_host_timing.json",timing_modes)
    save(R/f"{model}_absolute.json",dict(seed=51046,articles=len(docs),metrics={k:{m:pair(x[m]) for m in x}|{"ppl":pair(np.exp(x["nll"]))} for k,x in data.items()}))
    comp={}
    for k,x in data.items():
        comp[k]={}
        for j,y in data.items():
            if k==j:continue
            comp[k][j]={m:pair(x[m]-y[m]) for m in x}
            comp[k][j]["ppl_ratio"]=pair(np.exp(x["nll"]-y["nll"]))
    save(R/f"{model}_paired.json",dict(seed=51046,replicates=16000,clusters=len(keys),comparisons=comp))
    return rows

def plot_quality(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=list(dict.fromkeys(r['arm'] for r in rows))
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter
    from tables import ALIASES
    axes_spec=[("packet_B","Serialized bytes per return"),
               ("live_path_p50_us","Median Metal codec + combine, µs (96 returns)"),
               ("weight_state_512_aggregate_MiB","Weights + history, MiB (512 positions, eight ranks)")]
    fig,axs=plt.subplots(2,3,figsize=(14.8,8.1),sharey="row",layout="constrained")
    for i,model in enumerate(("olmoe","granite")):
        group=[r for r in rows if r["model"]==model]
        for j,(col,label) in enumerate(axes_spec):
            ax=axs[i,j]
            compressed=[r for r in group if r["arm"]!="grouped_bf16"]
            for pool,color,line in [(group,"#172f46","-"),(compressed,"#8a4c25","--")]:
                efficient=set(pareto(pool,["perplexity",col]))
                points=sorted({(r[col],r["perplexity"]) for r in pool if r["arm"] in efficient})
                x,y=zip(*points)
                ax.plot(x,y,ls=line,linewidth=1.2,color=color,zorder=1)
                ax.scatter(x,y,facecolors="none",edgecolors=color,s=100,linewidth=.9,zorder=2)
            for r in group:
                k=names.index(r["arm"])
                ax.scatter(r[col],r["perplexity"],color=plt.cm.tab20(k/len(names)),s=38,edgecolors="white",linewidth=.4,zorder=3)
                if j==1:
                    offset=(4,3)
                    if model=="olmoe":
                        offset={"new_shared32_energy":(-9,5),"shared32_plain":(5,-6),
                                "shared32_cr":(-10,-2),"shared32_single":(5,4)}.get(r["arm"],offset)
                    ax.annotate(str(k+1),(r[col],r["perplexity"]),xytext=offset,textcoords="offset points",fontsize=7)
            if j==0:
                ticks=sorted({r[col] for r in group})
                ax.set_xscale("log")
                # The two compressed formats differ by only 2%. Put their exact values in one tick label.
                tickpos=(ticks[0]*ticks[1])**.5
                ax.xaxis.set_major_locator(FixedLocator([tickpos,ticks[-1]]))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_,pos=tickpos,t=ticks:
                    f"{t[0]:,.0f} / {t[1]:,.0f}" if abs(v-pos)<1 else f"{t[-1]:,.0f}"))
                ax.xaxis.set_minor_locator(FixedLocator([]))
                ax.margins(x=.13)
                ax.set_ylabel(f"{model_label(model)} validation perplexity")
            ax.set_xlabel(label,fontsize=9)
            ax.grid(alpha=.17)
    handles=[Line2D([],[],marker="o",ls="",color=plt.cm.tab20(j/len(names)),label=f"{j+1}. {ALIASES[n]}") for j,n in enumerate(names)]
    handles+=[Line2D([],[],marker="o",mfc="none",color=c,ls=ls,label=label) for c,ls,label in
              [("#172f46","-","Frontier · all candidates"),("#8a4c25","--","Frontier · compressed candidates")]]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,fontsize=8,frameon=False)
    fig.suptitle("Fresh-article perplexity versus traffic, local GPU time and persistent memory",fontsize=16)
    fig.savefig(R/"quality_cost.png",dpi=180);plt.close(fig)
    (R/"figure_key.md").write_text("# Figure key\n\n"+"\n".join(f"{i+1}. {n}" for i,n in enumerate(names))+"\n")
def overall(costs):
    quality=sum((estimate(m) for m in ("olmoe","granite")),[]);table(R/"hybrid_quality.csv",quality)
    ss=[]
    for q in quality:
        if q["arm"]=="native":continue
        c=next(r for r in costs if (r["model"],r["arm"],r["messages"])==(q["model"],q["arm"],96))
        ss.append(q|c)
    table(R/"frontier.csv",ss);plot_quality(ss)
    sets={}
    for m in ("granite","olmoe"):
        group=[r for r in ss if r["model"]==m]
        sets[m]={}
        for key,cols in dict(local_gpu=["nll","live_path_p50_us"],bytes_quality=["nll","packet_B"],resident_quality=["nll","weight_state_512_aggregate_MiB"],
            full_local=["nll","live_path_p50_us","packet_B","weight_state_512_aggregate_MiB","resident_Metal_buffers_peak_B"]).items():
            sets[m][key]=pareto(group,cols)
    save(R/"pareto.json",sets)
    matched={}
    for m in ("granite","olmoe"):
        group=[r for r in ss if r["model"]==m]
        estimates=load(R/f"{m}_paired.json")["comparisons"];matched[m]={}
        for ref in ("native","grouped_bf16","rotated_dual"):
            panels={}
            for qualifier in ("point","upper_two_sided_95"):
                vals=[]
                for row in group:
                    k=row["arm"]
                    iv=1. if k==ref else (estimates[k][ref]["ppl_ratio"]["point"] if qualifier=="point" else estimates[k][ref]["ppl_ratio"]["interval"][1])
                    if iv<=1.02:vals.append(row)
                panels[qualifier]=dict(eligible=[r["arm"] for r in vals],least_local_median_us_arm=min(vals,key=lambda r:r["live_path_p50_us"])["arm"] if vals else None)
            matched[m][ref]=panels
    save(R/"matched_quality.json",matched)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["cost","all"]);a=parser.parse_args()
    costs=cost();plot_kernel(costs)
    if a.action=="all":overall(costs)
