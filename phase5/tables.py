"""Render research tables from the machine-readable measurements and native quality traces."""
from analysis import *
ALIASES={"grouped_bf16":"Grouped BF16","fitted2":"Fitted ordinary 2-bit","rotated2":"Rotated ordinary 2-bit",
         "phase3_cr":"Phase 3 CR","rotated_dual":"Rotated dual history (Echo adaptation)","shared32_plain":"Shared32 stateless",
         "shared32_single":"Phase 4 shared32 + single EMA","shared32_cr":"Shared32 + original CR (exploratory)",
         "wide3_plain":"Ordinary signed-rotation 3-bit","wide3_cr":"3-bit + CR","native":"Native BF16",
         "new_int8":"INT8 predictor weights, stateless","new_mean_energy":"Gated expert mean","new_shared32_energy":"Gated shared32, stateless",
         "new_shared32_energy_single":"Gated shared32 + single EMA"}
order=list(ALIASES)
def fmt(v,n=2):return f"{float(v):,.{n}f}" if v is not None and v!="" else "—"
def pct(v):return f"{100*float(v):.1f}%"
def emit(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
def mk():
    costs=list(csv.DictReader((R/"metal_cost.csv").open()))
    sections=["# Performance and quality tables","[F] All GPU measurements in these tables used one Apple M4. Absolute times are descriptive. Effective link crossovers are analytical. Intervals across articles are paired and exploratory. The original packet format includes all code, scale, offset and header bytes. The 3-bit codec has a different group size."]
    for m in ("olmoe","granite"):
        ss=[r for r in costs if r["model"]==m and r["messages"]=="96"]
        ss.sort(key=lambda r:order.index(r["arm"]))
        sections+=["## "+model_label(m)+" · GPU work for 96 remote returns",
            emit(["Candidate","B/return","GPU median µs","GPU p95 µs","Host median µs","All-rank state + weights MiB¹","Serial B* GB/s"],[
                [ALIASES[r["arm"]],r["packet_B"],fmt(r["live_path_p50_us"],1),fmt(r["live_path_p95_us"],1),fmt(r["synchronized_host_p50_us"],1),fmt(r["weight_state_512_aggregate_MiB"]),fmt(r["break_even_serial_GBs"])] for r in ss])]
    sections+=["[D] ¹Eight parameter replicas, 512 padded positions and the exact number of q8 banks. The benchmark itself uses one GPU and a separate layer replica for each simulated endpoint. B* assumes fully exposed return traffic and serial local execution of both ends. [All sizes, memory and throughput](metal_cost.csv) · [Scenarios](scenarios.csv)"]
    if (R/"hybrid_quality.csv").exists():
        quality=list(csv.DictReader((R/"hybrid_quality.csv").open()))
        for m in ("olmoe","granite"):
            qq=[r for r in quality if r["model"]==m];qq.sort(key=lambda r:order.index(r["arm"]))
            sections+=["## "+model_label(m)+" · 48 fresh articles",
                "[E] All model layers and downstream routers executed normally. CPU runs attention and experts, Metal computes the returned contribution at each layer. Accuracy and logit errors use scored next-token positions. Route changes count full top-eight sets at valid positions. Both legs include the modeled BF16 dispatch plus actual serialized return bytes.",
                emit(["Candidate","PPL","NLL","Top-1","Logit RMSE","Changed routes","Return KiB/target","Both legs KiB/target"],[
                    [ALIASES[r["arm"]],fmt(r["perplexity"],3),fmt(r["nll"],5),pct(r["accuracy"]),fmt(r["logit_rmse"],3),pct(r["route_change"]),
                     fmt(float(r["return_B"])/int(r["targets"])/1024) if r["arm"]!="native" else "—",
                     fmt((float(r["return_B"])+float(r["dispatch_B"]))/int(r["targets"])/1024) if r["arm"]!="native" else "—"] for r in qq])]
            comp=load(R/f"{m}_paired.json")["comparisons"];rows=[]
            for left,right in [("shared32_single","rotated2"),("shared32_single","rotated_dual"),("shared32_plain","rotated2"),("shared32_single","grouped_bf16"),("wide3_plain","rotated2"),("wide3_cr","rotated_dual"),("new_int8","shared32_plain"),("new_shared32_energy","shared32_plain"),("new_mean_energy","shared32_plain"),("new_shared32_energy_single","shared32_single")]:
                if left not in comp:continue
                k=comp[left][right]["nll"];p=comp[left][right]["ppl_ratio"]
                rows.append([ALIASES[left],ALIASES[right],fmt(k["point"],4),f'[{fmt(k["interval"][0],4)}, {fmt(k["interval"][1],4)}]',fmt(p["point"],3)])
            sections+=["### Paired contrasts",emit(["Left","Right","ΔNLL","Paired 95%","PPL ratio"],rows)]
            latency={r["arm"]:float(r["live_path_p50_us"]) for r in costs if r["model"]==m and r["messages"]=="96"}
            budget_rows=[]
            for reference in ("native","rotated_dual"):
                for limit in ("Point estimate","Upper paired 95% endpoint"):
                    passing=[]
                    for k in latency:
                        ratio=1 if k==reference else comp[k][reference]["ppl_ratio"]["point" if limit=="Point estimate" else "interval"]
                        value=ratio[-1] if isinstance(ratio,list) else ratio
                        if value<=1.02:passing.append(k)
                    candidates=[k for k in passing if k!="grouped_bf16"]
                    quickest=lambda arms:ALIASES[min(arms,key=latency.get)] if arms else "None qualified"
                    budget_rows.append([ALIASES[reference],limit,quickest(passing),quickest(candidates),len(candidates)])
            sections+=["### Minimum local GPU time under a quality constraint",
                "[D] An implementation qualifies when its paired perplexity ratio to the reference is at most 1.02 under the stated rule. The upper-endpoint rule accounts for sampling uncertainty on each contrast. Interval coverage is nominal for this exploratory family. Time uses median latency at 96 returns. Native model inference has no codec-time entry.",
                emit(["Quality reference","Ratio rule","Fastest eligible","Fastest eligible compressed","Compressed count"],budget_rows)]
            ref=[r for r in qq if r["reference_logit_rmse"]]
            sections+=["### Arithmetic sensitivity on the first eight articles",
                emit(["Candidate","Metal − CPU ΔNLL","Logit RMSE vs own CPU reference","Top-1 disagreement","Route-set disagreement"],[
                    [ALIASES[r["arm"]],fmt(r["reference_relative_delta_nll"],5),fmt(r["reference_logit_rmse"],5),pct(r["reference_argmax_change"]),pct(r["reference_route_change"])] for r in ref])]
        sections+=["[F] Host durations include staging and allocation. Sequential eager forward time and layer-major active time are summarized separately. Mixed-schedule aggregates are left empty. Actual multi-GPU serving latency remains unmeasured. [All quality and host fields](hybrid_quality.csv) · [All Pareto points](frontier.csv) · [Nondominated sets](pareto.json)"]
    (R/"TABLES.md").write_text("\n\n".join(sections)+"\n")
if __name__=="__main__":mk()
