"""Build matched M4 request frontiers and a conditional exposed-bandwidth screen."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent
D=P/"resident/results"
O=P/"results"
def front(xy):
    return sorted((k for k,(x,y) in xy.items() if not any(u<=x and v<=y and (u<x or v<y) for u,v in xy.values())),key=lambda k:xy[k][0])

def main():
    data=json.loads((D/"run.json").read_text())
    assert data["passed"]
    labels={"grouped_bf16/same":"Grouped BF16","rotated2/same":"Rotated ordinary","native/native":"Native BF16","shared32_single/same":"Predictive, frozen","shared32_single/rank":"Predictive, rank sum","shared32_single/gemm_rank":"Predictive, GEMM + rank"}
    colors=dict(zip(labels,plt.get_cmap("tab10").colors))
    points={}
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout="constrained")
    for ax,q,t in zip(axes,data["quality"],data["timing"]):
        assert q["document"]==t["document"];xy={};n={}
        for k in labels:
            count=q["scores"][k]["n"];nll=q["scores"][k]["nll_sum"]/count
            v=np.asarray([e["request_ms"] for e in t["samples"][k]])
            lo,mid,hi=np.percentile(v,[5,50,95]);xy[k]=(mid,nll);n[k]=count
            ax.errorbar(mid,nll,xerr=[[mid-lo],[hi-mid]],fmt="o",capsize=2,label=labels[k],color=colors[k],ms=5)
        border=front(xy)
        ax.plot([xy[k][0] for k in border],[xy[k][1] for k in border],ls=":",color="0.3",lw=1)
        ax.set_title(q["document"],fontsize=10);ax.set_xlabel("Complete request (ms)");ax.set_ylabel("Prompt NLL (nat/target)")
        ax.grid(alpha=.2);points[q["document"]]=dict(points=xy,frontier=border,targets=n)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False,fontsize=9)
    fig.suptitle("Granite on one M4 · direct implementations on identical development prompts\n12 input tokens, 3 greedy outputs; median and sample p05–p95 across 9 requests",fontsize=12)
    fig.savefig(O/"quality_latency_frontier.png",dpi=180);plt.close(fig)
    with (D/"kernel_summary.csv").open() as f:
        cells={(r["model"],int(r["messages"]),r["arm"]):float(r["median_gpu_us"]) for r in csv.DictReader(f) if r["backend"]=="mps"}
    cross=[]
    for model,width in [("olmoe",2048),("granite",1024)]:
        short=16+width//4+width//8
        for m in (8,96,1024,4096):
            bf=cells[model,m,"grouped_bf16/same"]
            saved=m*(16+width*2-short)
            for k in ("rotated2/same","shared32_single/same","shared32_single/gemm_rank"):
                added=cells[model,m,k]-bf
                assert added>0
                cross.append(dict(model=model,rows=m,arm=k,B_saved=saved,delta_us=added,break_even_full_exposure_GBs=saved/added/1000))
    (O/"performance.json").write_text(json.dumps(dict(m4_request_fronts=points,conditional_crossover=cross),indent=2)+"\n")
    text=["# Quality, latency and exposed bandwidth","","[E] The observed front below minimizes median request latency and prompt NLL on each of the two short Granite development prompts. Each point uses the same implementation for quality and timing. Different arithmetic can change subsequent routing. The uncertainty bars are p05–p95 across nine synchronized timed repetitions. Each prompt contributes one short loss observation. [Figure](quality_latency_frontier.png) · [Source data](../resident/results/run.json) · [Staged-versus-resident controls](../resident/results/SERVING.md)",""]
    for doc,p in points.items():
        text.append(f"- {doc}: "+", ".join(labels[k] for k in p["frontier"])+".")
    text.extend(["","[D] Let M be the remote returns, B the serialized return bytes saved and Δt the added local GPU codec time versus grouped BF16. With matched dispatch and fixed routes, full exposure permits a latency break-even at B/Δt. If only a fraction f of the saved transfer is exposed, the threshold is fB/Δt. A faster link reduces the value of each saved byte. The table uses measured M4 command-buffer medians and assumes f=1, no new startups, no packet padding and equal expert computation. These are conditional bandwidth thresholds in decimal GB/s; no physical link was measured.","","| Model | Remote returns | Saved bytes | Ordinary threshold | Frozen predictive | GEMM + rank |","|---|---:|---:|---:|---:|---:|"])
    for i in range(0,len(cross),3):
        x=cross[i:i+3];text.append(f"| {x[0]['model']} | {x[0]['rows']:,} | {x[0]['B_saved']:,} | "+" | ".join(f"{v['break_even_full_exposure_GBs']:.2f}" for v in x)+" |")
    text.extend(["","[D] The ordinary and predictive two-bit packets have identical widths within a model. On identical routing, switching between those two codecs saves zero additional transport bytes. Any extra predictive compute must earn its place through a quality constraint or a genuine change in the workload. At different rates and on live routes, compare complete bytes and request time from the same workload. CUDA execution, topology, overlap and load skew can move every threshold. [Raw conditional calculations](performance.json) · [GPU attribution](../resident/results/KERNELS.md)"])
    (O/"PERFORMANCE.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":
    main()
