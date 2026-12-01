"""Summarize all preregistered sizes and repeat bursts without pooling GPU measurements across workloads."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"results/fused"
def get(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    gate=get(BASE/"parity.json");rows=[];repeats=[];all_layers=[]
    for name,sha in gate["source_sha256"].items():assert digest(HERE/name)==sha
    for model in ("granite","olmoe"):
        traj=get(BASE/f"trajectory-{model}.json")
        assert traj["passed"] and traj["source_sha256"]==gate["source_sha256"]
        assert traj["check_sha256"]==digest(HERE/"fused_recheck.py")
        for arm,rs in traj["raw"].items():
            all_layers.extend(rs)
            for n in (1,8,32,96,256,1024,4096):
                r=get(BASE/f"{model}-{n:04}-{arm}.json")
                assert r["source_sha256"]==gate["source_sha256"] and r["final_packets_and_combined_equal"]
                comp=r["components"]
                p=comp["path"];a,b=[p["samples"][k] for k in ("scalar","fused")]
                assert (a["launches"],b["launches"])==(8,6)
                assert r["scalar_resident_bytes"]-r["fused_resident_bytes"]==r["eliminated_prediction_workspace_bytes"]+4*r["width"]+16
                def stage(name,kind):return comp[name]["samples"][kind]["gpu"]["p50_us"]
                row=dict(model=model,arm=arm,messages=n,width=r["width"],positions=r["tokens"],
                    scalar_gpu_p50_us=a["gpu"]["p50_us"],fused_gpu_p50_us=b["gpu"]["p50_us"],
                    scalar_gpu_p95_us=a["gpu"]["p95_us"],fused_gpu_p95_us=b["gpu"]["p95_us"],
                    delta_median_percent=100*(b["gpu"]["p50_us"]/a["gpu"]["p50_us"]-1),
                    paired_delta_us=p["paired_median_gpu_delta_us"],paired_ci_lo_us=p["paired_bootstrap_median_delta_95_us"][0],
                    paired_ci_hi_us=p["paired_bootstrap_median_delta_95_us"][1],
                    scalar_sync_host_p50_us=a["synchronized_host"]["p50_us"],fused_sync_host_p50_us=b["synchronized_host"]["p50_us"],
                    scalar_sender_final_us=stage("sender_final_fit_pack_state","scalar"),fused_sender_final_us=stage("sender_final_fit_pack_state","fused"),
                    scalar_receiver_final_us=stage("receiver_final_unpack_combine","scalar"),fused_receiver_final_us=stage("receiver_final_unpack_combine","fused"),
                    persistent_two_endpoint_weights_bytes=r["weights_bytes_two_endpoints"],persistent_history_bytes=r["state_bytes_per_path"],
                    scalar_resident_bytes=r["scalar_resident_bytes"],fused_resident_bytes=r["fused_resident_bytes"],
                    removed_prediction_workspace_bytes=r["eliminated_prediction_workspace_bytes"],removed_logical_buffer_io_bytes=r["eliminated_logical_prediction_read_write_bytes"],
                    return_bytes=n*r["packet_bytes"])
                rows.append(row)
                if n in (8,96,4096):
                    q=get(BASE/f"repeat-{model}-{n:04}-{arm}.json");assert q["source_sha256"]==gate["source_sha256"] and q["check_source"]==digest(HERE/"fused_recheck.py")
                    aa,bb=[q["path"]["samples"][k]["gpu"]["p50_us"] for k in ("scalar","fused")]
                    repeats.append(dict(model=model,arm=arm,messages=n,scalar_gpu_p50_us=aa,fused_gpu_p50_us=bb,
                                    delta_median_percent=100*(bb/aa-1)))
    for out,data in (("summary.csv",rows),("replication.csv",repeats)):
        with (BASE/out).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    metrics=dict(full_layer_remote_returns=sum(r["messages"] for r in all_layers),
                 full_layer_packet_bytes=sum(r["packet_bytes"] for r in all_layers),
                 full_layer_revisits=sum(r["revisits"] for r in all_layers),
                 max_cpu_predictor_relative_rms=max(q["cpu_reference_prediction_relative_rms"] for a in gate["results"] for q in a["layers"]),
                 timed_shapes=len(rows),second_burst_shapes=len(repeats))
    (BASE/"summary.json").write_text(json.dumps(metrics,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.35),sharey=True,layout="constrained")
    ns=(1,8,32,96,256,1024,4096)
    for ax,model in zip(axes,("granite","olmoe")):
        for name,color,label in (("shared32_plain","#146662","Stateless"),("shared32_single","#934d20","Single EMA")):
            data=[r for r in rows if r["model"]==model and r["arm"]==name]
            ax.plot(range(7),[r["delta_median_percent"] for r in data],color=color,marker="o",lw=1.8,label=label+" · primary")
            q=[r for r in repeats if r["model"]==model and r["arm"]==name]
            ax.scatter([ns.index(r["messages"])+.07 for r in q],[r["delta_median_percent"] for r in q],
                       edgecolor=color,facecolor="white",marker="D",s=40,label=label+" · repeat",zorder=4)
        ax.axhline(0,color="#707070",lw=.85);ax.set_xticks(range(7),[str(n) for n in ns]);ax.set_xlabel("Remote messages")
        ax.set_title("Granite · 1,024 channels" if model=="granite" else "OLMoE · 2,048 channels")
        ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Change in median GPU latency (%)")
    axes[0].legend(frameon=False,fontsize=8,ncol=2)
    fig.suptitle("Shared32 final-projection fusion on Apple M4",fontsize=14,fontweight="bold")
    fig.savefig(BASE/"fusion.png",dpi=170)
    print(metrics)
if __name__=="__main__":main()
