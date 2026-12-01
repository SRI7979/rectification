"""Display complete local two-process engineering timings and their tiny quality panel."""
from analysis import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tables import ALIASES,fmt,emit

def main():
    D=HERE/"dist/results";perf=load(D/"granite-loopback-bench/summary.json");quality=load(D/"granite-live/summary.json")["metrics"]
    rows=[]
    for k,v in perf["results"].items():
        q=quality[k]
        rows.append(dict(arm=k,display=ALIASES[k],ppl=q["perplexity"],N=q["predicted_tokens"],ttft=v["ttft_ms_p50"],itl=v["itl_ms_p50"],
            request=v["request_ms_p50"],p95=v["request_ms_p95"],prefill=v["prefill_tokens_s"],decode=v["decode_tokens_s"],gen=v["generated_tokens_s_end_to_end"]))
    table(R/"loopback_quality_time.csv",rows)
    fig,ax=plt.subplots(figsize=(7,4.4),layout="constrained")
    for i,r in enumerate(rows):
        ax.scatter(r["request"],r["ppl"],s=65,color=plt.cm.tab10(i));ax.annotate(r["display"],(r["request"],r["ppl"]),xytext=((-4 if r["arm"]=="rotated_dual" else 4),4),textcoords="offset points",ha="right" if r["arm"]=="rotated_dual" else "left",fontsize=8)
    ax.set(xscale="log",xlabel="Synchronized median request time (ms, logarithmic)",ylabel="Perplexity on 16 development targets",
        title="Granite · two CPU processes over local TCP")
    ax.margins(x=.32,y=.18);ax.grid(alpha=.18);fig.savefig(R/"loopback_quality_time.png",dpi=170);plt.close(fig)
    doc=["# Sharded inference on local loopback",
      "[E] Each rank owns its experts and one eight-token request. The complete Granite model uses live routing, real collective buffers and a KV cache to generate two tokens. Timing uses three warmups and twelve synchronized slowest-rank measurements per arm. A separate numerical run used the same two development prompts. CPU and memory load from concurrent jobs varied during the fixed-order sweep. These are engineering observations on a shared 16 GiB host.",
      emit(["Candidate","TTFT p50 ms","ITL p50 ms","Request p50/p95 ms","Prefill tok/s","Decode tok/s","Whole request generated tok/s"],
        [[r["display"],fmt(r["ttft"],1),fmt(r["itl"],1),fmt(r["request"],1)+" / "+fmt(r["p95"],1),fmt(r["prefill"]),fmt(r["decode"]),fmt(r["gen"])] for r in rows]),
      "[E] Every compressed arm had a higher observed median request time than grouped BF16 in this run. The particularly long dual-history observation is sensitive to contention and buffer pressure. The deployment ordering on physical GPUs is unknown. [All raw timing and measured stage statistics](../dist/results/granite-loopback-bench/summary.json) · [Performance plot](loopback_quality_time.png) · [Complete inference harness](../dist/inference.py)"]
    (R/"LOOPBACK.md").write_text("\n\n".join(doc)+"\n")
if __name__=="__main__":main()
