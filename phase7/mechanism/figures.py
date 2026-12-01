"""Render the paired rate curves and the observed receiver-intervention trajectory."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def figures():
    data=json.loads((HERE/"squeeze.json").read_text())["results"]
    fig,axes=plt.subplots(2,2,figsize=(9.3,6.7),sharex=True,layout="constrained")
    for i,(source,experiment) in enumerate([("history","Phase 6 · historical codecs"),("matched","Phase 7 · matched development codecs")]):
        for j,(model,label) in enumerate([("olmoe","OLMoE"),("granite","Granite")]):
            ax=axes[i,j];src=data[model][source]
            bits=np.array(src["widths"]);values=np.array(src["benefit_nats"])
            low,high=np.array(src["benefit_article_CI95"]).T
            ax.axhline(0,color="#777777",linewidth=.7)
            ax.plot(bits,src["predicted"],"--",color="#b46026",label="Fourfold-per-bit fit")
            ax.errorbar(bits,values,yerr=[values-low,high-values],fmt="o",color="#135c77",capsize=4,label="Paired article estimate")
            ax.set_title(f"{label} · {src['n_articles']} articles",loc="left")
            if j==0:ax.set_ylabel("Ordinary − predictive NLL\n(nats per target)")
            if i==1:ax.set_xlabel("Return code width (bits)")
            ax.set_xticks(bits);ax.grid(axis="y",alpha=.22);ax.set_xlim(1.77,4.23)
            ax.text(.03,.97,experiment,transform=ax.transAxes,va="top",fontsize=8,color="#4f5355",
                    bbox=dict(color="white",alpha=.88,linewidth=0))
    axes[0,1].legend(fontsize=8,loc="center right")
    fig.savefig(HERE/"squeeze.png",dpi=160);plt.close(fig)
    trace=json.loads((HERE/"mismatch.json").read_text())["summary"]["layers"]
    fig,ax=plt.subplots(1,2,figsize=(9.2,3.4),layout="constrained")
    depth=[r["layer"]+1 for r in trace]
    for k,label,color in [("block_input_relative_rms","Block input","#82396d"),("block_output_relative_rms","Block output","#17637e")]:
        ax[0].plot(depth,[100*r[k] for r in trace],marker=".",label=label,color=color)
    ax[0].set_ylabel("RMS difference / matched RMS (%)");ax[0].legend(fontsize=9)
    ax[1].plot(depth,[100*r["changed_topk_fraction"] for r in trace],marker=".",color="#ae6524")
    ax[1].set_ylabel("Changed top-eight expert sets (%)")
    for a,title in zip(ax,["Residual-stream disagreement","Routing on perturbed states"]):
        a.set_title(title,loc="left");a.set_xlabel("OLMoE layer");a.set_xticks([1,4,8,12,16]);a.grid(axis="y",alpha=.22)
    fig.savefig(HERE/"mismatch.png",dpi=160);plt.close(fig)


if __name__=="__main__":figures()
