"""Plot transfer feasibility on the independent Granite development articles."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def plot(folder):
    layers=json.loads((folder/"probe.json").read_text())["layers"]
    index=np.arange(len(layers))
    energy=np.array([sum(x["energy"]) for x in layers])
    base=np.array([sum(x["ordinary"]) for x in layers])
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.6,5.8),sharex=True,layout="constrained",
                              gridspec_kw={"height_ratios":[1.,1.25]})
    ax.bar(index,100*energy/energy.sum(),width=.67,color=["#1d4b68" if k in np.argsort(energy)[-2:] else "#8aafc0" for k in index])
    ax.set_yscale("log");ax.set_ylabel("Target energy share (%)\nLog scale")
    ax.set_title("Two layers dominate Granite’s grouped expert-return energy",loc="left",fontsize=13,fontweight="bold")
    for name,label,color,symbol in (("mean","Per-expert mean","#236c65","o"),("shared32","Shared rank-32","#be5619","s")):
        coded=np.array([sum(x[name]["coded"]) for x in layers])
        bx.plot(index,1-coded/base,label=label,color=color,marker=symbol,ms=4,linewidth=1.5)
    bx.set_ylim(0,1.04);bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.set_xlabel("MoE layer (zero-based)");bx.set_ylabel("2-bit coded SSE reduction\nvs. ordinary fitted codec")
    bx.legend(frameon=False,loc="upper center",ncols=2)
    bx.set_xticks(np.arange(0,24,2));ax.set_xlim(-.7,23.7)
    for panel in (ax,bx):
        panel.spines[["right","top"]].set_visible(False);panel.grid(axis="y",alpha=.22);panel.set_axisbelow(True)
    fig.savefig(folder/"probe_layers.png",dpi=180,facecolor="white")
    plt.close(fig)
if __name__=="__main__":plot(Path(__file__).parent/"granite_results")
