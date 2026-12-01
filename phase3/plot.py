"""Communication, quality and persistent-state measurements on untouched prompts."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from common import OUT

def main():
    with (OUT/"summary.csv").open() as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    cmap=plt.get_cmap("viridis");norm=Normalize(0,128)
    for ax,split in zip(axes,("lambada","wiki")):
        data=[i for i in rows if i["split"]==split]
        native=next(i for i in data if i["roles"]=="native")
        ax.axhline(float(native["ppl"]),linestyle="--",linewidth=1,color="0.45",label="Native BF16")
        points=[]
        for i in data:
            roles=i["roles"].split("|")
            if "native" in roles or "grouped" in roles:continue
            kb=float(i["wire_kib_target"]); loss=float(i["ppl"])
            st=float(i["state_bytes_per_padded_token"])/1024
            symbol="s" if "echo" in i["arm"] else ("o" if "rect" in i["arm"] else "^")
            ax.scatter(kb,loss,marker=symbol,s=70,color=cmap(norm(st)),edgecolors="black",linewidth=.7,zorder=3)
            points.append((kb,loss,st))
        # Projected quality/return-byte envelope; color carries the state dimension.
        best=float("inf");front=[]
        for kb,loss,st in sorted(points):
            if loss<best:front.append((kb,loss));best=loss
        if front:ax.plot(*zip(*front),linewidth=.9,color="0.55",zorder=1)
        ax.set_title("LAMBADA passages" if split=="lambada" else "WikiText articles")
        ax.set_xlabel("Serialized return traffic (KiB / target)")
        ax.set_ylabel("Perplexity");ax.grid(alpha=.2)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color=".45",ls="--",label="Native BF16")]+[
       Line2D([],[],marker=m,ls="",markerfacecolor="0.6",markeredgecolor="black",label=s)
       for m,s in [("^","Ordinary"),("o","CR"),("s","Echo adaptation")]]
    axes[0].legend(handles=handles,fontsize=8,loc="upper right")
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes,label="Ledger KiB / padded position")
    fig.savefig(OUT/"pareto.png",dpi=180)
if __name__=="__main__":main()
