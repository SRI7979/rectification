"""Development Pareto screen for practical codec/feedback alternatives."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from common import OUT

def main():
    with (OUT/"development.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["stage"] in ("screen","challenge")]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout="constrained")
    norm=Normalize(0,128);cmap=plt.get_cmap("plasma")
    native=next(float(r["nll"]) for r in rows if r["key"].startswith("native_"))
    for bits,ax in zip((2,3),axes):
        data=[r for r in rows if r["key"].split("_")[1]==str(bits)]
        for r in data:
            shape={"plain":"^","rect":"o","echo":"s"}[r["key"].split("_")[0]]
            ax.scatter(float(r["wire_kib_target"]),float(r["nll"]),marker=shape,s=68,
                       color=cmap(norm(float(r["state_kib_per_token"]))),edgecolor="black",linewidth=.6)
        ax.axhline(native,color="0.5",ls="--",linewidth=1)
        ax.set_title(f"{bits}-bit returns");ax.set_xlabel("Serialized return KiB / target")
        ax.set_ylabel("Mean development NLL (nats)");ax.grid(alpha=.2)
    axes[0].legend(handles=[Line2D([],[],marker=m,color=".4",ls="",label=t) for m,t in
                            [("^","Ordinary / spatial"),("o","CR / hybrid"),("s","Echo adaptation")]]
                   +[Line2D([],[],ls="--",color=".5",label="Native BF16")],fontsize=8)
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes,label="Ledger KiB / padded position")
    fig.savefig(OUT/"dev_pareto.png",dpi=170)
if __name__=="__main__":main()
