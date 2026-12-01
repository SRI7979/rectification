"""Draw scientific cost and quality comparisons from scored articles."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from environment4 import RESULT

COLORS={"ordinary":"#326585","CR":"#a85a22","single EMA":"#198578","dual EMA":"#785799","predictive":"#ad3655","bounded CR":"#435dae","decoder lookup":"#646b3c","BF16":"#5e6773"}
def family(r):
    if r["prediction"]:return "predictive"
    if int(r["decoder_table"]):return "decoder lookup"
    if int(r["cap"]):return "bounded CR"
    return {"plain":"ordinary","rect":"CR","single":"single EMA","echo":"dual EMA","grouped":"BF16","native":"BF16"}[r["method"]]
def read_csv(path):
    with path.open() as fp:return list(csv.DictReader(fp))
def decorate(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",color="#e0e4e8",lw=.7);ax.set_axisbelow(True)
def export(fig,name):
    fig.savefig(RESULT/(name+".png"),dpi=180,bbox_inches="tight",facecolor="white");plt.close(fig)
def line(ax,rows,x,y):
    """Descriptive lower frontier of configurations actually sampled at this stage."""
    best=float("inf");px=[];py=[]
    for xx,yy in sorted((x(r),y(r)) for r in rows):
        if yy<best:px.append(xx);py.append(yy);best=yy
    ax.plot(px,py,lw=1.,color="#88919a",alpha=.7,zorder=1)
def points(ax,rows,x,y):
    for f in COLORS:
        sel=[r for r in rows if family(r)==f]
        if sel:ax.scatter([x(r) for r in sel],[y(r) for r in sel],s=42,c=COLORS[f],edgecolor="white",linewidth=.65,label=f,zorder=2)
def main():
    select=[r for r in read_csv(RESULT/"development.csv") if r["stage"]=="select" and r["method"] not in ("native","grouped")]
    final=[r for r in read_csv(RESULT/"summary.csv") if r["split"]=="confirm"]
    quant=[r for r in final if int(r["bits"])]
    native=next(r for r in final if r["method"]=="native")
    primary=next(r for r in final if "primary" in r["roles"].split("|"))
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.4),layout="constrained")
    for ax,source,title in zip(axes,[select,quant],["Independent selection articles","Untouched confirmation articles"]):
        X=lambda r:float(r["return_bytes_per_target"])/1024;Y=lambda r:float(r["nll"])
        line(ax,source,X,Y);points(ax,source,X,Y);decorate(ax)
        ax.set(xlabel="Returned KiB per scored target",ylabel="Negative log-likelihood (nat/target)",title=title)
    axes[1].axhline(float(native["nll"]),color=COLORS["BF16"],ls=":",lw=1.4,label="Native BF16 loss")
    axes[1].scatter(float(primary["return_bytes_per_target"])/1024,float(primary["nll"]),s=140,facecolors="none",edgecolors="#20252a",label="Frozen primary",zorder=3)
    handles={s:h for ax in axes for h,s in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(),handles.keys(),loc="outside lower center",ncol=5,frameon=False)
    export(fig,"quality_bytes")
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.4),layout="constrained")
    def host(r):return 1000*float(r["active_forward_seconds"])/float(r["targets"])
    # Across the emulated eight-rank job at 512 padded positions. Replicate small tables on every rank.
    def storage(r):
        params=sum(int(r[k]) for k in ("predictor_bytes_per_rank","conditional_table_bytes","codec_static_bytes"))
        return (8*params+512*float(r["state_bytes_per_padded_position"]))/2**20
    for ax,fun,title,xlabel in [(axes[0],host,"Measured full forward","Active M4 milliseconds per scored target"),
                               (axes[1],storage,"State and replicated parameters","Additional MiB across eight ranks at 512 positions")]:
        points(ax,quant,fun,lambda r:float(r["nll"]));decorate(ax)
        ax.scatter(fun(primary),float(primary["nll"]),s=140,facecolors="none",edgecolors="#20252a",label="Frozen primary")
        ax.set(title=title,xlabel=xlabel,ylabel="Negative log-likelihood (nat/target)")
    handles={s:h for ax in axes for h,s in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(),handles.keys(),loc="outside lower center",ncol=5,frameon=False)
    export(fig,"quality_cost")
    pairs=read_csv(RESULT/"paired.csv")
    compare=[("ordinary","Best ordinary"),("dual","Best dual EMA"),("single","Best single EMA (same method)"),
             ("matched","Fitted ordinary"),("frozen_cr","Frozen Phase 3 CR"),("predict_stateless","Same proxy, stateless"),("native","Native BF16")]
    fig,ax=plt.subplots(figsize=(8.3,3.9),layout="constrained")
    ys=list(range(len(compare)))[::-1]
    for y,(role,label) in zip(ys,compare):
        r=next(v for v in pairs if v["split"]=="confirm" and v["lhs"]=="primary" and v["rhs"]==role and v["metric"]=="nll")
        family=r["primary"]=="1";low=float(r["family_lo"] if family else r["lo95"]);high=float(r["family_hi"] if family else r["hi95"])
        obs=float(r["delta"]);color="#196855" if family else "#6c7d91"
        ax.plot([low,high],[y,y],color=color,lw=2)
        ax.scatter([obs],[y],s=40,color=color,edgecolor="white",linewidth=.6,zorder=3)
    ax.set_yticks(ys,labels=[label for _,label in compare]);ax.axvline(0,c="#444955",ls=":",lw=1)
    ax.set_xlabel("Frozen primary minus comparator (nat per target)")
    ax.set_title("Paired article differences on OLMoE")
    axes_handles=[plt.Line2D([0],[0],color="#196855",lw=2,label="Primary family, 98.333%"),
                  plt.Line2D([0],[0],color="#6c7d91",lw=2,label="Descriptive, 95%")]
    ax.legend(handles=axes_handles,loc="best",fontsize=8,frameon=False)
    decorate(ax);export(fig,"paired_loss")
if __name__=="__main__":main()
