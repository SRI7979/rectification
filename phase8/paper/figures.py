"""Phase 8 discrete quality/rate frontiers and paired confirmation intervals."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from detail import DISPLAY, HERE, MODELS, P8, read_json, summary

COL={"ink":"#192f42","gray":"#787b80","blue":"#286197","red":"#a54624","mint":"#287462","line":"#d4d9da"}
STYLE={"reference":("s",COL["gray"]),"primary":("D",COL["blue"]),
       "ordinary":("^",COL["mint"]),"finalist":("o",COL["red"])}
ROLE_LABEL={"reference":"Grouped BF16","primary":"Primary · joint FP8","ordinary":"Matched ordinary","finalist":"Frozen finalist"}


def theme():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":12,"axes.titleweight":"bold",
        "axes.labelsize":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#a2abae",
        "axes.labelcolor":COL["ink"],"text.color":COL["ink"],"xtick.color":"#4d565d","ytick.color":"#4d565d",
        "pdf.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})


def front(values):
    """Indices on the observed Pareto frontier, keeping exact duplicates."""
    return {k for k,(x,y) in values.items() if not any(a<=x and b<=y and (a<x or b<y)
            for a,b in values.values())}


def layout_axis(ax):
    ax.grid(True,axis="y",color="#e3e6e7",lw=.7,zorder=0)
    ax.tick_params(length=3)
    ax.margins(x=.09,y=.12)


def scatter(ax,x,y,role,halo=False,z=4):
    marker,col=STYLE[role]
    if role=="ordinary":
        ax.scatter([x],[y],s=110,marker=marker,facecolors="none",edgecolors=col,linewidths=1.2,zorder=z)
    else:
        ax.scatter([x],[y],s=58 if role=="finalist" else 41,marker=marker,c=col,
                   edgecolors="white",linewidths=.65,zorder=z)
    if halo:ax.scatter([x],[y],s=120,facecolors="none",marker="o",edgecolors=COL["ink"],lw=.8,zorder=z+.1)


def develop(ax,data):
    scores=data["scores"];roles=data["roles"]
    base=scores[roles["primary"]]["nll"]
    values={k:(d["bytes"]/d["targets"]/1024,d["nll"]-base) for k,d in scores.items()}
    frontier=front(values)
    ax.axhline(0,color=COL["blue"],ls=":",lw=.9)
    for k,(x,y) in values.items():
        role=next((r for r in ("finalist","primary","reference") if k==roles[r]),None)
        if role:scatter(ax,x,y,role,k in frontier)
        else:
            ax.scatter([x],[y],s=25,color="#8d979d",marker="o",edgecolor="white",lw=.5,zorder=2)
            if k in frontier:ax.scatter([x],[y],s=90,facecolors="none",edgecolors=COL["ink"],lw=.8,zorder=3)
    for k in dict.fromkeys([roles["finalist"],"E2","mx4_mx4","fp8_fp8"]):
        if k in values:
            x,y=values[k]
            labels={"mx4_mx4":"MXFP4-style","fp8_fp8":"FP8"}
            ax.annotate(labels.get(k,k),(x,y),xytext=(6,2 if k!=roles["finalist"] else -13),
                        textcoords="offset points",fontsize=8,color=COL["red"] if k==roles["finalist"] else COL["ink"])
    ax.set_yscale("symlog",linthresh=.01,linscale=1.)
    all_y=[y for x,y in values.values()];ticks=[u for u in (-.1,-.01,0.,.01,.05,.1,.5,1.) if min(all_y)-.004<=u<=max(all_y)*1.3]
    ax.set_yticks(ticks);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
    ax.set_ylabel("NLL difference from joint FP8\n(nat/target; symmetric log scale)")


def fresh(ax,data):
    roles=data["roles"];arms=data["arms"]
    values={k:(v["metrics"]["bytes_per_target"]["estimate"]/1024,v["metrics"]["nll"]["estimate"]) for k,v in arms.items()}
    frontier=front(values);done=[]
    for role in ("reference","primary","ordinary","finalist"):
        k=roles[role]
        if k in done or (role=="ordinary" and k==roles["finalist"]):continue
        done.append(k);x,y=values[k];m=arms[k]["metrics"]
        xlo,xhi=np.asarray(m["bytes_per_target"]["ci95"])/1024;ylo,yhi=m["nll"]["ci95"]
        # Intervals are percentile bounds. Draw explicit spans, including any rare
        # asymmetric bootstrap interval that does not straddle its point estimate.
        color=STYLE[role][1]
        ax.vlines(x,ylo,yhi,color=color,lw=1.4,zorder=2);ax.hlines(y,xlo,xhi,color=color,lw=1.4,zorder=2)
        scatter(ax,x,y,role,k in frontier,6 if role=="finalist" else 4)
    p=values[roles["primary"]][0]
    ax.axvline(.9*p,ls=(0,(4,3)),lw=.9,color=COL["blue"],alpha=.7)
    ax.set_ylabel("Mean NLL (nat/target)")


def save(fig,out,name):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(out/(name+"."+ext),dpi=190,bbox_inches="tight",
                    metadata=({"Creator":"Every Bit Counts","CreationDate":None,"ModDate":None} if ext=="pdf" else None))
    plt.close(fig)


def pareto(confirm,dev,out):
    fig,axes=plt.subplots(2,2,figsize=(11,7.4))
    fig.subplots_adjust(top=.875,bottom=.135,left=.089,right=.985,hspace=.56,wspace=.27)
    fig.suptitle("Quality and two-leg communication",fontsize=18,fontweight="bold",x=.54,y=.99)
    for col,m in enumerate(MODELS):
        study=confirm["models"][m]
        fresh(axes[0,col],study);develop(axes[1,col],dev[m])
        for row in (0,1):
            ax=axes[row,col];layout_axis(ax);ax.set_xlabel("Total application KiB / next-token target")
        n=study["articles"]
        axes[0,col].set_title(f"{DISPLAY[m]} · fresh confirmation ({n:,} articles)",loc="left")
        axes[1,col].set_title(f"{DISPLAY[m]} · development (12 articles)",loc="left")
    handles=[Line2D([],[],color=col,markerfacecolor="none" if k=="ordinary" else col,marker=marker,
                    ls="none",ms=7,label=ROLE_LABEL[k]) for k,(marker,col) in STYLE.items()]
    handles+=[Line2D([],[],color="#8d979d",marker="o",ls="none",ms=5,label="Other development arms"),
              Line2D([],[],mfc="none",mec=COL["ink"],marker="o",ls="none",ms=9,label="Observed frontier")]
    fig.legend(handles=handles,ncol=6,loc="lower center",frameon=False,bbox_to_anchor=(.5,.038),
               fontsize=8.6,columnspacing=1.25,handletextpad=.6)
    fig.text(.5,.01,"Fresh bars show nominal article-bootstrap 95% intervals. Dashed vertical lines mark 90% of primary bytes. "
             "Granite’s finalist also serves as its matched ordinary control.",ha="center",fontsize=8)
    save(fig,out,"pareto")


def paired(confirm,out):
    fig,axes=plt.subplots(1,2,figsize=(11.8,3.8),sharey=True)
    fig.subplots_adjust(left=.16,right=.98,top=.79,bottom=.25,wspace=.31)
    fig.suptitle("Paired effects of the frozen finalists",fontsize=17,fontweight="bold",y=.98)
    labs=[];ys=[3.20,2.45,1.20,.45]
    for i,m in enumerate(MODELS):
        data=confirm["models"][m]
        for j,role in enumerate(("primary","ordinary")):
            p=data["paired"][role];ep=data["endpoints"][role+"_nll"];y=ys[2*i+j]
            lab=DISPLAY[m]+(" vs FP8" if role=="primary" else " vs matched ordinary");labs.append(lab)
            for ax,key,scale in zip(axes,("nll","fraction_bytes_saved"),(1.,100.)):
                rec=p[key];v=rec["estimate"]*scale;lo,hi=np.asarray(rec["ci95"])*scale
                color=COL["blue"] if role=="primary" else COL["mint"]
                ax.hlines(y,lo,hi,color=color,lw=2.6)
                ax.plot(v,y,"o",mfc=color,mec="white",mew=.6,ms=7,zorder=3)
            u=max(ep["upper_article_bootstrap"],ep["upper_t"])
            axes[0].plot(u,y,"|",ms=16,mew=1.8,color=COL["ink"],zorder=4)
    for ax in axes:
        ax.set_yticks(ys,labs);ax.set_ylim(.03,3.70)
        ax.axhline(1.85,lw=.7,color=COL["line"]);ax.axvline(0,lw=.8,color=COL["ink"],ls=":")
    axes[0].axvline(confirm["margin"],ls="--",color=COL["red"],lw=1.1)
    axes[1].axvline(10,ls="--",color=COL["red"],lw=1.1)
    axes[0].set_xlabel("Finalist minus comparator (nat/target)");axes[1].set_xlabel("Total bytes saved (%)")
    axes[0].set_title("Next-token NLL · lower is better",loc="left")
    axes[1].set_title("Both-leg traffic · higher is better",loc="left")
    fig.text(.5,.06,"Bars show nominal 95% paired intervals. Vertical ticks on NLL show the larger registered one-sided upper bound. "
             "Dashed lines mark the primary’s loss and byte thresholds.",ha="center",fontsize=8.5)
    save(fig,out,"paired_confirmation")


def run():
    theme()
    info=summary("confirm")
    dev={m:read_json(P8/"design/selection"/(m+".json")) for m in MODELS}
    pareto(info,dev,HERE/"figures");paired(info,HERE/"figures")


if __name__=="__main__":run()
