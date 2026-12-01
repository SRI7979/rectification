"""Render held-out matched contrasts from the exported paired confidence intervals."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main(root):
    with (root/"paired.csv").open() as f:rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
    controls=["matched_plain","best_plain","echo","pilot","same_fp32"]
    labels=["Ordinary, same codec","Ordinary, development winner","Echo adaptation","Pilot rectification","Same configuration, FP32 state"]
    for ax,bit in zip(axs,["4","2"]):
        for i,name in enumerate(controls):
            r=next(r for r in rows if (r["split"],r["bits"],r["left"],r["right"])==("wiki",bit,"rect",name))
            val,lo,hi=[float(r[k]) for k in ("delta_nll","nll_lo","nll_hi")]
            ax.hlines(i,lo,hi,lw=2,color="#2b726c")
            ax.plot(val,i,"o",ms=6,color="#174d49")
        ax.axvline(0,ls="--",lw=1,color="#777777")
        ax.set_title(bit+" bits",loc="left",weight="bold")
        ax.spines[["left","right","top"]].set_visible(False)
        ax.tick_params(length=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.margins(x=.12)
    axs[0].set_yticks(range(len(labels)),labels)
    axs[0].set_ylim(len(labels)-.4,-.6)
    fig.subplots_adjust(left=.32,right=.98,top=.79,bottom=.25,wspace=.25)
    fig.text(.025,.92,"Causal Rectification on untouched WikiText articles",fontsize=15,weight="bold")
    fig.text(.025,.08,"Optimized minus comparator, nats per token. Lower favors Causal Rectification.",fontsize=10)
    fig.text(.025,.025,"Bars are 95% paired article-bootstrap intervals. Panels use different scales.",fontsize=9)
    fig.savefig(root/"heldout_contrasts.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
