"""Export development-only effect and mechanism panels."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from attribution_bias import OUT
from common import read

def main():
    live=read(OUT/"live_dev.json")["arms"]
    bias=read(OUT/"cross_document.json")["direct_sse"]
    fig,axes=plt.subplots(1,3,figsize=(12.2,4.2),gridspec_kw={"width_ratios":[1,1.15,1]})
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",color="#d8dcdd",lw=.7);ax.set_axisbelow(True)
    def comparison(ax,arr,title):
        for y,(k,label) in enumerate(arr):
            v=live[k]["paired_nll"]["ordinary"];c=v["mean"];lo,hi=v["paired_95"]
            ax.errorbar(c,y,xerr=np.array([[c-lo],[hi-c]]),color="#086a74",fmt="o",lw=1.6,capsize=3)
        ax.axvline(0,color="#323d42",lw=.8)
        ax.set_yticks(range(len(arr)),[s for _,s in arr]);ax.invert_yaxis()
        ax.set_title(title,loc="left",fontweight="bold",fontsize=11)
        ax.set_xlabel("NLL difference vs fitted ordinary\n(nat per target, lower is better)",fontsize=9)
    comparison(axes[0],[("cap1","1 layer"),("cap2","2 layers"),("cap4","4 layers"),("unlimited","Unlimited")],"A   Maximum retention")
    names={"symmetric_fp32":"Symmetric","frozen_affine":"Affine","fitted":"Fitted","rotated":"Rotated"}
    for i,(n,label) in enumerate(names.items()):
        for tag,shift,color,mark,legend in (("conditional",-.12,"#086a74","o","Layer × code"),("conditional_offset",.12,"#bd652a","s","With offset bin")):
            v=bias[n][tag];q=v["proportional_sse_reduction"]*100;lo,hi=np.array(v["paired_article_95"])*100
            axes[1].errorbar(q,i+shift,xerr=np.array([[q-lo],[hi-q]]),fmt=mark,color=color,ms=4,capsize=2,
                             label=legend if i==0 else None)
    ax=axes[1];ax.set_yticks(range(4),list(names.values()));ax.invert_yaxis()
    ax.legend(loc="upper right",bbox_to_anchor=(1.02,-.20),ncol=2,fontsize=7,frameon=False)
    ax.set_xlabel("Direct message SSE reduction (%)",fontsize=9)
    ax.set_title("B   Bias correction on fixed messages",loc="left",fontweight="bold",fontsize=11)
    comparison(axes[2],[("mean","Mean"),("skew","+ offset bin"),("mean_cr","Mean + CR"),("skew_cr","+ offset bin + CR"),
                        ("dual","Dual EMA")],"C   Live decoder intervention")
    fig.subplots_adjust(left=.06,right=.985,bottom=.24,top=.85,wspace=.48)
    fig.savefig(OUT/"attribution.png",dpi=180,facecolor="white")
    plt.close(fig)
if __name__=="__main__":main()
