"""Plot matched, real per-prompt GPU request observations from the Phase 6 raw samples."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from summarize import read,R

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=R/'quality_latency.png');opt=p.parse_args()
    d=read(R/'run.json');assert d['passed'];models=['grouped_bf16','rotated2','shared32_single']
    colors=['#1f64ab','#bc5429','#11775d'];labels=['Grouped BF16','Rotated ordinary 2-bit','Shared32 + single history']
    fig,axs=plt.subplots(1,2,figsize=(11.1,4.9),layout='constrained')
    for i,(ax,dq,dt) in enumerate(zip(axs,d['quality'],d['timing'])):
        data=dq['scores'];s=dt['samples'];t='request_ms';bounds=[]
        for k,col in zip(models,colors):
            y=data[k+'/same']['nll_sum']/data[k+'/same']['n'];prev=None
            for mode in ('same','staged'):
                v=[r[t] for r in s[k+'/'+mode]];lo,med,hi=np.percentile(v,[5,50,95]);bounds.extend([lo,hi])
                ax.errorbar(med,y,xerr=[[med-lo],[hi-med]],c=col,fmt='o' if mode=='same' else 's',mfc=col if mode=='same' else 'white',ms=7,elinewidth=1,capsize=3)
                if prev is not None:ax.plot([prev,med],[y,y],color=col,alpha=.24,lw=1)
                prev=med
        for arm,col,marker in [('native/native','#263342','P'),('shared32_single/gemm_rank','#6d4f8c','D')]:
            y=data[arm]['nll_sum']/data[arm]['n'];v=[r[t] for r in s[arm]];lo,med,hi=np.percentile(v,[5,50,95]);bounds.extend([lo,hi])
            ax.errorbar(med,y,xerr=[[med-lo],[hi-med]],fmt=marker,c=col,ms=7,elinewidth=1,capsize=3)
        ax.set_title(f"Prompt {i+1} · {dq['document']}",fontsize=10,loc='left')
        ax.set_xlabel('Complete request latency (ms)');ax.set_ylabel('Prompt NLL (nat/token)');ax.grid(axis='both',alpha=.18)
        ax.set_xlim(min(bounds)-12,max(bounds)+12);ax.margins(y=.25)
    handles=[Line2D([0],[0],color=c,lw=2,label=l) for l,c in zip(labels,colors)]
    handles += [Line2D([0],[0],ls='',marker=m,mfc=c,mec=e,label=l) for l,m,c,e in
        [('Direct MPS codec','o','#56606c','#56606c'),('Host-staged codec','s','white','#56606c'),('Native BF16','P','#263342','#263342'),('GEMM + rank-summed owner','D','#6d4f8c','#6d4f8c')]]
    fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=8,frameon=False)
    fig.suptitle('Granite on one M4 · quality and complete request time\n'
                 'Two reused development prompts; 12 inputs and 3 greedy outputs; median and p05–p95 over 9 repeats',
                 fontsize=12)
    fig.savefig(opt.output,dpi=180);plt.close(fig)
if __name__=='__main__':main()
