"""Development perplexity and actual serialized application bytes for both precision choices."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared import OUT,read

CODES={'bf16_grouped':'B/B','fp8_grouped':'F/B','fp8_fp8':'F/F','bf16_rotated':'B/R2','fp8_rotated':'F/R2',
       'bf16_cr':'B/CR2','fp8_cr':'F/CR2','bf16_shared32_single':'B/P2','fp8_shared32_single':'F/P2'}
SHAPES={'B':'o','F':'s','R2':'v','CR2':'^','P2':'D'}
COLORS={'B':'#345274','F':'#a64016'}
def render(output):
    d=read(OUT/'summary.json')['by_model']
    fig,axs=plt.subplots(1,len(d),figsize=(max(8.8,5.6*len(d)),4.4),layout='constrained')
    if len(d)==1:axs=[axs]
    for ax,(model,data) in zip(axs,d.items()):
        a=data['absolute'];base=a['bf16_grouped']['total_B_per_target']
        points=[]
        for key,label in CODES.items():
            z=a[key];x=100*z['total_B_per_target']/base;y=z['metrics']['ppl']['point']
            dispatch,ret=label.split('/')
            points.append((x,y))
            ax.scatter(x,y,c=COLORS[dispatch],marker=SHAPES[ret],s=57,zorder=4,edgecolors='white',linewidth=.5)
        front=sorted((x,y) for x,y in points if not any(u<=x and v<=y and (u<x or v<y) for u,v in points))
        if front:ax.plot(*zip(*front),color='#717b70',linewidth=1,ls='--',zorder=1)
        ax.axhline(a['native']['metrics']['ppl']['point'],color='#666',ls=':',linewidth=1.2)
        ax.set_title('OLMoE' if model=='olmoe' else 'Granite',loc='left',weight='bold')
        ax.set_xlabel('Both legs (% of grouped BF16 bytes per target)')
        ax.set_ylabel('Development perplexity')
        ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    legends=[Line2D([0],[0],marker='o',ls='',color=color,label=lbl) for lbl,color in [('BF16 dispatch',COLORS['B']),('FP8 dispatch',COLORS['F'])]]+[
        Line2D([0],[0],ls='',marker=shape,color='#454545',label=label) for shape,label in [('o','BF16 return'),('s','FP8 return'),('v','Rotated 2-bit'),('^','Temporal 2-bit'),('D','Predictive 2-bit')]]+[
        Line2D([0],[0],ls=':',color='#666',label='Native PPL'),Line2D([0],[0],ls='--',color='#717b70',label='Point frontier')]
    fig.legend(handles=legends,loc='outside lower center',ncol=5,frameon=False,fontsize=8)
    fig.suptitle('Joint dispatch and return precision on 12 development articles',fontsize=13)
    fig.savefig(output,dpi=170);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT/'dispatch_quality.png')
    render(p.parse_args().output)
