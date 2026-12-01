"""Plot the controlled trace ratios and finite-depth residual opportunities."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    base=Path(__file__).resolve().parent/'temporal_results'
    p.add_argument('--input',type=Path,default=base/'replay.json')
    p.add_argument('--out',type=Path,default=base/'trace.png')
    args=p.parse_args()
    rows=[r for r in json.loads(args.input.read_text())['fixed_message']
          if r['schedule']=='physical' and r['gain']==1 and r['scale_mode']=='original']
    ranks=[r['ranks'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.65),layout='constrained')
    x=np.arange(len(ranks))
    ax=axes[0]
    for field,label,color,mark in [('sqrt_N_over_K','Homogeneous count model','#ab6214','s'),
                                   ('sum_error_improvement','Measured direct-error ratio','#1b5463','o'),
                                   ('heteroscedastic_independent_prediction','Measured energy ratio','#32937c','x')]:
        ax.plot(x,[r[field] for r in rows],marker=mark,label=label,color=color,
                linestyle='--' if field=='heteroscedastic_independent_prediction' else '-',lw=1.6)
    ax.set_xticks(x,ranks);ax.set_ylim(.9,3.6);ax.set_xlabel('Virtual ranks')
    ax.set_ylabel('Ordinary / compensated error RMS')
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1]
    ax.bar(x-.18,[100*r['residuals_with_later_opportunity']/r['sends'] for r in rows],.36,
           color='#1b5463',label='By update count')
    ax.bar(x+.18,[100*r['reused_fraction_of_written_energy'] for r in rows],.36,
           color='#b96826',label='By written residual energy')
    ax.set_xticks(x,ranks);ax.set_ylim(0,100);ax.set_xlabel('Virtual ranks')
    ax.set_ylabel('Residuals read again (%)')
    ax.legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    fig.savefig(args.out,dpi=175)


if __name__=='__main__':
    main()
