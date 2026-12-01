"""Aggregate the exploratory four-window live probes and preserve paired uncertainty."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def aggregate(rows):
    n = sum(r['n'] for r in rows)
    nll = sum(r['nll_sum'] for r in rows)/n
    return dict(nll=nll,ppl=math.exp(nll),accuracy=sum(r['correct'] for r in rows)/n,
                rmse=math.sqrt(sum(r['logit_sse'] for r in rows)/sum(r['logit_elements'] for r in rows)),
                changed=sum(r['changed_routes'] for r in rows)/sum(r['routed'] for r in rows),targets=n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    base=Path(__file__).resolve().parent/'temporal_results'
    p.add_argument('--dir',type=Path,default=base/'live')
    p.add_argument('--out',type=Path,default=base/'live_summary.json')
    args=p.parse_args()
    results={f.stem:json.loads(f.read_text()) for f in sorted(args.dir.glob('*.json'))}
    summary={}
    for k,v in results.items():
        summary[k]=dict(**aggregate(v['items']),actual_return_bytes=v['actual_serialized_bytes'],
                        state_bytes=v['state_bytes'],logical_state_rw_bytes=v['logical_state_rw_bytes'],seconds=v['seconds'])
        if v['versus_grouped'] is not None:
            summary[k]['versus_grouped']=aggregate(v['versus_grouped'])
    pairs={}
    for a,b in (('constant','ordinary'),('age','constant'),('age','gain52'),('gain52','constant'),
                ('impulse','grouped'),('cancel1','grouped'),('cancel4','grouped'),('cancel8','grouped')):
        x,y=results[a]['items'],results[b]['items']
        assert [(r['id'],r['n']) for r in x]==[(r['id'],r['n']) for r in y]
        z=np.array([i['nll_sum']-j['nll_sum'] for i,j in zip(x,y)])
        n=np.array([i['n'] for i in x])
        # Exact empirical bootstrap over the 4 paired windows (4**4 resamples).
        from itertools import product
        ind=np.asarray(list(product(range(len(z)),repeat=len(z))))
        boot=z[ind].sum(1)/n[ind].sum(1)
        pairs[a+' minus '+b]=dict(delta=float(z.sum()/n.sum()),paired_window_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                                  item_delta=(z/n).tolist())
    transport=results['cancel4']['finite_response'].copy()
    early=summary['impulse']['versus_grouped']['rmse']
    late=summary['later4']['versus_grouped']['rmse']
    cosine=transport['early_late_cosine']
    transport.update(early_rmse=early,late_rmse=late,least_squares_gain=cosine*early/late,
                     optimal_linear_rmse=early*math.sqrt(max(0.,1.-cosine*cosine)))
    obj=dict(summary=summary,exploratory_contrasts=pairs,transport=transport)
    args.out.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
