"""Identical live WP1 scoring and dispatch for integer versus FP prediction on historical dev only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'phase7/frontier'))
from model import FIXED, GROUPED, METHODS, load, score, shared


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(arch, threads, destination):
    if destination.exists():
        raise ValueError('Choose a new report path')
    reference=METHODS['fp8_pred_cr4']
    model=load(arch,threads)
    outputs={a.name:[] for a in (GROUPED,reference,FIXED)}
    source=ROOT/'phase4/results/dev.json'
    ids=json.loads(source.read_text())['items']
    tags=[];hashes={}
    for j in range(3):
        historical=ROOT/'phase6/sideinfo/results'/(('granite-' if arch=='granite' else '')+f'dev-{j}.json')
        prior=json.loads(historical.read_text())
        articles=prior['items'] if arch=='granite' else ids[4*j:4*j+4]
        rows,tag=score(model,arch,articles,[GROUPED,reference,FIXED]);tags.append(tag)
        assert all(r['id']==t['id'] and r['nll_sum']==t['nll_sum'] and r['tokens']==t['tokens']
                   for r,t in zip(rows[GROUPED.name],prior['rows'][GROUPED.name]['items']))
        hashes[str(historical.relative_to(ROOT))]=digest(historical)
        for kind,values in rows.items():
            outputs[kind].extend(values)
    gold,new=outputs[reference.name],outputs[FIXED.name]
    n=np.array([r['tokens'] for r in gold]);delta=np.array([r['nll_sum']-s['nll_sum'] for r,s in zip(new,gold)])
    assert all(r['id']==s['id'] and r['tokens']==s['tokens'] for r,s in zip(new,gold))
    rng=np.random.default_rng(70277);ix=rng.integers(len(n),size=(20000,len(n)))
    agg={}
    for k,rows in outputs.items():
        agg[k]=dict(ppl=math.exp(sum(r['nll_sum'] for r in rows)/n.sum()),
                    accuracy=sum(r['correct'] for r in rows)/n.sum(),
                    application_bytes=sum(r['dispatch_bytes']+r['return_bytes'] for r in rows),
                    route_changes_vs_grouped=sum(r['route_changed'] for r in rows),
                    zero_endpoint_errors=all(max(r['layers']['mismatch_sse'])==0 for r in rows))
    obj=dict(architecture=arch,scope='paired historical development articles only',articles=len(n),
             article_ids=[s['id'] for s in gold],targets=int(n.sum()),tags=tags,
             protocol=digest(HERE/'PROTOCOL.md'),sources={str(p.relative_to(ROOT)):digest(p) for p in
             (Path(__file__).resolve(),HERE/'fixed.py',ROOT/'phase7/frontier/model.py',source)}|hashes,
             arms=outputs,summary=agg,paired_nll_delta=float(delta.sum()/n.sum()),
             paired_bootstrap95=np.quantile(delta[ix].sum(1)/n[ix].sum(1),[.025,.975]).tolist())
    shared.write(destination,obj)
    print(arch,obj['paired_nll_delta'],obj['paired_bootstrap95'],agg,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arch',choices=['olmoe','granite'])
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.arch,args.threads,args.output)
