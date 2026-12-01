"""Recompute WP3 checks from individual comparisons, raw device timings and paired article sums."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'results'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_sources(obj):
    assert obj['protocol']==sha(HERE/'PROTOCOL.md')
    for p,h in obj['sources'].items():
        assert sha(ROOT/p)==h,p


def audit():
    dev={}
    freeze=ROOT/'phase7/design/freeze.json'
    for arch in ('olmoe','granite'):
        q=read(OUT/f'dev_{arch}.json')
        verify_sources(q)
        assert q['architecture']==arch and q['articles']==len(set(q['article_ids']))==12
        gold=q['arms']['fp8_pred_cr4'];new=q['arms']['fp8_fixed_cr4']
        n=np.array([r['tokens'] for r in new])
        assert [r['id'] for r in new]==[r['id'] for r in gold]==q['article_ids']
        assert sum(n)==q['targets'] and np.array_equal(n,[r['tokens'] for r in gold])
        d=np.array([a['nll_sum']-b['nll_sum'] for a,b in zip(new,gold)])
        ix=np.random.default_rng(70277).integers(12,size=(20000,12))
        assert math.isclose(d.sum()/n.sum(),q['paired_nll_delta'])
        assert np.allclose(np.quantile(d[ix].sum(1)/n[ix].sum(1),[.025,.975]),q['paired_bootstrap95'])
        for name,rows in q['arms'].items():
            assert all(not any(r['layers']['mismatch_sse']) for r in rows)
            assert sum(r['dispatch_bytes']+r['return_bytes'] for r in rows)==q['summary'][name]['application_bytes']
            assert math.isclose(math.exp(sum(r['nll_sum'] for r in rows)/n.sum()),q['summary'][name]['ppl'])
        dev[arch]=dict(articles=12,targets=int(sum(n)),delta=q['paired_nll_delta'],nominal_interval=q['paired_bootstrap95'])
    exact=read(OUT/'exact.json');verify_sources(exact)
    assert exact['registration']==sha(freeze) and len(exact['rows'])==40
    checks=[];weights={}
    for item in exact['rows']:
        model,l=item['model'],item['layer']
        assert item['real_rows']==17 and item['width']==(2048 if model=='olmoe' else 1024)
        assert item['nonfinite_real_outputs']==0
        assert l not in weights.setdefault(model,set())
        weights[model].add(l)
        base='prediction_results' if model=='olmoe' else 'granite_results'
        assert sha(ROOT/'phase4'/base/'models/shared32'/f'{l:02}.safetensors')==item['weight_file']
        for name in ('tests','edges'):
            if name in item:
                assert len(item[name])==7
                checks.extend(item[name].values())
        if l==0:assert item['injected_bit_error']['different']==1
    assert weights==dict(olmoe=set(range(16)),granite=set(range(24)))
    assert sum(c['elements'] for c in checks)==exact['elements'] and sum(c['different'] for c in checks)==exact['differing']
    assert exact['passed']==(exact['differing']==0)
    perf=read(OUT/'latency.json');verify_sources(perf)
    assert perf['registration']==sha(freeze) and perf['warmups']==7 and perf['reps']==31
    shapes={}
    for cell in perf['rows']:
        assert all(sorted(x)==['fp','integer'] for x in cell['order']) and len(cell['order'])==31
        obs={k:np.array(v) for k,v in cell['samples_us'].items()}
        for k,x in obs.items():
            assert x.shape==(31,2) and np.isfinite(x).all() and (x>0).all()
            assert np.allclose(np.median(x,0),cell['p50'][k]) and np.allclose(np.percentile(x,95,axis=0),cell['p95'][k])
        for method in ('integer','fp'):
            for side in ('sender','home'):
                individual=cell['isolated_endpoints'][method][side]
                raw=np.asarray(individual['raw_us'])
                assert raw.shape==(11,2) and np.isfinite(raw).all() and (raw>0).all()
                assert np.allclose(np.median(raw,axis=0),individual['p50'])
                assert np.allclose(np.percentile(raw,95,axis=0),individual['p95'])
                mem=cell['resident_tensor_bytes'][method][side]
                assert set(mem)=={'weights','inputs','workspaces','output'} and min(mem.values())>0
                assert mem['output']==cell['width']*cell['messages']*4
        delta=obs['integer'][:,0]-obs['fp'][:,0]
        draw=np.random.default_rng(cell['seed']+1).integers(31,size=(20000,31))
        u=float(np.quantile(np.median(delta[draw],axis=1),.95))
        assert math.isclose(u,cell['upper95_us']) and (u<=0)==cell['passed']
        shapes[cell['model'],cell['messages']]=cell['passed']
    assert set(shapes)=={(a,n) for a in dev for n in (8,96,1024)} and all(shapes.values())==perf['passed']
    return dict(verified=True,development=dev,bit_conformance=exact['passed'],compared_fp32_outputs=exact['elements'],
                latency_gate=perf['passed'],fresh_quality_eligible=exact['passed'] and perf['passed'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--record',action='store_true');a=p.parse_args()
    result=audit()
    if a.record:
        target=OUT/'audit.json'
        if target.exists():assert read(target)==result
        else:target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
