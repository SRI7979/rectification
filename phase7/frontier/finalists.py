"""Descriptive paired results from the five arms with all 488 common article records."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DESIGN=ROOT/'phase7/design'
OUT=HERE/'results'
N=488
BATCH=8
DRAWS=20000
SEED=71511
GROUP,JOINT,ORD,PRED,BOTH=('bf16_grouped','fp8_fp8','fp8_ordinary4','fp8_pred4','fp8_pred_cr4')
NAMES={GROUP:'Grouped BF16',JOINT:'Joint FP8',ORD:'Ordinary 4-bit',PRED:'Prediction 4-bit',BOTH:'Prediction + feedback 4-bit'}
ARMS=tuple(NAMES)
PAIRS=((BOTH,PRED),(PRED,ORD),(BOTH,ORD),(PRED,JOINT),(BOTH,JOINT))


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_text())


def canonical(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def panel_rows(model,decision,fr,panel):
    stats={k:[] for k in ARMS}
    counts={}
    seen={}
    for i in range(N//BATCH):
        path=OUT/model/f'batch{i:05d}.json'
        key=str(path.relative_to(ROOT))
        seen[key]=sha(path)
        assert seen[key]==decision['completed_batches'][key]
        b=read(path)
        assert b['freeze_sha256']==decision['freeze_sha256'] and b['sources']==fr['wp1_scorer']
        assert b['model']==model and b['batch']==i and set(ARMS)<=set(b['arms'])
        docs=[dict(id=d['id'],cluster=d['cluster'],ids=d['ids'] if model=='olmoe' else d['granite_ids'])
              for d in panel[BATCH*i:BATCH*(i+1)]]
        assert canonical(docs)==b['input_sha256']
        for k,rows in b['arms'].items():
            counts[k]=counts.get(k,0)+len(rows)
            if k not in stats:continue
            assert [(r['id'],r['cluster'],r['tokens']) for r in rows]==[(d['id'],d['cluster'],len(d['ids'])-1) for d in docs]
            for r in rows:
                assert r['routes']==(r['tokens']+1)*(16 if model=='olmoe' else 24)
                assert r['nlogits']==r['tokens']*(50304 if model=='olmoe' else 49152)
                assert 0<=r['correct']<=r['tokens'] and 0<=r['route_changed']<=r['routes']
                assert sum(r['layer_route_changes'])==r['route_changed'] and not any(r['layers']['mismatch_sse'])
                assert all(sum(r['layers'][s])==r[s] for s in ('dispatch_bytes','return_bytes','messages'))
            stats[k].extend(rows)
    assert {k for k,n in counts.items() if n==N}==set(ARMS)
    return stats,seen


def summarize(records):
    rs=records[GROUP]
    den=np.array([d['tokens'] for d in rs],dtype=np.int64)
    assert len(den)==len({d['cluster'] for d in rs})==N
    vecs={};metrics={}
    for k,docs in records.items():
        assert np.array_equal(den,[r['tokens'] for r in docs])
        assert [r['id'] for r in docs]==[r['id'] for r in rs]
        sums={v:sum(r[v] for r in docs) for v in ('tokens','nll_sum','correct','nlogits','logit_sse','routes','route_changed','dispatch_bytes','return_bytes','messages')}
        nt=sums['tokens']
        metrics[k]=sums|dict(nll=sums['nll_sum']/nt,ppl=math.exp(sums['nll_sum']/nt),accuracy=sums['correct']/nt,
             logit_rmse=math.sqrt(sums['logit_sse']/sums['nlogits']),route_change_fraction=sums['route_changed']/sums['routes'],
             dispatch_B_per_target=sums['dispatch_bytes']/nt,return_B_per_target=sums['return_bytes']/nt,
             total_B_per_target=(sums['dispatch_bytes']+sums['return_bytes'])/nt)
        vecs[k]=np.array([[r['nll_sum'],r['dispatch_bytes']+r['return_bytes']] for r in docs])
    bank={pair:[] for pair in PAIRS}
    delta={pr:vecs[pr[0]]-vecs[pr[1]] for pr in PAIRS}
    rng=np.random.default_rng(SEED)
    for _ in range(DRAWS//100):
        ix=rng.integers(N,size=(100,N),dtype=np.int32)
        weights=den[ix].sum(1)[:,None]
        for pr in PAIRS:bank[pr].append(delta[pr][ix].sum(1)/weights)
    pairs=[]
    for a,b in PAIRS:
        d=delta[a,b].sum(0)/den.sum()
        ci=np.quantile(np.concatenate(bank[a,b]),[.025,.975],axis=0)
        pairs.append(dict(left=a,right=b,nll_delta=d[0],nll_CI95=ci[:,0].tolist(),
                          total_B_delta_per_target=d[1],total_B_delta_CI95=ci[:,1].tolist()))
    return dict(articles=N,targets=int(den.sum()),metrics=metrics,contrasts=pairs)


def update(p,txt):
    if p.exists():
        if txt!=p.read_text():raise ValueError(f'Existing descriptive result differs: {p}')
    else:p.write_text(txt)


def main():
    decision_file=DESIGN/'looks/look00488.json'
    d=read(decision_file);fr=read(DESIGN/'freeze.json')
    assert d['stop'] and d['outcome']=='FAIL' and d['n']==N and d['freeze_sha256']==sha(DESIGN/'freeze.json')
    assert fr['panel_sha256']==sha(DESIGN/'panel.json') and all(sha(ROOT/k)==h for k,h in fr['wp1_scorer'].items())
    panel=read(DESIGN/'panel.json')['items'][:N]
    results={};files={}
    for model in ('olmoe','granite'):
        records,key=panel_rows(model,d,fr,panel)
        results[model]=summarize(records)
        files.update(key)
        for pr in results[model]['contrasts']:
            if pr['right']==JOINT:
                chk=d['candidates'][pr['left']][model]['contrasts']['excess_nll']['estimate']
                assert abs(pr['nll_delta']-chk)<1e-12
    assert files==d['completed_batches']
    dest=OUT/'finalists.json'
    obj=dict(scope='descriptive five-arm common 488-title cohort, no new ranking or gate',source=sha(Path(__file__)),
             freeze=d['freeze_sha256'],decision=sha(decision_file),batches=files,seed=SEED,paired_draws=DRAWS,
             confidence='nominal pointwise two-sided article bootstrap percentile intervals',studies=results)
    update(dest,json.dumps(obj,indent=2,allow_nan=False)+'\n')
    doc=['# Terminal five-arm comparison on 488 common articles',
         '[E] Five methods were scored on all 488 articles on both models. The following tables use those existing records. The NLL difference is the difference of summed causal losses divided by the common target count. Positive differences indicate higher loss. Application bytes include both communication legs, their headers, route metadata and scales, including traffic for the final unscored position. Logit RMS error uses all vocabulary entries at scored positions. Route changes count unequal unordered top-eight expert sets at every valid layer and position. The reference for logit and route changes is grouped BF16. [All metrics and source hashes](results/finalists.json) · [Source](finalists.py)']
    for model,label in [('olmoe','OLMoE'),('granite','Granite')]:
        r=results[model]
        doc+=['## '+label,f"[E] {N} paired articles and {r['targets']:,} scored targets.",
              '| Method | NLL | PPL | Accuracy | Logit RMSE | Routes changed | Dispatch B/target | Return B/target | Total B/target |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k,q in r['metrics'].items():
            doc[-1]+=f"\n| {NAMES[k]} | {q['nll']:.6f} | {q['ppl']:.3f} | {q['accuracy']:.2%} | {q['logit_rmse']:.4f} | {q['route_change_fraction']:.2%} | {q['dispatch_B_per_target']:,.1f} | {q['return_B_per_target']:,.1f} | {q['total_B_per_target']:,.1f} |"
        doc.append('| Left minus right | NLL difference [nominal 95% interval] | Total B/target difference [nominal 95% interval] |\n|---|---:|---:|')
        for c in r['contrasts']:
            lo,hi=c['nll_CI95'];lb,hb=c['total_B_delta_CI95']
            doc[-1]+=f"\n| {NAMES[c['left']]} − {NAMES[c['right']]} | {c['nll_delta']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {c['total_B_delta_per_target']:+,.1f} [{lb:+,.1f}, {hb:+,.1f}] |"
    doc+=['[E] The extra NLL effect of feedback conditional on prediction was −0.001902 nat/target on OLMoE and +0.002980 on Granite. Both nominal intervals include zero. Both predictive methods improved NLL over the same-rate ordinary codec in the displayed article comparisons. These descriptive comparisons carry no familywise or interim-look adjustment. The 20,000 bootstrap draws resample entire paired titles, with the same resampled titles for both models. [Paired records](results/finalists.json)',
          '[F] The registered four-bit sample size was 488 for OLMoE and 2,360 for Granite. At its fixed look, neither OLMoE predictive method established noninferiority to joint FP8 under the registered .00625 one-sided candidate-level α and the requirement that both t and bootstrap upper bounds clear log(1.005). The larger of the two bounds was 0.009941 for prediction and 0.007815 for prediction plus feedback, above the 0.004988 margin. The Granite four-bit observations at 488 are interim, and its remaining predictive arms stopped because both models had to qualify. Ordinary four-bit continued to supply matched control data after it lost eligibility as a candidate. The phase decision remains FAIL. [Registered decision](../design/looks/look00488.json) · [Protocol](../design/PROTOCOL.md)']
    update(HERE/'FINALISTS.md','\n\n'.join(doc)+'\n')
    print('Verified 122 batches, 488 common articles per architecture, five methods and five contrasts per model.')


if __name__=='__main__':main()
