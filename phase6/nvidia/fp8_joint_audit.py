"""Read-only audit of the independent packet gates, counts, order and statistics in a joint run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(path):
    r=json.loads(path.read_text())
    assert r['passed'] and r['source_sha256']==hashlib.sha256(Path(__file__).with_name('fp8_joint.py').read_bytes()).hexdigest()
    assert [d['rank'] for d in r['devices']]==[0,1]
    if r['backend']=='nccl':
        assert len({d['uuid'] for d in r['devices']})==2
        assert len({d['gpu'] for d in r['devices']})==1 and all(d['sm'][0]>=8 for d in r['devices'])
    arms=('bf16_bf16','fp8_fp8','bf16_cached_plan')
    def counts(n,layout):
        return [n, n if layout=='balanced' else (max(1,n//8) if layout=='skew' else 0)]
    def pitches(w,name):
        if name=='bf16_cached_plan':return (w*2,w*2)
        values=w*2 if name=='bf16_bf16' else w+w//64
        return 22+values,16+values
    shape_gates={}
    total=Counter()
    for g in r['gates']:
        w,n,layout,rev,arm=(g[k] for k in ('width','messages','layout','reverse','arm'))
        shape=(w,n,layout,rev)
        bucket=shape_gates.setdefault(shape,{})
        assert arm not in bucket and arm in arms and g['passed'] and len(g['ranks'])==2
        bucket[arm]=g
        ns=counts(n,layout)
        d,t=pitches(w,arm)
        for i,rank in enumerate(g['ranks']):
            assert all(rank['checks'].values()) and len(rank['checks'])==7
            assert rank['tx_dispatch_B']==ns[i]*d and rank['tx_return_B']==ns[1-i]*t
            assert rank['home_elements']==w*ns[i]
            assert rank['return_received']==g['ranks'][1-i]['return_sent']
            total[arm]+=rank['home_elements']
    assert shape_gates
    widths={k[0] for k in shape_gates};sizes={k[1] for k in shape_gates}
    expected={(w,n,load,reverse) for w in widths for n in sizes for load in
              (('balanced','empty_one_side','skew') if n>1 else ('balanced','empty_one_side'))
              for reverse in ((False,True) if n>1 else (False,))}
    assert expected==set(shape_gates)
    for g in shape_gates.values():
        assert set(g)==set(arms)
        for i in (0,1):
            assert g['bf16_bf16']['ranks'][i]['home_output']==g['bf16_cached_plan']['ranks'][i]['home_output']
    if not r['timings']:
        return dict(gate_cells=len(r['gates']),home_elements_per_arm=dict(total),rank_max_samples=0)
    cells={}
    for q in r['timings']:
        w,n,load,arm=(q[k] for k in ('width','messages','layout','arm'))
        assert (w,n,load,False) in shape_gates and load!='empty_one_side' and (w,n,load,arm) not in cells
        data=np.asarray(q['rank_max_samples'])
        assert data.shape==(r['repeats'],len(r['timing_columns'])) and np.isfinite(data).all() and (data>=0).all()
        assert np.array_equal(np.median(data,0),q['p50']) and np.array_equal(np.percentile(data,95,axis=0),q['p95'])
        cells[w,n,load,arm]=data
        ns=counts(n,load);d,t=pitches(w,arm)
        assert q['home_records']==ns
        assert q['bytes_sent_by_rank']==[dict(dispatch=ns[i]*d,returns=ns[1-i]*t) for i in (0,1)]
    expected_cells={(w,n,l,arm) for w,n,l,rev in expected if not rev and l!='empty_one_side' for arm in arms}
    assert set(cells)==expected_cells
    checks=set()
    for row in r['paired_full_host_us']:
        w,n,load,contrast=(row[k] for k in ('width','messages','layout','contrast'))
        arm=contrast.removeprefix('fp8_fp8 minus ')
        assert arm in ('bf16_bf16','bf16_cached_plan')
        key=(w,n,load,arm)
        assert key not in checks
        checks.add(key)
        delta=cells[w,n,load,'fp8_fp8'][:,0]-cells[key][:,0]
        boot=np.random.default_rng(r['seed']+w+n).choice(delta,size=(3000,len(delta)),replace=True)
        assert float(np.median(delta))==row['median_delta_us']
        assert np.array_equal(np.quantile(np.median(boot,1),(.025,.975)),row['paired_bootstrap95_median_delta_us'])
        order=row['order']
        assert len(order)==r['repeats'] and all(sorted(x)==sorted(arms) for x in order)
        for i in range(0,len(order),len(arms)):
            block=order[i:i+len(arms)]
            assert all(len({x[j] for x in block})==len(block) for j in range(len(arms)))
    assert len(checks)*3==len(cells)*2
    return dict(gate_cells=len(r['gates']),timing_cells=len(cells),home_elements_per_arm=dict(total),rank_max_samples=len(cells)*r['repeats'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    print(json.dumps(audit(p.parse_args().report),indent=2))
