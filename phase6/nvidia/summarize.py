"""Matched randomized-block effects on full request latency, resampling timing blocks as units."""
import json,sys
from pathlib import Path
import numpy as np
def calculate(root):
    grouped={}
    for p in sorted(root.glob('live-*-block*/rank0.json')):
        r=json.loads(p.read_text());s=r['settings'];assert r['passed']
        key=f"{s['model']}-B{s['batch']}-L{s['prompt']}-G{s['generate']}"
        grouped.setdefault(key,[]).append(r['measurement'])
    rng=np.random.default_rng(61718);result={}
    for k,blocks in grouped.items():
        base='grouped_bf16';n=len(blocks);ix=rng.integers(n,size=(20000,n))
        result[k]={}
        for mode in blocks[0]:
            a=np.array([b[mode]['request_ms_p50'] for b in blocks]);b=np.array([b[base]['request_ms_p50'] for b in blocks])
            delta=a-b
            result[k][mode]=dict(blocks=n,mean_of_block_median_ms=a.mean(),paired_ms_vs_grouped=delta.mean(),interval95_ms=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist())
    return result
if __name__=='__main__':
    root=Path(sys.argv[1]);r=calculate(root)
    if not r:raise SystemExit('No completed sharded benchmark blocks')
    (root/'paired_latency.json').write_text(json.dumps(r,indent=2)+'\n')
