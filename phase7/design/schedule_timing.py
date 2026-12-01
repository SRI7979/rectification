"""Conditional M4 benchmark of full versus sparse two-endpoint prediction across every layer."""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
import random
import sys

import numpy as np
import torch
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'phase7/integer'))
from bench import FloatEndpoint,STAGED,DIRECT,digest,make,timed,weight_path


def describe(endpoint,side,pars):
    h,row,ids,g=side
    n,d=h.shape;m=len(row);k=int((ids>=0).sum());r=32
    used=ids[ids>=0].unique().numel()
    # The expansion's bias kernel reads/writes out once. Each active expert has a C term and mean.
    flop=2*r*d*(n+m)+2*k*(r*r+r+d)+m*d
    # Ideal per-layer floor if each distinct touched weight block is read once, keeping common data resident.
    params=4*(2*d*r)+2*used*(r*r+d)
    activation=h.nbytes+row.nbytes+ids.nbytes+g.nbytes+endpoint.out.nbytes
    storage=sum(a.nbytes for a in (endpoint.V,endpoint.U,endpoint.C,endpoint.b))
    workspace=sum(a.nbytes for a in (endpoint.x32,endpoint.z,endpoint.lat,endpoint.out))
    return dict(tokens=n,remote_returns=m,expert_slots=k,distinct_experts=used,fp_ops=flop,
                touched_weight_floor_bytes=params,input_output_floor_bytes=activation,
                installed_weights_bytes=storage,persistent_working_bytes=workspace,disabled_zero_output_bytes=endpoint.out.nbytes)


def measure(arch,bits,masks,lib):
    methods=['full','scheduled'];n=1024
    rows=[];program=[]
    for l,enabled in enumerate(masks):
        sender,home,path=make(arch,l,n)
        pars=load_file(str(weight_path(arch,l)))
        endpoints=[FloatEndpoint(lib,pars,side) for side in (sender,home)]
        for x in endpoints:x.p[2]=l
        cost=[describe(ep,side,pars) for ep,side in zip(endpoints,(sender,home))]
        rows.append(dict(layer=l,predict=enabled,trace_sha256=digest(path),weights_sha256=digest(weight_path(arch,l)),endpoints=cost))
        program.append(endpoints)
    maskcopies=[tuple(bool(x) for x in masks),tuple(bool(x) for x in masks)]
    def run(k):
        for l,ep in enumerate(program):
            for endpoint,policy in zip(ep,maskcopies):
                if k=='full' or policy[l]:endpoint.run()
                else:endpoint.out.zero_()
    samples={k:[] for k in methods};orders=[];rng=random.Random(710411)
    torch.mps.synchronize();resident_bytes=torch.mps.current_allocated_memory()
    for block in range(38):
        order=methods.copy();rng.shuffle(order)
        for k in order:
            dt,wall=timed(lambda:run(k))
            if block>=7:samples[k].append([dt,wall])
        if block>=7:orders.append(order)
    values={k:np.asarray(v) for k,v in samples.items()}
    d=values['scheduled'][:,0]-.5*values['full'][:,0]
    idx=np.random.default_rng(710411).integers(len(d),size=(20000,len(d)))
    up=float(np.quantile(np.median(d[idx],axis=1),.95))
    cost={}
    for k in methods:
        active=[ep for row in rows if row['predict'] or k=='full' for ep in row['endpoints']]
        skipped=[ep for row in rows if k!='full' and not row['predict'] for ep in row['endpoints']]
        cost[k]={field:sum(v[field] for v in active) for field in ('fp_ops','touched_weight_floor_bytes','input_output_floor_bytes')}
        cost[k]['disabled_zero_writes']=sum(v['disabled_zero_output_bytes'] for v in skipped)
    return dict(arch=arch,bits=bits,layers=rows,endpoint_mask_bytes=2*((len(rows)+7)//8),operations=cost,
                resident_torch_mps_bytes=resident_bytes,active_layers=sum(masks),order=orders,
                columns=['two_endpoint_command_buffer_us','two_endpoint_synchronized_wall_us'],samples=samples,
                p50={k:np.median(v,axis=0).tolist() for k,v in values.items()},p95={k:np.percentile(v,95,axis=0).tolist() for k,v in values.items()},
                upper95_paired_scheduled_minus_half_full_us=up,passed=up<=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--decision',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();dec=json.loads(a.decision.read_text())
    if a.output.exists():raise FileExistsError(a.output)
    assert dec['stop'] and dec['outcome'] in ('PARTIAL','SUCCESS') and dec['freeze_sha256']==digest(HERE/'freeze.json')
    # Only the independently released, lock-bound final JSON can select the tested rate.
    assert a.decision.resolve()==(HERE/'looks'/f'look{dec["n"]:05d}.json').resolve()
    bit='4' if dec['outcome']=='PARTIAL' else dec['winner'][-1]
    lock=json.loads((HERE/'wp4_supplement.json').read_text())
    assert lock['supplement_sha256']==digest(HERE/'WP4_SCHEDULE.md')
    fit=HERE/'development_masks.json';info=json.loads(fit.read_text())
    mask_lock=json.loads((HERE/'wp4_masks_lock.json').read_text())
    assert mask_lock['fitted_policy']==digest(fit) and mask_lock['preregistration']==digest(HERE/'wp4_supplement.json')
    assert info['design_sha256']==digest(HERE/'wp4_supplement.json')
    assert all(digest(ROOT/path)==v for path,v in info['sources'].items())
    torch.set_num_threads(1)
    if not torch.backends.mps.is_available():raise RuntimeError('A real local Metal device is required')
    lib=torch.mps.compile_shader(STAGED.read_text()+'\n'+DIRECT.read_text());records=[]
    for arch in ('olmoe','granite'):
        records.append(measure(arch,int(bit),info['models'][arch]['enabled'][bit],lib))
        gc.collect();torch.mps.empty_cache()
    paths=[Path(__file__),ROOT/'phase7/integer/bench.py',ROOT/'phase7/integer/fixtures.py',ROOT/'phase7/integer/apple.py',
           ROOT/'phase6/resident/timer.py',ROOT/'phase6/resident/timer.mm',STAGED,DIRECT]
    obj=dict(decision_sha256=digest(a.decision),policy_sha256=digest(fit),torch=str(torch.__version__),system=platform.platform(),load=os.getloadavg(),
             sources={str(f.relative_to(ROOT)):digest(f) for f in paths},results=records,passed=all(r['passed'] for r in records),
             scope='Isolated two-endpoint M4 predictor component, 1024 remote messages per layer, resident operands, preallocated zero buffers for inactive layers.')
    with a.output.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
