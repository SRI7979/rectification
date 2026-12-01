"""Measure resident sender and owner prediction, with actual Metal command-buffer timestamps."""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from apple import IntegerEndpoint,put
from fixed import ROOT,get_predictor,weight_path
from fixtures import make

HERE=Path(__file__).resolve().parent
STAGED=ROOT/'phase5/metal/codec.metal'
DIRECT=ROOT/'phase6/resident/device.metal'
SORT=HERE/'mix_fp.metal'
sys.path.insert(0,str(ROOT/'phase6/resident'))
from timer import timed


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FloatEndpoint:
    """Phase 6 fast batched FP projections, independent gate/bias factors and materialized FP32 output."""
    def __init__(self,lib,w,side):
        self.lib=lib
        self.h,rows,ids,g=side
        self.x,self.rows,self.ids,self.g=put(self.h),put(rows),put(ids.int()),put(g)
        n,d=self.h.shape;m=len(rows)
        self.V,self.C,self.U,self.b=(put(w[k].float() if k in ('V','U') else w[k]) for k in ('V','C','U','b'))
        self.x32=torch.empty_like(self.x,dtype=torch.float32)
        self.z=torch.empty((n,32),device='mps',dtype=torch.float32)
        self.lat=torch.empty((m,32),device='mps',dtype=torch.float32)
        self.out=torch.empty((m,d),device='mps',dtype=torch.float32)
        self.p=put(torch.tensor([d,8,5,m,n,0,n*7,32],dtype=torch.int32))
        self.m,self.d=m,d

    def run(self):
        self.x32.copy_(self.x)
        torch.mm(self.x32,self.V,out=self.z)
        self.lib.sorted_mix7(self.z,self.rows,self.ids,self.g,self.C,self.lat,
                            threads=self.m*32,group_size=32)
        torch.mm(self.lat,self.U,out=self.out)
        self.lib.bias6(self.out,self.ids,self.g,self.b,self.p,threads=(self.d,self.m),group_size=(64,1))
        return self.out


def gpu_side(side):
    x,ix,e,g=side
    return put(x),put(ix),put(e.byte()),put(g)


def bytes_used(endpoint):
    if isinstance(endpoint,IntegerEndpoint):
        parts={'weights':[ *endpoint.w.values(), endpoint.ue, endpoint.be, endpoint.info],
               'inputs':[endpoint.h,endpoint.rows,endpoint.ids,endpoint.g],
               'workspaces':[endpoint.z,endpoint.zu,endpoint.mix,endpoint.mu],'output':[endpoint.out]}
    else:
        parts={'weights':[endpoint.V,endpoint.C,endpoint.U,endpoint.b,endpoint.p],
               'inputs':[endpoint.x,endpoint.rows,endpoint.ids,endpoint.g],
               'workspaces':[endpoint.x32,endpoint.z,endpoint.lat],'output':[endpoint.out]}
    return {k:sum(t.numel()*t.element_size() for t in ts) for k,ts in parts.items()}


def individual(programs,seed):
    """Descriptive isolated endpoint timings, separate from the paired two-endpoint decision."""
    rng=random.Random(seed)
    samples={k:{side:[] for side in ('sender','home')} for k in programs}
    for cycle in range(14):
        order=[(k,i,side) for k in programs for i,side in enumerate(('sender','home'))]
        rng.shuffle(order)
        for k,i,side in order:
            dev,host=timed(programs[k][i].run)
            if cycle>=3:samples[k][side].append([dev,host])
    return {k:{side:{'raw_us':raw,'p50':np.median(raw,0).tolist(),'p95':np.percentile(raw,95,axis=0).tolist()}
               for side,raw in sides.items()} for k,sides in samples.items()}


def compare(model,n,lib):
    fp=load_file(str(weight_path(model,5)))
    w=get_predictor(model,5)
    sender,home,trace=make(model,5,n)
    programs={'integer':[IntegerEndpoint(w,*gpu_side(s)) for s in (sender,home)],
              'fp':[FloatEndpoint(lib,fp,s) for s in (sender,home)]}
    assert torch.equal(programs['integer'][0].run().cpu(),programs['integer'][1].run().cpu())
    def both(k):
        for endpoint in programs[k]:
            endpoint.run()
    log=[];samples={k:[] for k in programs};seed=71223+n+(0 if model=='olmoe' else 1)
    rng=random.Random(seed)
    for it in range(38):
        order=list(programs)
        rng.shuffle(order)
        for k in order:
            device,host=timed(lambda:both(k))
            if it>=7:samples[k].append([device,host])
        if it>=7:log.append(order)
    data={k:np.array(v) for k,v in samples.items()}
    delta=data['integer'][:,0]-data['fp'][:,0]
    draw=np.random.default_rng(seed+1).integers(31,size=(20000,31))
    upper=float(np.quantile(np.median(delta[draw],1),.95))
    fp_error=float((programs['fp'][0].out-programs['fp'][1].out).abs().max().item())
    info=dict(model=model,messages=n,home_tokens=len(home[0]),width=w.d,seed=seed,
              trace_path=trace.name,trace_sha256=digest(trace),weights=digest(weight_path(model,5)),
              load=list(os.getloadavg()),fp_endpoint_max_abs=fp_error,order=log,
              samples_us=samples,columns=['device_command_buffer_us','synchronized_wall_us'],
              isolated_endpoints=individual(programs,seed+2),
              resident_tensor_bytes={k:{s:bytes_used(progs[i]) for i,s in enumerate(('sender','home'))}
                                      for k,progs in programs.items()},
              p50={k:np.median(x,axis=0).tolist() for k,x in data.items()},
              p95={k:np.percentile(x,95,axis=0).tolist() for k,x in data.items()},
              median_paired_device_delta_us=float(np.median(delta)),upper95_us=upper,passed=upper<=0)
    print(model,n,info['p50'],upper,flush=True)
    return info


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--registration',type=Path,required=True);a=p.parse_args()
    if not a.registration.is_file() or a.output.exists():raise ValueError('Supply the frozen registration and a new output path')
    torch.set_num_threads(1)
    lib=torch.mps.compile_shader('\n'.join(p.read_text() for p in (STAGED,DIRECT,SORT)))
    rows=[]
    for arch in ('granite','olmoe'):
        for n in (8,96,1024):
            rows.append(compare(arch,n,lib))
    info=dict(kind='two resident M4 endpoints and persistent native GPU buffers',warmups=7,reps=31,torch=str(torch.__version__),
              system=platform.platform(),mps_device=torch.backends.mps.is_available(),registration=digest(a.registration),
              protocol=digest(HERE/'PROTOCOL.md'),sources={str(p.relative_to(ROOT)):digest(p) for p in
              (Path(__file__).resolve(),HERE/'fixed.py',HERE/'fixtures.py',HERE/'apple.py',HERE/'predict.metal',STAGED,DIRECT,SORT,
               ROOT/'phase6/resident/timer.py',ROOT/'phase6/resident/timer.mm')},rows=rows,passed=all(r['passed'] for r in rows))
    a.output.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
