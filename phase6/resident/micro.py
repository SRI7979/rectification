"""Compact, active-only traced microbenchmarks, with comparable stream and command-buffer timing."""
import argparse
import gc
import os
import random
from datetime import datetime,timezone
from packet_check import compact_fixture
from device import *
from cases import Case,fixture
from backend import Device,step

MODELS=('granite','olmoe')
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def now():return datetime.now(timezone.utc).isoformat()
from timer import timed

def interleave(names,run,warm,reps,seed):
    rng=random.Random(seed);out={n:[] for n in names};orders=[]
    for it in range(warm+reps):
        o=list(names);rng.shuffle(o)
        if it>=warm:orders.append(o)
        for n in o:
            pair=run(n)
            if it>=warm:out[n].append(pair)
    return {n:dict(device_us=stats([q[0] for q in vals]),sync_host_us=stats([q[1] for q in vals])) for n,vals in out.items()},orders

def measurement(model,n,reps):
    f=fixture(model,n);t,d=f['h'].shape;warm=5;w=Parameters(model,[5]);w.prepare_gemm();h=f['h'].to('mps')
    cfg={};when=now();alloc=[]
    for name in ('grouped_bf16','rotated2','shared32_single'):
        torch.mps.synchronize();start=perf_counter();b=BufferSet(t,d,name,[5],n);torch.mps.synchronize();allocate=(perf_counter()-start)*1e6
        start=perf_counter();compact_fixture(b,f,5);torch.mps.synchronize();install=(perf_counter()-start)*1e6
        for mode in (('same','rank','gemm_rank') if b.predictive else ('same',)):
            label=name+'/'+mode
            if mode=='gemm_rank':b.prepare_gemm()
            cfg[label]=(b,dict(b.stages(h,5,w,mode)))
        alloc.append(dict(name=name,allocate_initialized_us=allocate,fixture_install_and_route_assembly_us=install,
                          resident_workspace_B=b.hot_bytes(),active_return_B=n*b.stride))
    def path(label):
        for fn in cfg[label][1].values():fn()
    paths,orders=interleave(cfg,lambda tag:timed(lambda:path(tag)),warm,reps,662001+n)
    components={}
    for label,(buff,fs) in cfg.items():
        if label.startswith('shared32') or label=='rotated2/same':
            for key,fn in fs.items():
                for _ in range(3):fn()
                torch.mps.synchronize()
                a=[timed(fn) for _ in range(9)]
                components[label+'/'+key]=dict(device_us=stats([v[0] for v in a]),sync_host_us=stats([v[1] for v in a]))
    idle=[timed(lambda:None) for _ in range(9)]
    return dict(model=model,messages=n,positions=t,width=d,when=when,loadavg=os.getloadavg(),warmups=warm,reps=reps,order=orders,
        paths=paths,stages=components,build_observations=alloc,empty_command_buffer_gpu_us=stats([a[0] for a in idle]),
        two_endpoint_weight_layer_B=w.installed_bytes,gemm_extra_layer_B=w.gemm_bytes,sources=source_hashes())

class Native6(Device):
    def __init__(self):
        super().__init__();self.close()
        self.ctx=self.lib.rl_open((OLD/'codec.metal').read_bytes()+b'\n'+(HERE/'device.metal').read_bytes())
        if not self.ctx:raise RuntimeError(self.lib.rl_error().decode())
def native_bench(model,n,reps):
    f=fixture(model,n);dev=Native6();t,d=f['h'].shape;cases={}
    try:
        for name in ('grouped_bf16','rotated2','shared32_single'):cases[name]=Case(dev,name,f,model,5)
        c=cases['shared32_single'];exp=c.home[-1];z,ids,g,U,bias=list(exp.ids)[:5]
        prm=c.prm;sz=c.new(t*32*4);local=c.combine[0].ids[3]
        reduce=step('reduce_z6',[z,c.table,c.table,c.wire,sz],(1,t,32),prm)
        combine=step('finish6',[c.wire,c.table,c.table,local,c.output,sz,ids,g,U,bias],(d//64,t,64),prm)
        configs={n:c.path for n,c in cases.items()}
        configs['new_owner_rank']=c.sender+c.home[:2]+c.enc+[reduce,combine]
        def run(n):
            g,w=dev.run(configs[n]);return float(g[0]),float(w[0])
        data,order=interleave(configs,run,5,reps,662101+n)
        return dict(model=model,messages=n,device=dev.lib.rl_info(dev.ctx).decode(),paths=data,order=order,
                    source=source_hashes(),timing='Metal command buffer GPUStartTime/GPUEndTime through the sealed Phase 5 runtime')
    finally:
        for c in cases.values():c.close()
        dev.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--sizes',nargs='+',type=int,default=[8,96,1024,4096]);p.add_argument('--models',nargs='+',default=MODELS)
    p.add_argument('--reps',type=int,default=25);a=p.parse_args();torch.set_num_threads(1)
    gate=json.loads((HERE/'results/packet_checks.json').read_text());assert gate['passed'] and gate['hashes']==source_hashes()
    for model in a.models:
        for n in a.sizes:
            for mode,fn in [('mps',measurement),('native',native_bench)]:
                p=HERE/f'results/{mode}-{model}-{n:04}.json'
                data=fn(model,n,a.reps);write(p,data)
                gc.collect();torch.mps.empty_cache()
                print(model,n,mode,{k:round(v['device_us']['p50']) for k,v in data['paths'].items()},flush=True)
if __name__=='__main__':main()
