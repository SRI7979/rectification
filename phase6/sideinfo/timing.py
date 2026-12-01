"""Timed isolated CPU operations, using real development routing at two workload sizes."""
from time import perf_counter_ns
import random
import torch
import numpy as np
from shared import OUT,HERE,P4,CACHE4,read,write,filehash
from prediction_fit import load
from safetensors import safe_open
from layer import ARMS,make_predictions
from routefit import factors,projects
from protocol import dispatch,encode,decode,fp8,reconstruct

@torch.inference_mode()
def main():
    torch.set_num_threads(1);l=5;t=load('dev',l);weights=factors(l)
    i=read(CACHE4/'model.safetensors.index.json')['weight_map'];name=f'model.layers.{l}.mlp.gate.weight'
    with safe_open(str(CACHE4/i[name]),framework='pt') as f:logits=torch.nn.functional.linear(t['h'],f.get_tensor(name))
    obs=[]
    for max_returns in [8,96,1024]:
        hidden=t['h'];ids=t['experts'].long();g=t['gates']
        active=(torch.arange(len(ids))[:,None]*8+ids//8).flatten().unique(sorted=True)
        rem=torch.where(active%8!=(active//8)%8)[0][:max_returns]
        n=int((active[rem]//8).max())+1
        hidden=hidden[:n];ids=ids[:n];g=g[:n];lg=logits[:n];keys=active[rem]
        latent=projects(lg,weights);todo={}
        for fmt in ('bf16','fp8'):
            b,_,_,_,sz,c=dispatch(hidden,ids,g,active,rem,64,l,fmt,None)
            for policy in ('bf16_fitted','bf16_route','bf16_paid','bf16_oracle','bf16_shared32_plain'):
                cfg=next(c for c in ARMS if c.name==policy)
                if fmt=='fp8' and cfg.predictor!='shared32':continue
                bb=b if cfg.predictor!='paid' else dispatch(hidden,ids,g,active,rem,64,l,fmt,latent)[0]
                todo[f'{fmt}_{cfg.predictor or "none"}_two_predictions']=lambda b=bb,a=cfg:make_predictions(a,b,hidden,lg,keys,l)
            # Actual bucket serialization and independent decoding, without parity bookkeeping.
            requests=[];buffers=[]
            for bucket in b:
                _,e,v,s,extra=bucket.owner;rows=keys[bucket.keys]//8
                args=(hidden[rows],e,v,extra,rows,s,l,fmt)
                requests.append(args);buffers.append(encode(*args))
            todo[f'{fmt}_pack']=lambda q=requests:[encode(*args) for args in q]
            todo[f'{fmt}_sender_unpack']=lambda q=buffers:[decode(buf,l,2048,64) for buf in q]
            if fmt=='fp8':
                todo['fp8_home_encode_decode_per_active_token']=lambda:reconstruct(*fp8(hidden))
        todo['paid_router_latent_at_home']=lambda:projects(lg,weights)
        raw={n:[] for n in todo};rng=random.Random(63010+max_returns)
        for i in range(15):
            order=list(todo);rng.shuffle(order)
            for key in order:
                t0=perf_counter_ns();todo[key]();delta=(perf_counter_ns()-t0)/1000
                if i>=3:raw[key].append(delta)
        obs.append(dict(messages=len(keys),participating_positions=n,layer=l,raw_us=raw,quantiles_us={k:np.percentile(x,[50,95]).tolist() for k,x in raw.items()}))
    write(OUT/'timing.json',dict(measurement='Single M4 CPU thread, interleaved; three warmups and twelve observations; shared host; traces, predictor arrays and endpoint operands already resident in system memory.',sources={p:filehash(HERE/p) for p in ('timing.py','layer.py','protocol.py','routefit.py')},records=obs))
if __name__=='__main__':main()
