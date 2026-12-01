"""Paired fixed-trajectory OLMoE screen for router features, with real fitted packets."""
from pathlib import Path
from time import perf_counter
import torch
from safetensors import safe_open
from shared import OUT,HERE,P4,CACHE4,filehash,read,write
from protocol import dispatch
from layer import ARMS,make_predictions
from routefit import factors,projects
from prediction_fit import load,paths
from study4 import fitted
from wire4 import encode4,decode4

@torch.inference_mode()
def main():
    torch.set_num_threads(1);fit=read(OUT/'fit.json')
    assert all(filehash(HERE/'weights'/n)==v for n,v in fit['artifacts'].items())
    models=['bf16_fitted','bf16_shared32_plain','bf16_route','bf16_paid','bf16_oracle']
    arms=[a for a in ARMS if a.name in models]
    cache=read(CACHE4/'model.safetensors.index.json')['weight_map'];by={}
    for l in range(16):
        t=load('dev',l);ids=t['experts'].long();g=t['gates'];hidden=t['h']
        assert torch.equal(t['rows'].long(),torch.arange(len(hidden)))
        keyname=f'model.layers.{l}.mlp.gate.weight'
        with safe_open(str(CACHE4/cache[keyname]),framework='pt') as f:
            logits=torch.nn.functional.linear(hidden,f.get_tensor(keyname))
        pos,s,y=paths(t);keys=pos*8+s
        allkeys=(torch.arange(len(hidden))[:,None]*8+ids//8).flatten().unique(sorted=True)
        remote=torch.where(allkeys%8!=(allkeys//8)%8)[0];assert torch.equal(keys,allkeys[remote])
        for a in arms:
            latent=projects(logits,factors(l)) if a.predictor=='paid' else None
            buckets,_,_,_,sizes,_=dispatch(hidden,ids,g,allkeys,remote,64,l,'bf16',latent)
            start=perf_counter()
            sp,hp=make_predictions(a,buckets,hidden,logits,keys,l)
            pt=perf_counter()-start
            q=[]
            for group in range(0,len(keys),128):
                j=slice(group,group+128);wire=encode4(y[j]-sp[j],fitted,pos[j],s[j],l)
                q.append(decode4(wire,fitted,2048,l)+hp[j])
            err=y-torch.cat(q);doc=t['document'][pos].long()
            def bins(v):return torch.bincount(doc,weights=v.double(),minlength=12).tolist()
            v=dict(messages=bins(torch.ones(len(y))),signal_sse=bins(y.square().sum(1)),
                residual_sse=bins((y-sp).square().sum(1)),error_sse=bins(err.square().sum(1)),
                per_message_relative_sse=bins(err.square().sum(1)/y.square().sum(1).clamp_min(1e-30)),
                dispatch_bytes=bins(sizes),prediction_s=pt,endpoint_max=float((sp-hp).abs().max()))
            by.setdefault(a.name,[]).append(v)
        print('fixed layer',l,flush=True)
    write(OUT/'fixed.json',dict(development=filehash(P4/'results/dev.json'),source=filehash(HERE/'fixed.py'),
        fit=filehash(OUT/'fit.json'),observations=by))
if __name__=='__main__':main()
