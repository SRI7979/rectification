"""Real routed development inputs and independent unpacked sender and retained owner fields."""
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from fixed import ROOT
sys.path.insert(0,str(ROOT/'phase6/sideinfo'))
from protocol import encode,decode,fp8,reconstruct


def trace_path(model,layer):
    base=Path.home()/'Library/Caches'
    sub='rectification-phase5/algorithm-traces/granite/dev' if model=='granite' else 'rectification-phase4/pairs/dev/batch00'
    return base/sub/f'{layer:02}.safetensors'


def make(model,layer,n):
    p=trace_path(model,layer)
    E=32 if model=='granite' else 64
    with safe_open(p,framework='pt',device='cpu') as f:
        size=min(n+1,f.get_slice('h').get_shape()[0])
        h,ids,g=(f.get_slice(k)[:size] for k in ('h','experts','gates'))
    home=torch.arange(size)
    owner=ids.long()//(E//8)
    key=(home[:,None]*8+owner).unique()
    key=key[(key%8)!=(key//8%8)][:n]
    if len(key)!=n:
        raise ValueError('Development capture too short for the requested workload')
    row,peer=key//8,key%8
    unique,ix=torch.unique(row,sorted=True,return_inverse=True)
    clean=h[unique]
    kept=reconstruct(*fp8(clean))
    nx=torch.empty((n,h.shape[1]),dtype=torch.bfloat16)
    re=torch.full((n,8),-1,dtype=torch.int32);rg=torch.zeros((n,8),dtype=torch.bfloat16)
    se=re.clone();sg=rg.clone();mask=owner[row]==peer[:,None];counts=mask.sum(1)
    for count in counts.unique().tolist():
        group=torch.where(counts==count)[0];slots=mask[group]
        rid=ids[row[group]][slots].reshape(-1,count).long()
        gate=g[row[group]][slots].reshape(-1,count)
        extra=torch.empty((len(group),0),dtype=torch.bfloat16)
        wire=encode(h[row[group]],rid,gate,extra,row[group],peer[group],layer,'fp8')
        token,where,xr,er,gr,_=decode(wire,layer,h.shape[1],E)
        assert torch.equal(token,row[group]) and torch.equal(where,peer[group])
        nx[group]=xr;se[group,:count]=er.int();sg[group,:count]=gr
        re[group,:count]=rid.int();rg[group,:count]=gate
    assert torch.equal(nx,kept[ix]) and torch.equal(se,re) and torch.equal(sg,rg)
    return (nx,torch.arange(n,dtype=torch.int32),se,sg),(kept,ix.int(),re,rg),p
