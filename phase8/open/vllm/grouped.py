"""CPU-assisted reference Q/DQ for the frozen, stateless per-owner vLLM policies."""
import hashlib
import importlib.util
import json
from pathlib import Path
from functools import lru_cache

import torch
from safetensors.torch import load_file

def load(path):return json.loads(path.read_bytes())

@lru_cache(None)
def fitted_solver(root):
    spec=importlib.util.spec_from_file_location("rectification_frozen_fit",root/"phase3/offset.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.fit

def qdq(x,kind,root):
    if not len(x):return x.float()
    if kind=="bf16":return x.bfloat16().float()
    n,width=x.shape
    if kind=="fit4":
        code,s,b=fitted_solver(root)(x.float().reshape(n,-1,64),4)
        return (code*s.float()+b.float()).reshape(n,width)
    b=x.bfloat16().float()
    if kind=="fp8":
        g=b.reshape(n,-1,128);m=g.abs().amax(-1,keepdim=True)
        s=torch.where(m==0,1.,(m/448.).clamp_min(2**-24)).half().float()
        return ((g/s).clamp(-448.,448.).to(torch.float8_e4m3fn).float()*s).reshape_as(b).bfloat16().float()
    if kind=="nv4":
        g=b.reshape(n,-1,16);m=g.abs().amax(-1,keepdim=True)
        row=m.amax(1,keepdim=True)/2688.;row=torch.where(row==0,1.,row)
        block=((m/6.)/row).clamp_max(448.).to(torch.float8_e4m3fn).float()*row
        y=torch.where(block>0,g/torch.where(block>0,block,1.),0.)
        levels=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.]);cut=(levels[1:]+levels[:-1])*.5
        lower=torch.bucketize(y.abs().contiguous(),cut)
        code=lower+((lower%2==1)&(y.abs()==cut[lower.clamp_max(6)]))
        return (torch.copysign(levels[code],y)*block).reshape_as(b).bfloat16().float()
    raise ValueError(f"Unsupported frozen quantizer {kind}")

class Adapter:
    def __init__(self,model,role,root,layer):
        self.root=Path(root).resolve();self.model=model;self.layer=layer
        d=self.root/"phase8/design";p=d/"methods"/(model+".json")
        release=load(d/"confirm-lock.json")
        if hashlib.sha256(p.read_bytes()).hexdigest()!=release["inputs"][model]["methods_sha256"]:
            raise ValueError("Schedule hash does not match confirmation release")
        name=release["roles"][model][role]
        self.spec=load(p)[name][layer];self.width=2048 if model=="olmoe" else 1024
        self.experts=64 if model=="olmoe" else 32;self.bias=None
        if self.spec["feedback"] or self.spec["pred"] not in (False,"route"):
            raise ValueError("This adapter implements only the frozen stateless policies")
        if self.spec["dispatch"] not in ("bf16","fp8","nv4") or self.spec["return"] not in ("bf16","fp8","fit4"):
            raise ValueError("Unknown frozen packet format")
        if self.spec["pred"]=="route":
            m="prediction_results" if model=="olmoe" else "granite_results"
            self.bias=load_file(str(self.root/"phase4"/m/"models/mean"/f"{layer:02}.safetensors"))["b"]
            assert self.bias.shape==(self.experts,self.width) and self.bias.dtype==torch.bfloat16
    def dispatch(self,hidden,home,rank):
        if hidden.dtype!=torch.bfloat16 or hidden.ndim!=2 or hidden.shape[1]!=self.width:raise ValueError("BF16 global rows required")
        x=hidden.cpu().clone();active=home.cpu()!=rank
        x[active]=qdq(x[active],self.spec["dispatch"],self.root).bfloat16()
        return x.to(hidden.device)
    def prediction(self,ids,gates,rank):
        pick=ids//(self.experts//8)==rank
        pred=torch.zeros(len(ids),self.width)
        if self.bias is not None:
            for s in range(ids.shape[1]):
                loc=pick[:,s];pred[loc]+=self.bias[ids[loc,s]].float()*gates[loc,s,None].float()
        return pred,pick.any(1)
    def encode_return(self,partial,ids,gates,home,rank):
        if partial.dtype!=torch.bfloat16 or partial.shape!=(len(ids),self.width) or ids.shape!=(len(partial),8):
            raise ValueError("A weighted native BF16 per-rank reduction and global top-eight route rows are required")
        if gates.shape!=ids.shape or home.shape!=(len(ids),):raise ValueError("Misaligned routes")
        # Model route weights enter the Phase 8 reference as BF16.
        ids=ids.cpu().long();gates=gates.cpu().bfloat16();home=home.cpu()
        pred,active=self.prediction(ids,gates,rank);x=partial.cpu().float();q=torch.zeros_like(x)
        local=(home==rank)&active;remote=(home!=rank)&active;q[local]=x[local]
        q[remote]=qdq(x[remote]-pred[remote],self.spec["return"],self.root)
        return q.to(partial.device)
    def owner_single(self,retained_ids,retained_gates,owner,remote_rank):
        if self.bias is None:return torch.zeros((len(retained_ids),self.width),device=retained_ids.device)
        p,_=self.prediction(retained_ids.cpu().long(),retained_gates.cpu().bfloat16(),remote_rank)
        p[owner.cpu()==remote_rank]=0.
        return p.to(retained_ids.device)
    def combine(self,partial,ids,gates,home,rank):
        # Single-machine golden: independent copies of the retained owner route and sender route.
        q=self.encode_return(partial,ids,gates,home,rank)
        return q+self.owner_single(ids.clone(),gates.clone(),home,rank)
