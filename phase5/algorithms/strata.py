"""Within-layer signal quartile analysis of fixed development paths."""
import torch
import numpy as np
from base import OUT,save
from screen import pairs,project,weights,raw_quant,mode

def run(model):
    res={}
    for name in ["mean","shared32"]:
        data=torch.zeros(4,8,dtype=torch.float64)
        for l in range(16 if model=="olmoe" else 24):
            t,r,s,y=pairs(model,"dev",l);rows=t["rows"][r].long();p=project(t["h"],t["experts"],t["gates"],weights(model,name,l),r,s,8,name)
            signal=y.square().sum(1).double().clamp_min(1e-24);q=torch.quantile(signal,torch.tensor([.25,.5,.75],dtype=torch.float64))
            group=torch.bucketize(signal,q);alpha=mode("energy",y,p,rows,s,l).double()
            direct=[];pred=[]
            for yi,pi,ri,si in zip(y.split(128),p.split(128),rows.split(128),s.split(128)):
                _,qd=raw_quant(yi,ri,si,l);_,qr=raw_quant(yi-pi,ri,si,l)
                direct.append((qd-yi).square().sum(1).double());pred.append((qr+pi-yi).square().sum(1).double())
            plain=torch.cat(direct);err=torch.cat(pred);choose=alpha*err+(1-alpha)*plain
            mat=torch.stack([torch.ones_like(signal),alpha,plain,err,choose,plain/signal,err/signal,choose/signal],1)
            data.index_add_(0,group,mat)
        res[name]=[dict(rows=int(a[0]),prediction_use=float(a[1]/a[0]),on_sse_ratio=float(a[3]/a[2]),energy_sse_ratio=float(a[4]/a[2]),
                 on_relative_ratio=float(a[6]/a[5]),energy_relative_ratio=float(a[7]/a[5])) for a in data]
    return res
if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():save(OUT/"strata.json",{m:run(m) for m in ("olmoe","granite")})
