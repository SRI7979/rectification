"""Fit sender-side prediction families and test concrete physical packets on held-aside documents."""
import argparse
import os
import time
from pathlib import Path
import json
import sys
import math
import torch
import numpy as np
from safetensors.torch import load_file,save_file
from prediction_capture import H,TRACE,RESULT,save,filehash
from prediction import grouped
from codec import Arm,packet,decode
WIRE=Arm(codec="offset",bits=2,group=32)
PROBES=(3,8,15)

def load(split,layer):
    shards=[];nextdoc=0
    for path in sorted((TRACE/split).glob("batch*/manifest.json")):
        meta=json.loads(path.read_text())
        name=f"{layer:02d}.safetensors";p=path.parent/name
        assert filehash(p)==meta["files"][name]
        d=load_file(str(p));d["document"]+=nextdoc;nextdoc+=len(meta["spec"]["items"]);shards.append(d)
    return {k:torch.cat([s[k] for s in shards]) for k in shards[0]}

def physical(t):
    return {k:(v.bfloat16().contiguous() if isinstance(v,torch.Tensor) else v) for k,v in t.items()}

def paths(t):
    ids=t["experts"].long()
    key=torch.arange(len(ids))[:,None]*8+ids//8
    active,inv=key.flatten().unique(sorted=True,return_inverse=True)
    home=t["rows"].long()%8
    keep=active%8!=home[active//8]
    target=(t["raw"]*t["gates"][:,:,None]).flatten(0,1).float()
    messages=torch.zeros(len(active),H).index_add_(0,inv,target).bfloat16().float()
    return active[keep]//8,active[keep]%8,messages[keep]

def encode(x,rows,ranks,layer):
    return torch.cat([decode(packet(a,WIRE,b,c,layer),WIRE,H) for a,b,c in
                      zip(x.split(96),rows.split(96),ranks.split(96))])

def distortions(x):
    z=x.reshape(-1,32)
    return dict(abs_q=[float(v) for v in torch.quantile(x.flatten()[::17].abs(),torch.tensor([.5,.95,.99,.999])).tolist()],
                group_range_q=torch.quantile(z.amax(1)-z.amin(1),torch.tensor([.1,.5,.9,.99])).tolist(),
                row_peak_over_rms_q=torch.quantile(x.abs().amax(1)/x.square().mean(1).sqrt().clamp_min(1e-20),torch.tensor([.5,.9,.99])).tolist())

def score(dev,pair,w,layer):
    rows,send,y=pair;g=dev["gates"];ids=dev["experts"].long()
    t=time.perf_counter()
    p=grouped(dev["h"],ids,g,w,rows,send)
    dt=time.perf_counter()-t
    residual=y-p;d=dev["document"][rows].long();phy=encode(residual,dev["rows"][rows].long(),send,layer)
    err=p+phy-y
    bydoc=torch.zeros(int(d.max())+1,4,dtype=torch.float64)
    bydoc.index_add_(0,d,torch.stack([y.square().sum(1),residual.square().sum(1),err.square().sum(1),torch.ones(len(y))],1).double())
    cent=(y-y.mean(0)).square().sum(dtype=torch.float64).item()
    # Separate expert-level R² against actual gate-weighted BF16 outputs.
    r=torch.arange(len(g))[:,None].expand_as(ids).reshape(-1)
    esc=grouped(dev["h"],ids,g,w,r,ids.flatten(),64)
    truth=(dev["raw"]*g[:,:,None]).flatten(0,1).float()
    e=ids.flatten();counts=torch.bincount(e,minlength=64)
    mu=torch.zeros(64,H).index_add_(0,e,truth)/counts[:,None].clamp_min(1)
    stat=torch.stack([(esc-truth).square().sum(1),(truth-mu[e]).square().sum(1),truth.square().sum(1)],1)
    sums=torch.zeros(64,3,dtype=torch.float64).index_add_(0,e,stat.double())
    return dict(doc_energy_residual_quant_count=bydoc.tolist(),centered_energy=cent,
                expert_error_centered_energy_energy=sums.tolist(),expert_counts=counts.tolist(),predict_s=dt,
                residual_shape=distortions(residual),signal_shape=distortions(y))

def params(t,nexperts=64):
    x=t["h"].float();g=t["gates"].float();ex=t["experts"].long();raw=t["raw"]
    index=[torch.where(ex==e) for e in range(nexperts)]
    mx=torch.zeros(nexperts,x.shape[-1]);my=torch.zeros_like(mx);diag=torch.zeros_like(mx);scalar=torch.zeros(nexperts,1)
    for e,(i,j) in enumerate(index):
        if not len(i):continue
        # Fit conditional loss per slot weighted by its squared BF16 gate.
        a=g[i,j].square();a=a/a.sum().clamp_min(1e-30)
        X=x[i];Y=raw[i,j].float()
        mx[e]=a@X;my[e]=a@Y
        xc=X-mx[e];yc=Y-my[e]
        var=(a[:,None]*xc.square()).sum(0);cov=(a[:,None]*xc*yc).sum(0)
        diag[e]=cov/(var+.25*var.mean()+1e-10);scalar[e]=cov.sum()/(1.25*var.sum()+1e-10)
    return x,g,ex,index,mx,my,diag,scalar

def pca(z,r,seed):
    torch.manual_seed(seed)
    v=torch.pca_lowrank(z,q=min(r+8,*z.shape),center=True,niter=2)[2]
    return v[:,:r].bfloat16().float().contiguous()

def shared(t,f,rank,diagonal,layer,nexperts=64):
    x,g,ex,index,mx,my,_,_=f
    ix=torch.arange(len(x));j=ix%8
    sub=t["raw"][ix,j].float()-my[ex[ix,j]]
    V=pca(x,rank,41801+layer);U=pca(sub,rank,41821+layer)
    C=torch.zeros((nexperts,rank) if diagonal else (nexperts,rank,rank));b=my.clone()
    for e,(i,j) in enumerate(index):
        if not len(i):continue
        z=(x[i]-mx[e])@V
        v=(t["raw"][i,j].float()-my[e])@U
        a=g[i,j].square();a=a/a.sum().clamp_min(1e-30)
        zz=z.T@(a[:,None]*z);rho=.125*zz.diag().mean()+1e-7
        c=((a[:,None]*z*v).sum(0)/(zz.diag()+rho) if diagonal else
           torch.linalg.solve(zz+rho*torch.eye(rank),z.T@(a[:,None]*v)))
        C[e]=c.bfloat16().float();m=mx[e]@V
        b[e]-=((m*C[e]) if diagonal else (m@C[e]))@U.T
    return physical(dict(kind="shared-diag" if diagonal else "shared",V=V,U=U.T,C=C,b=b))

def expert(t,f,layer):
    x,g,ex,index,mx,my,_,_=f
    # Supervised output PCA + weighted ridge in the dual. Every resulting map has rank <= r.
    ranks=(8,16,32,128)
    out={r:dict(kind="expert",A=torch.zeros(64,H,r,dtype=torch.bfloat16),
                B=torch.zeros(64,r,H,dtype=torch.bfloat16),b=my.bfloat16().clone()) for r in ranks}
    for e,(i,j) in enumerate(index):
        if len(i)<2:continue
        a=g[i,j];a=a/a.square().mean().sqrt().clamp_min(1e-18)
        X=(x[i]-mx[e])*a[:,None];Y=(t["raw"][i,j].float()-my[e])*a[:,None]
        K=X@X.T;rho=.12*K.diag().mean()+1e-5
        # Dominant response directions via bounded-size randomized PCA.
        k=min(128,len(i)-1)
        torch.manual_seed(41701+layer*64+e)
        B=torch.svd_lowrank(Y,q=min(k+8,len(i)),niter=1)[2][:,:k].T.bfloat16().float().contiguous()
        Z=Y@B.T;A=(X.T@torch.cholesky_solve(Z,torch.linalg.cholesky(K+rho*torch.eye(len(i))))).bfloat16().float()
        for r,w in out.items():
            n=min(k,r);w["A"][e,:,:n]=A[:,:n];w["B"][e,:n,:]=B[:n,:]
            w["b"][e]=(my[e]-(mx[e]@A[:,:n])@B[:n,:]).bfloat16()
    return out

def layer_ridge(t,f):
    x,g,ex,index,mx,my,_,_=f
    # Fit an unconstrained shared map on 512 stratified fit positions via its exact dual.
    ix=torch.linspace(0,len(x)-1,steps=min(len(x),512)).long()
    X=x[ix];Y=(t["raw"][ix].float()*g[ix,:,None]).sum(1)/g[ix].sum(1,keepdim=True).clamp_min(1e-12)
    xbar=X.mean(0);ybar=Y.mean(0);X=X-xbar;Y=Y-ybar
    K=X@X.T;rho=.12*K.diag().mean()+1e-5
    B=torch.cholesky_solve(Y,torch.linalg.cholesky(K+rho*torch.eye(len(K)))).bfloat16().float()
    return physical(dict(kind="layer",A=X.T,B=B,b=(ybar-(xbar@X.T)@B)[None].expand(64,-1).clone()))

def run(layer):
    outpath=RESULT/f"layer{layer:02d}.json"
    if outpath.exists():return
    train=load("fit",layer);dev=load("dev",layer);pair=paths(dev)
    start=time.perf_counter();f=params(train);base=time.perf_counter()-start
    x,g,ex,index,mx,my,diag,scalar=f
    results={}
    def test(name,w,s,store=True):
        q=score(dev,pair,w,layer)
        q.update(fit_seconds=s,parameters=sum(v.numel() for v in w.values() if isinstance(v,torch.Tensor)),
                 param_bytes=sum(v.nbytes for v in w.values() if isinstance(v,torch.Tensor)))
        if store and w["kind"]!="none":
            dst=RESULT/"models"/name;dst.mkdir(parents=True,exist_ok=True)
            save_file({k:v.contiguous() for k,v in w.items() if isinstance(v,torch.Tensor)},str(dst/f"{layer:02d}.safetensors"))
        results[name]=q
    test("zero",{"kind":"none"},0)
    test("mean",physical(dict(kind="mean",b=my)),base)
    for name,D in (("scalar",scalar),("diag",diag)):
        D=D.bfloat16().float()
        test(name,physical(dict(kind=name,b=my-mx*D,D=D)),base)
    for r,diagonal in ((8,False),(32,False),(32,True)):
        st=time.perf_counter();w=shared(train,f,r,diagonal,layer)
        test(f"{'sharedD' if diagonal else 'shared'}{r}",w,base+time.perf_counter()-st)
    if layer in PROBES:
        st=time.perf_counter();w=layer_ridge(train,f);test("layer_ridge",w,time.perf_counter()-st,False)
        st=time.perf_counter();pool=expert(train,f,layer);span=time.perf_counter()-st
        for r,w in pool.items():test("expert"+str(r),w,base+span,False)
    save(outpath,dict(layer=layer,fit_positions=len(x),dev_positions=len(dev["h"]),
                      methods=results,seconds=time.perf_counter()-start))
    s0=np.array(results["zero"]["doc_energy_residual_quant_count"]).sum(0)[2]
    print(layer,{k:round(np.array(v["doc_energy_residual_quant_count"]).sum(0)[2]/s0,3) for k,v in results.items()},flush=True)

if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("--threads",type=int,default=1);args.add_argument("--layers",nargs="*",type=int)
    opt=args.parse_args();torch.set_num_threads(opt.threads)
    for l in (opt.layers if opt.layers is not None else [3,8,15,*[i for i in range(16) if i not in PROBES]]):run(l)
