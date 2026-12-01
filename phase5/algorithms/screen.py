"""Fit layer maps and score causal packet choices on separate captured dev articles."""
import argparse
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file
from base import OUT,CACHE,read,save,filehash
from fit import load_pairs
from predict import weights,project,mode,raw_quant

def pairs(model,split,layer):
    if model=="olmoe" and split=="dev":t=load_pairs(split,layer)
    else:t=load_file(str(CACHE/model/split/f"{layer:02}.safetensors"))
    g=t["gates"];raw=t["raw"];ex=t["experts"].long();n=64 if model=="olmoe" else 32
    tok=torch.arange(len(ex));keys,inv=(tok[:,None]*8+ex//(n//8)).flatten().unique(sorted=True,return_inverse=True)
    y=torch.zeros(len(keys),raw.shape[-1]).index_add_(0,inv,(raw*g[:,:,None]).flatten(0,1).float()).bfloat16().float()
    r=keys//8;s=keys%8;keep=t["rows"][r]%8!=s
    return t,r[keep],s[keep],y[keep]
def errors(y,q):
    return (y-q).square().sum(1).double()
def stream(model,split,cal=None):
    results=[];nl=16 if model=="olmoe" else 24
    for l in range(nl):
        t,r,s,y=pairs(model,split,l);row=t["rows"][r].long();docs=t["document"][r].long()
        en=y.square().sum(1).double().clamp_min(1e-24);plain=[]
        for k in range(0,len(y),128):
            sl=slice(k,k+128);_,q=raw_quant(y[sl],row[sl],s[sl],l);plain.append(errors(y[sl],q))
        plain=torch.cat(plain);d={}
        for name in (("mean","shared32") if split=="fit" else ("mean","shared32","shared8","shared16","int8","latent")):
            w=weights(model,name,l)
            p=project(t["h"],t["experts"],t["gates"],w,r,s,8,name)
            alphas={k:[] for k in (["on","energy","partial","range","sample"] if split=="fit" else ["on","energy","partial","range","sample","oracle"] if name in ("mean","shared32") else ["on"])}
            errs={k:[] for k in alphas}
            for k in range(0,len(y),128):
                sl=slice(k,k+128);codes={};local={}
                for a in (1.,.5) if "partial" in alphas else (1.,):
                    _,q=raw_quant(y[sl]-a*p[sl],row[sl],s[sl],l)
                    local[a]=errors(y[sl],q+a*p[sl])
                local[0.]=plain[sl]
                for policy in alphas:
                    a=((local[1.]<=local[0.]).float() if policy=="oracle" else mode(policy,y[sl],p[sl],row[sl],s[sl],l))
                    alphas[policy].append(a)
                    v=torch.where(a==1,local[1.],local[0.])
                    if policy=="partial":v=torch.where(a==.5,local[.5],v)
                    errs[policy].append(v)
            ad={k:torch.cat(v) for k,v in alphas.items()};ed={k:torch.cat(v) for k,v in errs.items()}
            rel=lambda x:float((x/en).mean())
            static=rel(ed["on"])<=rel(plain)
            if split=="dev" and name in ("mean","shared32"):
                rng=torch.Generator().manual_seed(51012+l);mapped=ad["energy"][torch.randperm(len(y),generator=rng)]
                ed["matched_random"]=torch.where(mapped==1,ed["on"],plain);ad["matched_random"]=mapped
                ed["static"]=ed["on"] if cal[l][name]["static"] else plain;ad["static"]=torch.full((len(y),),float(cal[l][name]["static"]))
            def sums(v):
                return torch.bincount(docs,weights=v,minlength=48 if split=="fit" else 12).tolist()
            d[name]=dict(static=static,rates={k:float(v.mean()) for k,v in ad.items()},
                full={k:dict(sse=float(v.sum()),relative_sum=float((v/en).sum()),histogram=[int((ad[k]==q).sum()) for q in (0,.5,1)],
                                doc_sse=sums(v),doc_relative=sums(v/en)) for k,v in ed.items()})
        results.append(dict(layer=l,count=len(y),ordinary_sse=float(plain.sum()),ordinary_relative_sum=float((plain/en).sum()),source_sse=float(en.sum()),**d))
        print(model,split,l,flush=True)
    return results
@torch.inference_mode()
def main(model):
    torch.set_num_threads(1);fit=stream(model,"fit");save(OUT/(model+"_cal.json"),fit)
    dev=stream(model,"dev",fit);save(OUT/(model+"_screen.json"),dev)
    summary={}
    plain=sum(d["ordinary_sse"] for d in dev);rel=sum(d["ordinary_relative_sum"] for d in dev);count=sum(d["count"] for d in dev)
    for name in ("mean","shared32","shared8","shared16","int8","latent"):
        summary[name]={}
        for pol in dev[0][name]["full"]:
            z=[d[name]["full"][pol] for d in dev];summary[name][pol]=dict(sse_ratio=sum(s["sse"] for s in z)/plain,
               relative_error_ratio=sum(s["relative_sum"] for s in z)/rel,use_rate=sum(d["count"]*d[name]["rates"][pol] for d in dev)/count)
    save(OUT/(model+"_screen_summary.json"),dict(rows=count,metrics=summary));print(summary,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("model");main(a.parse_args().model)
