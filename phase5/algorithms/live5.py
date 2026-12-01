"""Live independent forwards using physical mode bits. All receiver choices come from packets."""
import argparse
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from base import ROOT,P4,HERE,OUT,read,save,locked,filehash
from environment4 import runner,seed_model,CACHE4
from wire4 import Arm4
from study4 import native,fitted,rotated,cr,dual
from live4 import State4,forward4
from common import Store
import layers
from predict import endpoints,mode,send_packet,receive,flagview

@dataclass(frozen=True)
class Variant(Arm4):
    policy:str="on"
    @property
    def key(self):return super().key+"-"+self.policy
def arm(name,pol="on",history=False):
    return Variant(**asdict(replace(cr(fitted) if history else fitted,
                   prediction=name,method="single" if history else "plain",beta=.3 if history else 0.)),policy=pol)
@lru_cache(None)
def calibration(model):return read(OUT/(model+"_cal.json"))
class AdaptiveState(State4):
    def __init__(self,a,mask,model):
        super().__init__(a,mask);self.model=model
    def combine(self,values,ids,nexperts):
        a=self.arm;nt,_,width=values.shape;b,length=self.mask.shape;layer=len(self.ids)-1
        tokens=torch.where(self.mask.flatten())[0]
        keys,inverse=(tokens[:,None]*a.ranks+ids[tokens].long()//(nexperts//a.ranks)).flatten().unique(sorted=True,return_inverse=True)
        grouped=torch.zeros(len(keys),width).index_add_(0,inverse,values[tokens].flatten(0,1).float()).bfloat16().float()
        rows=keys//a.ranks;remote=torch.where(keys%a.ranks!=rows%a.ranks)[0];sendkeys=keys[remote]
        bydoc=rows[remote]//length
        def aggregate(x):
            return torch.bincount(bydoc,weights=x.double(),minlength=b)
        if a.method=="single" and not self.stores:self.stores=[Store(a.storage,nt,a.ranks,width)]
        self.state_bytes=sum(s.nbytes for s in self.stores)
        cal=calibration(self.model)[layer].get(a.prediction)
        opts=None if not cal else dict(static=cal["static"],rate=cal["rates"]["energy"])
        t0=perf_counter()
        # Offline-static disables both endpoint predictors in skipped layers.
        if a.policy=="static" and not opts["static"]:
            sp=rp=torch.zeros(len(remote),width)
        else:
            sp,rp=endpoints(self.model,a.prediction,layer,self.h,self.gates,ids,sendkeys,a.ranks,nexperts)
        endpoint=(sp-rp).abs().max().item() if len(sendkeys) else 0.
        assert endpoint==0,endpoint
        seconds=perf_counter()-t0;decision=enc=dec=0.;alphas=[];sse=[];signal=[];num_bytes=[]
        self.h=self.gates=None
        for j in range(0,len(sendkeys),128):
            ix=slice(j,j+128);where=remote[ix];key=sendkeys[ix];y=grouped[where]
            stamp=perf_counter();alpha=mode(a.policy,y,sp[ix],rows[where],key%a.ranks,layer,opts)
            decision+=perf_counter()-stamp
            stamp=perf_counter();old=self.stores[0].get(key) if self.stores else 0.
            correction=a.gain*old if self.stores else 0.
            self.store_seconds+=perf_counter()-stamp
            stamp=perf_counter()
            wire,innovation=send_packet(y,sp[ix],alpha,correction,rows[where],key%a.ranks,layer)
            enc+=perf_counter()-stamp
            assert wire.shape[1]==16+width//4+width//8
            stamp=perf_counter();q=receive(wire,rp[ix],layer,rows[where],key%a.ranks);dec+=perf_counter()-stamp
            if self.stores:
                stamp=perf_counter();self.stores[0].put(key,a.beta*old+(1-a.beta)*innovation);self.store_seconds+=perf_counter()-stamp
            grouped[where]=q
            alphas.append(alpha);sse.append((q-y).square().sum(1));signal.append(y.square().sum(1))
            num_bytes.append(torch.full((len(key),),wire.shape[1],dtype=torch.float32))
        concatenate=lambda chunks:torch.cat(chunks) if chunks else torch.empty(0)
        alpha=concatenate(alphas);count=torch.bincount(bydoc,minlength=b);fraction=count.double()/max(len(sendkeys),1)
        owners=ids[tokens].long()//(nexperts//a.ranks)
        slots=torch.bincount(tokens//length,weights=(owners!=tokens[:,None]%a.ranks).sum(1).double(),minlength=b)
        rank={"mean":0,"shared8":8,"shared16":16,"shared32":32,"int8":32,"latent":32}[a.prediction]
        active=int(a.policy!="static" or opts["static"])
        macs=2*active*(count*2*width*rank+slots*(width+rank*rank+rank))
        reads=2*active*(count*2*width*rank+slots*(width+rank*rank))
        m=dict(predictor_macs_two_endpoints=macs,unshared_parameter_values_read=reads,remote=count,remote_expert_slots=slots,base_dispatch=count*(2*width+16)+slots*3,
               payload=count*(width//4),scales=count*(width//8),header=count*16,encoded_bytes=aggregate(concatenate(num_bytes)),predicted=aggregate((alpha>0).float()),
               half=aggregate((alpha==.5).float()),bypassed=aggregate((alpha==0).float()),
               direct_sse=aggregate(concatenate(sse)),source_sse=aggregate(concatenate(signal)),endpoint_max=torch.full((b,),endpoint),
               prediction_s=seconds*fraction,decision_s=decision*fraction,encoder_s=enc*fraction,decoder_s=dec*fraction,
               packing_scratch_peak_bytes=torch.zeros(b),state_traffic=count*(2*(width+2*(width//64)) if self.stores else 0))
        self.layers.append(m)
        return torch.zeros(nt,width).index_add_(0,rows,grouped).bfloat16()
def state(a,mask,model):
    return AdaptiveState(a,mask,model) if isinstance(a,Variant) else State4(a,mask)
def extra(model,p):
    s=read(OUT/(model+"_screen_summary.json"))["metrics"][p]
    base=s["energy"]["relative_error_ratio"]
    # Fixed-trace double encoding is an opportunity diagnostic, never a cheap candidate.
    k=min(("range","partial","sample"),key=lambda x:s[x]["relative_error_ratio"])
    return [k] if s[k]["relative_error_ratio"]<.9*base else []
def development(model):
    arms=[native,fitted,rotated,dual(rotated)]
    for p in (["shared32"] if model=="olmoe" else ["mean","shared32"]):
        arms.extend(arm(p,k) for k in ["on","energy","static","random",*extra(model,p)])
    arms.extend(arm(s) for s in ["shared8","shared16","int8","latent"])
    arms.extend([arm("shared32","on",True),arm("shared32","energy",True)])
    return list(dict.fromkeys(arms))
def setup_docs(model,split):
    path=P4/"results/dev.json" if split=="dev" else ROOT/"phase5/inputs/validation.json"
    rows=read(path);docs=rows["items"] if isinstance(rows,dict) else rows
    if model=="granite":
        from transformers import AutoTokenizer
        from granite_prepare import CACHE
        tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
        docs=[dict(id=x["id"],cluster=x["cluster"],ids=tok(x["text"],add_special_tokens=False)["input_ids"]) for x in docs]
    return docs,path
def spec(a):return dict(type="variant" if isinstance(a,Variant) else "historic",**asdict(a))
def fromspec(s):
    s=dict(s);k=s.pop("type");return (Variant if k=="variant" else Arm4)(**s)
@torch.inference_mode()
def granite_run(model,docs,arms,dest):
    from granite_native import forward
    from granite_eval import adapter,metrics
    batch=runner.Batch(model,docs,dest);t=perf_counter();ref,trace=forward(model,batch.ids);native_sec=perf_counter()-t
    routes=torch.stack([v[0].byte() for v in trace]).reshape(24,*batch.ids.shape,8)
    for a in arms:
        p=dest/(a.key+".json")
        if p.exists():
            existing=read(p);assert existing["input_sha256"]==batch.tag and existing["arm"]==asdict(a)
            continue
        if a.method=="native":st=None;y,tr,sec=ref,trace,native_sec
        else:
            st=state(a,batch.mask,"granite");t=perf_counter();y,tr=forward(model,batch.ids,adapter(st));sec=perf_counter()-t
        items=metrics(batch,ref,routes,y,tr,st)
        for r in items:r["route_changed"]=r["changed"]
        save(p,dict(input_sha256=batch.tag,arm=asdict(a),items=items,seconds=sec,
              persistent_state_bytes=st.state_bytes if st else 0,padded_positions=batch.ids.numel()))
        print(dest.name,a.key,round(sum(i["nll_sum"] for i in items)/sum(i["tokens"] for i in items),5),flush=True)
        del y,tr,st
def main(model,split):
    if split=="dev":arms=development(model)
    else:
        lock=read(HERE/"freeze.json");arms=[fromspec(s) for s in lock["arms"][model]]
    docs,path=setup_docs(model,split);out=OUT/model/split
    if split=="validation":
        assert read(path)["algorithm_freeze"]==filehash(HERE/"freeze.json")
        for rel,digest in lock["source_sha256"].items():assert filehash(HERE/rel)==digest,rel
        for rel,digest in lock["calibration_sha256"].items():assert filehash(HERE/rel)==digest,rel
        from fit import weightpath
        hweights=read(OUT/(model+"_fit.json"))["weights"]
        for name in {a.prediction for a in arms if a.prediction}:
            source="shared32" if name=="latent" else name
            for l,dig in enumerate(hweights[source]):assert filehash(weightpath(model,source,l))==dig
    locked(out/"plan.json",dict(split=split,model=model,inputs_sha256=filehash(path),arms=[spec(a) for a in arms],
                                      article_ids=[i["id"] for i in docs]))
    if model=="granite":
        from granite_native import load
        net=load()
    else:net=seed_model(CACHE4)
    block=len(docs) if split=="dev" else 16
    for j in range(0,len(docs),block):
        chunk=docs[j:j+block];dest=out/f"batch{j//block:02}"
        if model=="granite":granite_run(net,chunk,arms,dest)
        else:
            with patch.object(layers,"expert_forward",forward4):
                layers.evaluate(net,chunk,arms,dest,lambda a,m:state(a,m,"olmoe"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["olmoe","granite"]);p.add_argument("split",choices=["dev","validation"]);a=p.parse_args();main(a.model,a.split)
