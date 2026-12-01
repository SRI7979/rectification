"""Live OLMoE/Granite on CPU with real return-codec, histories and predictions on Metal."""
import argparse
from contextlib import nullcontext
from time import perf_counter
from unittest.mock import patch
from dataclasses import replace
from cases import *
from backend import Device
from environment4 import seed_model,CACHE4,read,save,filehash,runner
from study4 import native
from live4 import State4
from communication import expert_forward,route
from types import MethodType
import layers
from transformers import AutoTokenizer
from granite_prepare import CACHE as GRANITE_CACHE
import prediction_api
from granite_fit import weights as granite_weights
from granite_native import forward as granite_forward,load as granite_load
from granite_eval import adapter
from functools import lru_cache

from challenger import configure,names,base_for,ExtendedDevice

names=lru_cache(None)(names)

class MetalState(State4):
    def __init__(self,dev,name,mask,model):
        super().__init__(ARMS.get(name,ARMS[base_for(name)]),mask);self.dev=dev;self.name=name;self.model=model;self.history=None;self.path_us=[];self.wire_records=[]
    def record(self,g,ids):
        self.ids.append(ids.byte());self.gates=g
    def combine(self,weighted,ids,nexperts):
        a=self.arm;l=len(self.ids)-1;t,_,d=weighted.shape
        if not a.prediction:self.h=torch.empty((t,d),dtype=torch.bfloat16)
        f=grouping(self.h,ids,self.gates,weighted,nexperts,self.mask)
        if not len(f["keys"]):return f["local"]
        candidate=self.name if self.name in ARMS else base_for(self.name)
        c=Case(self.dev,candidate,f,self.model,l,self.history)
        if self.name not in ARMS:
            variant,gating=names(self.model)[self.name]
            configure(c,self.model,variant,l,gating)
        if self.history is None and c.banks:
            self.history=c.state
            for k in self.history:c.b.remove(k)
        b,seq=self.mask.shape
        keys=f["keys"];remote=torch.bincount(keys//8//seq,minlength=b)
        valid=torch.where(self.mask.flatten())[0]
        owners=ids[valid].long()//(nexperts//8)
        slots=torch.bincount(valid//seq,weights=(owners!=valid[:,None]%8).sum(1).double(),minlength=b).long()
        self.wire_records.append(dict(messages=remote.tolist(),returns=(remote*c.stride).tolist(),
            dispatch=(remote*(2*d+16)+slots*3).tolist(),state_bytes=c.state_bytes,gpu_resident=sum(self.dev.buffers.values())))
        self.path_us.append(float(self.dev.run(c.path)[0][0]))
        out=torch.from_numpy(self.dev.read(c.output,(t,d),"u2")).view(torch.bfloat16)
        c.close();return out
    def close(self):
        if self.history:self.dev.release(self.history)
@torch.inference_mode()
def forward(net,model,name,engine,ids,mask,device):
    a=native if name=="native" else ARMS.get(name,ARMS[base_for(name)])
    st=MetalState(device,name,mask,model) if engine=="metal" else State4(a,mask)
    start=perf_counter()
    if model=="granite":
        with patch.object(prediction_api,"weights",granite_weights):
            y,trace=granite_forward(net,ids,None if name=="native" else adapter(st))
        routes=torch.stack([t[0].byte() for t in trace])
    else:
        def hook(block,x,state):
            if a.prediction:state.h=x.flatten(0,1)
            return expert_forward(block,x,state)
        from types import SimpleNamespace
        with patch.object(layers,"expert_forward",hook):
            _,_,y,_=next(layers.streams(net,SimpleNamespace(ids=ids,mask=mask),[a],lambda *_:st))
        routes=torch.stack(st.ids)
    wall=perf_counter()-start
    times=st.path_us if engine=="metal" else []
    if engine=="metal":st.close()
    return y,routes.reshape(-1,*ids.shape,8),dict(full_ms=wall*1000,gpu_path_us=times,wire=st.wire_records if engine=="metal" else [])
def diff(y,r,ref,rr,tgt):
    y=y.double();d=(y-ref.double())
    return dict(n=len(tgt),nll_sum=float(torch.nn.functional.cross_entropy(y,tgt,reduction="sum")),correct=int((y.argmax(-1)==tgt).sum()),
         logit_sse=float(d.square().sum()),logits=d.numel(),max_abs=float(d.abs().max()),top1_diff=int((y.argmax(-1)!=ref.argmax(-1)).sum()),
         route_changed=int((r.sort(-1).values!=rr.sort(-1).values).any(-1).sum()),routes=r.numel()//8)
def main(model,job):
    check=read(HERE.parent/"results/metal_check.json")
    assert len(check["cases"])==20 and all(filehash(HERE/k)==h for k,h in check["implementation"].items())
    for label in names(model):
        assert all((HERE.parent/f"results/challenger/{model}-{n:04}-{label}.json").exists() for n in (1,8,32,96,256,1024,4096))
    hashes={f:filehash(HERE/f) for f in ("model.py","backend.py","runtime.mm","codec.metal","variants.metal","mean.metal","variants.py","cases.py","challenger.py")}
    hashes["freeze"]=filehash(HERE.parent/"algorithms/freeze.json")
    path=HERE.parent/"inputs/validation.json";inputs=read(path);items=inputs["items"]
    net=granite_load() if model=="granite" else seed_model(CACHE4)
    tok=AutoTokenizer.from_pretrained(GRANITE_CACHE if model=="granite" else CACHE4,local_files_only=True)
    if model=="granite":items=[dict(x,ids=tok(x["text"],add_special_tokens=False)["input_ids"]) for x in items]
    torch.set_num_threads(2);dev=ExtendedDevice(["variants.metal","mean.metal"]);out=HERE.parent/"results/hybrid"/model
    if job=="greedy":
        allrows=[]
        for doc in items[:2]:
            for name in ("native","grouped_bf16","rotated2","rotated_dual","shared32_plain","shared32_single","wide3_cr"):
                for engine in (["reference"] if name=="native" else ["metal","reference"]):
                    ids=doc["ids"][:24].copy();times=[];next_ids=[]
                    for _ in range(6):
                        x=torch.tensor([ids]);y,_,tm=forward(net,model,name,engine,x,torch.ones_like(x).bool(),dev)
                        nxt=int(y[0,-1].argmax());ids.append(nxt);next_ids.append(nxt);times.append(tm)
                    allrows.append(dict(id=doc["id"],name=name,engine=engine,generated=next_ids,times=times))
                    save(out/"greedy.json",dict(inputs=filehash(path),implementation=hashes,rows=allrows))
        return
    for b in range(0,len(items),8):
        docs=items[b:b+8];batch=runner.Batch(net,docs,out);results={}
        yr,rr,time=forward(net,model,"native","reference",batch.ids,batch.mask,dev)
        for name in ["native",*ARMS,*names(model)]:
            target=out/f"batch{b//8:02}-{name}.json"
            if target.exists():
                saved=read(target)
                if saved["inputs_sha256"]!=filehash(path) or saved["implementation"]!=hashes:raise ValueError(f"Stale hybrid result {target}")
                continue
            engines=(["native"] if name=="native" else (["reference","metal"] if b==0 and name in ARMS else ["metal"]))
            rows=[];times={}
            for engine in engines:
                y,r,tm=(yr,rr,time) if name=="native" else forward(net,model,name,engine,batch.ids,batch.mask,dev)
                times[engine]=tm
                for j,doc in enumerate(docs):
                    n=len(doc["ids"]);ix=(j,slice(0,n-1));rx=(slice(None),j,slice(0,n))
                    rec=diff(y[ix],r[rx],yr[ix],rr[rx],batch.ids[j,1:n])
                    row=dict(id=doc["id"],engine=engine,vs_native=rec)
                    if b==0 and engine=="metal" and name in ARMS:
                        row["vs_reference"]=diff(y[ix],r[rx],cy[ix],cr[rx],batch.ids[j,1:n])
                        if name=="grouped_bf16":assert row["vs_reference"]["max_abs"]==0 and row["vs_reference"]["route_changed"]==0
                    rows.append(row)
                cy,cr=y,r
            save(target,dict(model=model,name=name,inputs_sha256=filehash(path),implementation=hashes,rows=rows,timings=times))
            print(model,b,name,flush=True)
    dev.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["olmoe","granite"]);p.add_argument("job",choices=["score","greedy"]);a=p.parse_args();main(a.model,a.job)
