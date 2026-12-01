"""Quality-only layer-major scoring with private activations, routes and ledgers per arm."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import MethodType
from unittest.mock import patch
import torch
from model import (ARMS,CACHE4,GRANITE_CACHE,HERE,P4,ExtendedDevice,MetalState,State4,adapter,
                   base_for,diff,expert_forward,filehash,granite_forward,granite_load,granite_weights,
                   names,native,prediction_api,read,route,runner,save,seed_model,AutoTokenizer)
from granite_native import actual_routing

SCHEDULE="layer_major_active_interleaved_forward"

class ArmDevice:
    """Reuse compiled pipelines, account and check ownership of every private Metal allocation."""
    def __init__(self,device):
        self.device=device
        self.buffers={}
    def buf(self,value):
        key=self.device.buf(value)
        self.buffers[key]=self.device.buffers[key]
        return key
    def release(self,keys):
        assert all(k in self.buffers for k in keys)
        self.device.release(keys)
        for k in keys:del self.buffers[k]
    def read(self,key,shape,dtype):
        assert key in self.buffers
        return self.device.read(key,shape,dtype)
    def run(self,steps):
        assert all(k in self.buffers for step in steps for k in list(step.ids)[:step.count])
        return self.device.run(steps)
    def close(self):
        # On failure release any partially constructed case belonging to this arm.
        self.release(list(self.buffers))

def sources():
    files=("model.py","backend.py","runtime.mm","codec.metal","variants.metal","mean.metal","variants.py","cases.py","challenger.py")
    regular={f:filehash(HERE/f) for f in files}
    regular["freeze"]=filehash(HERE.parent/"algorithms/freeze.json")
    return regular,regular|{"staged.py":filehash(HERE/"staged.py")}

def plan_ready(model):
    c=read(HERE.parent/"results/metal_check.json")
    assert len(c["cases"])==20 and all(filehash(HERE/k)==h for k,h in c["implementation"].items())
    for label in names(model):
        assert all((HERE.parent/f"results/challenger/{model}-{m:04}-{label}.json").is_file() for m in (1,8,32,96,256,1024,4096))

def configuration(name):
    return native if name=="native" else ARMS.get(name,ARMS[base_for(name)])

def engine_state(name,engine,model,mask,device):
    return (MetalState(ArmDevice(device),name,mask.clone(),model) if engine=="metal" else
            State4(configuration(name),mask.clone()))

def expert(block,x,state):
    if state.arm.prediction:state.h=x.flatten(0,1)
    return expert_forward(block,x,state)

@dataclass
class Stream:
    name:str
    engine:str
    state:object
    h:torch.Tensor
    sec:float

@torch.inference_mode()
def layer_major(net,model,jobs,ids,mask,device,verbose=False):
    """Yield the head and trace for one finished arm at a time, in input order."""
    start=perf_counter();core=net.model;embedded=core.embed_tokens(ids)
    if model=="granite":embedded=embedded*core.embedding_multiplier
    pos=torch.arange(ids.shape[1]);kw=dict(attention_mask=core._update_causal_mask(None,embedded,pos,None,False),
        position_ids=pos[None],use_cache=False,cache_position=pos,position_embeddings=core.rotary_emb(embedded,pos[None]))
    init=perf_counter()-start;streams=[]
    try:
        for name,engine in jobs:
            state=engine_state(name,engine,model,mask,device)
            streams.append(Stream(name,engine,state,embedded.clone(),init))
        for l,layer in enumerate(core.layers):
            for v in streams:
                t=perf_counter();st=v.state
                if model=="olmoe":
                    block=layer.mlp
                    if v.name=="native":
                        v.h,logits=layer(v.h,output_router_logits=True,**kw)
                        st.record(*route(block,logits,v.h.dtype))
                    else:
                        with patch.object(block,"forward",MethodType(lambda b,x:expert(b,x,st),block)):
                            v.h=layer(v.h,**kw)[0]
                else:
                    block=layer.block_sparse_moe
                    if v.name=="native":
                        def capture(_mod,_inputs,routed):
                            e,w,_=actual_routing(routed);st.record(w,e)
                        handle=block.router.register_forward_hook(capture)
                        try:v.h=layer(v.h,**kw)[0]
                        finally:handle.remove()
                    else:
                        with patch.object(block,"forward",MethodType(adapter(st),block)),patch.object(prediction_api,"weights",granite_weights):
                            v.h=layer(v.h,**kw)[0]
                v.sec+=perf_counter()-t
            if verbose:print(model,"layer",l+1,"/",len(core.layers),"active streams",len(streams),flush=True)
        for v in streams:
            t=perf_counter();score=net.lm_head(core.norm(v.h))
            if model=="granite":score=score/net.config.logits_scaling
            v.sec+=perf_counter()-t;v.h=None
            st=v.state
            routes=torch.stack(st.ids).reshape(-1,*ids.shape,8)
            timing=dict(full_ms=1000*v.sec,active_interleaved_seconds=v.sec,timing_mode=SCHEDULE,
                        gpu_path_us=st.path_us if v.engine=="metal" else [],wire=st.wire_records if v.engine=="metal" else [])
            if v.engine=="metal":
                st.close()
                assert not st.dev.buffers
            v.state=None
            yield v.name,v.engine,score,routes,timing
            del score,routes,st
    finally:
        for v in streams:
            if v.engine=="metal" and v.state is not None:v.state.dev.close()

def metrics(y,r,reference,docs,batch):
    yr,rr=reference
    result=[]
    for j,doc in enumerate(docs):
        n=len(doc["ids"]);ix=(j,slice(0,n-1));rx=(slice(None),j,slice(0,n))
        result.append(diff(y[ix],r[rx],yr[ix],rr[rx],batch.ids[j,1:n]))
    return result

def run_batch(net,model,docs,device,out,b,source,verbose=False):
    regular,staged=sources();wanted=["native",*ARMS,*names(model)];todo=[]
    for name in wanted:
        dst=out/f"batch{b:02}-{name}.json"
        if dst.exists():
            old=read(dst)
            if old["inputs_sha256"]!=source or old["implementation"] not in (regular,staged):raise ValueError(f"Stale quality output {dst}")
            assert old["model"]==model and old["name"]==name
        else:todo.append(name)
    if not todo:return
    batch=runner.Batch(net,docs,out); jobs=[("native","native")]
    for name in todo:
        if name=="native":continue
        if b==0 and name in ARMS:jobs.append((name,"reference"))
        jobs.append((name,"metal"))
    rows=[];times={};cpu=None;native_ref=None
    for name,engine,y,r,tm in layer_major(net,model,jobs,batch.ids,batch.mask,device,verbose):
        if name=="native":native_ref=(y,r)
        data=metrics(y,r,native_ref,docs,batch)
        extra=metrics(y,r,cpu,docs,batch) if cpu is not None else None
        for j,doc in enumerate(docs):
            row=dict(id=doc["id"],engine=engine,vs_native=data[j])
            if extra is not None:
                row["vs_reference"]=extra[j]
                if name=="grouped_bf16":assert extra[j]["max_abs"]==0 and extra[j]["route_changed"]==0
            rows.append(row)
        times[engine]=tm
        if engine=="reference":
            cpu=(y,r)
        else:
            path=out/f"batch{b:02}-{name}.json"
            if path.exists():
                assert name=="native" and read(path)["rows"]==rows,("Previous native mismatch",model,b)
            else:
                save(path,dict(model=model,name=name,inputs_sha256=source,scheduler=SCHEDULE,
                     implementation=staged,rows=rows,timings=times))
            print("staged",model,b,name,flush=True)
            cpu=None;rows=[];times={}
        del y,r

@torch.inference_mode()
def normal(net,model,name,engine,batch,device):
    """Use the normal pretrained LM entry, including its embedding, mask, layer loop and LM head."""
    st=engine_state(name,engine,model,batch.mask,device)
    try:
        if model=="granite":
            with patch.object(prediction_api,"weights",granite_weights):
                y,trace=granite_forward(net,batch.ids,None if name=="native" else adapter(st))
            routes=torch.stack([t[0].byte() for t in trace])
        else:
            with ExitStack() as stack:
                for layer in net.model.layers:
                    block=layer.mlp
                    if name=="native":
                        capture=lambda mod,inputs,out:st.record(*route(mod,out[1],out[0].dtype))
                        stack.callback(block.register_forward_hook(capture).remove)
                    else:
                        stack.enter_context(patch.object(block,"forward",MethodType(lambda b,x:expert(b,x,st),block)))
                y=net(batch.ids,use_cache=False).logits
            routes=torch.stack(st.ids)
        return y,routes.reshape(-1,*batch.ids.shape,8),st.wire_records if engine=="metal" else []
    finally:
        if engine=="metal":st.close();st.dev.close()

def validate(net,model,device,docs,verbose):
    batch=runner.Batch(net,docs,HERE);out={}
    jobs=[("native","native"),("grouped_bf16","metal"),("shared32_single","reference"),("shared32_single","metal")]
    # Small unequal length development inputs exercise padding and histories throughout both architectures.
    independent={}
    for name,engine,y,r,t in layer_major(net,model,jobs,batch.ids,batch.mask,device,verbose):
        independent[name,engine]=(y,r,t["wire"])
    for name,engine in jobs:
        y,r,wire=normal(net,model,name,engine,batch,device);a,b,expected=independent.pop((name,engine))
        assert torch.equal(a,y) and torch.equal(b,r) and wire==expected,(name,engine,(y.float()-a.float()).abs().max())
        out[f"{name}/{engine}"]=dict(exact_logits=True,exact_routing=True,exact_per_layer_wire_and_resident_bytes=True,
                                    logit_elements=y.numel(),route_entries=r.numel(),max_abs=float((y.float()-a.float()).abs().max()))
        print("normal-entry parity",model,name,engine,flush=True)
    save(HERE/f"staged-validation-{model}.json",dict(model=model,development_docs=[d["id"] for d in docs],
         tokens=[d["ids"] for d in docs],implementation=sources()[1],cases=out,passed=True))

def main():
    a=argparse.ArgumentParser();a.add_argument("model",choices=["olmoe","granite"]);a.add_argument("job",choices=["score","validate"])
    a.add_argument("--start-batch",type=int,default=0);a.add_argument("--end-batch",type=int,help="exclusive")
    a.add_argument("--threads",type=int,default=2);a.add_argument("--verbose",action="store_true")
    v=a.parse_args();model=v.model;plan_ready(model)
    path=HERE.parent/"inputs/validation.json" if v.job=="score" else P4/"results/dev.json"
    docs=read(path)["items"];source=filehash(path)
    net=granite_load() if model=="granite" else seed_model(CACHE4)
    torch.set_num_threads(v.threads)
    if model=="granite":
        tok=AutoTokenizer.from_pretrained(GRANITE_CACHE,local_files_only=True)
        docs=[dict(d,ids=tok(d["text"],add_special_tokens=False)["input_ids"]) for d in docs]
    dev=ExtendedDevice(["variants.metal","mean.metal"])
    try:
        if v.job=="validate":
            validate(net,model,dev,[dict(d,ids=d["ids"][:n]) for d,n in zip(docs,(5,3))],v.verbose)
            return
        gate=read(HERE/f"staged-validation-{model}.json")
        assert gate["passed"] and gate["implementation"]==sources()[1]
        batches=(len(docs)+7)//8;stop=v.end_batch if v.end_batch is not None else batches
        if not 0<=v.start_batch<=stop<=batches:raise ValueError("Invalid batch range")
        for b in range(v.start_batch,stop):
            run_batch(net,model,docs[b*8:b*8+8],dev,HERE.parent/"results/hybrid"/model,b,source,v.verbose)
    finally: dev.close()
if __name__=="__main__":main()
