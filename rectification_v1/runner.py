"""Independent batches. Only the MoE return uses the experimental codec."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import math
import os
import sys
from time import perf_counter

import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/"olmoe"))
from evaluate import load_model
from communication import instrument
from method import Arm,State
from data import filehash


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")
    os.replace(tmp,path)


def source_hash():
    return {n:filehash(HERE/n) for n in ("method.py","runner.py","study.py","data.py","protocol.md")}


def seed_model(cache):
    torch.set_num_threads(4);torch.manual_seed(1729)
    return load_model(cache,torch.device("cpu"))


class Batch:
    def __init__(self,model,items,out):
        self.model,self.items,self.out=model,items,out
        width=math.ceil(max(len(x["ids"]) for x in items)/8)*8
        self.ids=torch.ones(len(items),width,dtype=torch.long)
        self.mask=torch.zeros_like(self.ids,dtype=torch.bool)
        for i,r in enumerate(items):
            n=len(r["ids"]);self.ids[i,:n]=torch.tensor(r["ids"]);self.mask[i,:n]=True
        self.tag=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
        self.ref=self.routes=None

    @torch.inference_mode()
    def run(self,arm):
        path=self.out/(arm.key+".json")
        if path.exists() and arm.method!="native":
            result=json.loads(path.read_text())
            assert result["input_sha256"]==self.tag
            return result
        state=State(arm,self.mask)
        start=perf_counter()
        with instrument(self.model,state):
            y=self.model(self.ids,use_cache=False).logits
        wall=perf_counter()-start
        routes=torch.stack(state.ids).reshape(16,*self.ids.shape,8)
        if arm.method=="native":self.ref,self.routes=y,routes
        else:assert torch.equal(routes[0][self.mask],self.routes[0][self.mask])
        items=[]
        for i,item in enumerate(self.items):
            n=len(item["ids"]);ids=self.ids[i,:n];a=y[i,:n].double()
            base=self.ref[i,:n].double()
            ce=a[:-1].logsumexp(1)-a[:-1].gather(1,ids[1:,None]).flatten()
            diff=a[:-1]-base[:-1]
            ok=a[:-1].argmax(1)==ids[1:]
            rt=routes[:,i,:n].sort(-1).values
            ref=self.routes[:,i,:n].sort(-1).values
            matches=(rt.unsqueeze(-1)==ref.unsqueeze(-2)).any(-1)
            changed=(rt!=ref).any(-1)
            record=dict(id=item["id"],cluster=item["cluster"],tokens=n-1,nll_sum=ce.sum().item(),
                        correct=int(ok.sum()),logit_sse=diff.square().sum().item(),n_logits=diff.numel(),
                        max_logit=diff.abs().max().item(),route_changed=int(changed.sum()),
                        route_total=changed.numel(),missing_experts=int((~matches).sum()),
                        layer_changed=changed.sum(1).tolist())
            if "tail" in item:
                record["task_correct"]=int(ok[item["tail"]-1:].all())
                record["task_nll"]=ce[item["tail"]-1:].sum().item()
            if "choices" in item:
                logits=a[-1,item["choices"]];label=item["label"]
                record["task_correct"]=int(logits.argmax()==label)
                record["task_nll"]=(logits.logsumexp(0)-logits[label]).item()
            if state.layers:
                record["layers"]={k:[float(layer[k][i]) for layer in state.layers] for k in state.layers[0]}
            items.append(record)
        result=dict(arm=asdict(arm),input_sha256=self.tag,items=items,seconds=wall,
                    store_update_seconds=state.store_seconds,persistent_state_bytes=state.state_bytes,
                    padded_positions=self.ids.numel(),real_positions=int(self.mask.sum()))
        if path.exists():
            previous=json.loads(path.read_text());assert previous["items"]==items
            return previous
        save(path,result)
        nll=sum(x["nll_sum"] for x in items)/sum(x["tokens"] for x in items)
        print(self.out.name,arm.key,"NLL",round(nll,5),"s",round(wall,1),flush=True)
        return result
