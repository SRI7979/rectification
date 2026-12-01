"""Checkpoint transfer of the physical FP8 dispatch intervention to IBM Granite."""
from contextlib import ExitStack
from types import MethodType
from unittest.mock import patch
from dataclasses import replace
from time import perf_counter
import numpy as np
import torch
from transformers import AutoTokenizer
from shared import OUT,HERE,P4,GRANITE,filehash,read,write,runner
import layer as impl
from layer import Forward,ARMS
from granite_native import actual_routing,load,forward
from granite_fit import weights
from granite_eval import adapter
from live_api import metric,provenance
from study4 import grouped,single,fitted
from live4 import State4
import prediction_api

NAMES=('native','bf16_grouped','bf16_rotated','bf16_cr','bf16_shared32_single',
       'fp8_grouped','fp8_fp8','fp8_rotated','fp8_cr','fp8_shared32_single','fp8_original_home')

class Facade:
    def __init__(self,block):
        self.block=block
        self.experts=[self.expert(e) for e in range(block.router.num_experts)]
    def expert(self,e):
        def one(x):
            first,second=torch.nn.functional.linear(x,self.block.input_linear.weight[e]).chunk(2,dim=-1)
            return torch.nn.functional.linear(self.block.activation(first)*second,self.block.output_linear.weight[e])
        return one
    def gate(self,x):
        e,w,logits=actual_routing(self.block.router(x));self.route=(w,e)
        return logits

def compare(net,docs,arms):
    b=runner.Batch(net,docs,OUT);result={}
    for cfg in arms:
        if cfg.name=='native':
            ref,trace=forward(net,b.ids);rt=torch.stack([r[0].byte() for r in trace]).reshape(24,*b.ids.shape,8);st=None;y=ref;r=rt
        else:
            st=Forward(cfg,b.mask)
            def bridge(block,x):return st.run(Facade(block),x)
            with patch.object(impl,'route',lambda block,lg,dtype:block.route),patch.object(impl,'weights',weights):
                y,trace=forward(net,b.ids,bridge)
            r=torch.stack(st.ids).reshape(24,*b.ids.shape,8)
            assert torch.equal(r,torch.stack([t[0].byte() for t in trace]).reshape_as(r))
        assert torch.equal(r[0],rt[0])
        stats=[]
        for i,d in enumerate(docs):
            n=len(d['ids']);z=metric(y[i,:n-1],r[:,i,:n],ref[i,:n-1],rt[:,i,:n],b.ids[i,1:n])
            z['id']=d['id'];z['cluster']=d['cluster']
            for field in ('dispatch_bytes','return_bytes','messages','signal_sse','prediction_sse','quantization_sse','mismatch_sse','return_error_sse','prediction_signal_sse'):
                z[field]=sum(l[field][i] for l in st.layers) if st else 0
            stats.append(z)
        result[cfg.name]=dict(items=stats,layers=[] if not st else st.layers)
        print(cfg.name,flush=True)
    return result

def greedy(net,docs,arms):
    path=OUT/'granite-greedy.json'
    prefixes=[d['ids'][:24] for d in docs[:2]]
    assert len(prefixes)==2 and all(len(p)==24 for p in prefixes)
    source=provenance()|{'granite.py':filehash(HERE/'granite.py')}
    selected={'native','bf16_grouped','bf16_shared32_single','fp8_grouped','fp8_fp8','fp8_shared32_single','fp8_original_home'}
    if path.is_file():
        old=read(path)
        assert old['sources']==source and old['prefixes']==prefixes and set(old['generations'])==selected
        return
    generations={}
    for cfg in arms:
        if cfg.name not in selected:continue
        ids=torch.tensor(prefixes)
        for step in range(4):
            if cfg.name=='native':
                y,_=forward(net,ids)
            else:
                st=Forward(cfg,torch.ones_like(ids,dtype=torch.bool))
                with patch.object(impl,'route',lambda block,lg,dtype:block.route),patch.object(impl,'weights',weights):
                    y,_=forward(net,ids,lambda block,x:st.run(Facade(block),x))
            ids=torch.cat((ids,y[:,-1].argmax(dim=-1,keepdim=True)),dim=1)
        generations[cfg.name]=ids[:,24:].tolist()
        print('greedy',cfg.name,flush=True)
    write(path,dict(documents=[d['id'] for d in docs[:2]],prefixes=prefixes,generations=generations,
                    sources=source,source_documents=filehash(P4/'results/dev.json')))

@torch.inference_mode()
def main():
    net=load();torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained(GRANITE,local_files_only=True)
    docs=[dict(id=d['id'],cluster=d['cluster'],ids=tok(d['text'],add_special_tokens=False)['input_ids'][:64]) for d in read(P4/'results/dev.json')['items']]
    arms=[a for a in ARMS if a.name in NAMES]
    # Direct model/codec parity at unequal lengths on the publisher LM entry point.
    mini=[dict(d,ids=d['ids'][:n]) for d,n in zip(docs,[8,6])]
    b=runner.Batch(net,mini,OUT);checks={}
    for name,arm in [('bf16_grouped',grouped),('bf16_shared32_single',replace(single(fitted,.3),prediction='shared32'))]:
        st0=State4(arm,b.mask);st=Forward(next(c for c in arms if c.name==name),b.mask)
        with patch.object(prediction_api,'weights',weights):yr,tr=forward(net,b.ids,adapter(st0))
        with patch.object(impl,'route',lambda block,lg,dtype:block.route),patch.object(impl,'weights',weights):
            y,r=forward(net,b.ids,lambda block,x:st.run(Facade(block),x))
        delta=(y[b.mask].double()-yr[b.mask].double());changed=sum(int((t[0]!=v[0]).any(-1)[b.mask.flatten()].sum()) for t,v in zip(tr,r))
        checks[name]=dict(max_abs=float(delta.abs().max()),rmse=float(delta.square().mean().sqrt()),changed_routes=changed)
        assert not changed and delta.abs().max()==0.,checks
    write(OUT/'granite-parity.json',dict(source=filehash(HERE/'granite.py'),checks=checks))
    for i in range(0,len(docs),4):
        path=OUT/f'granite-dev-{i//4}.json';sources=provenance()|{'granite.py':filehash(HERE/'granite.py')}
        if path.is_file():
            old=read(path);assert old['sources']==sources
            continue
        t=perf_counter();rows=compare(net,docs[i:i+4],arms)
        write(path,dict(items=docs[i:i+4],sources=sources,source_documents=filehash(P4/'results/dev.json'),rows=rows,elapsed_s=perf_counter()-t))
    greedy(net,docs,arms)
if __name__=='__main__':main()
