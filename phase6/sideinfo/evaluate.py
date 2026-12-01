"""Teacher-forced development forwards, two-prompt generation, and protocol parity fixtures."""
import argparse
import hashlib
import json
from time import perf_counter
from types import MethodType
from unittest.mock import patch
import torch
import numpy as np
from shared import HERE,P4,OUT,CACHE4,read,write,filehash,runner
from layer import ARMS,Forward,CODECS
from protocol import fp8,reconstruct,encode,decode,HEAD
from communication import route
from environment4 import seed_model
from prediction_fit import load,paths
from routefit import factors
from study4 import grouped,single,fitted
from live4 import State4,forward4
from dataclasses import asdict,replace

def provenance():
    return {p.name:filehash(p) for p in [*sorted(HERE.glob('*.py')),HERE/'PROTOCOL.md'] if p.name in
            ('evaluate.py','protocol.py','routefit.py','shared.py','layer.py','PROTOCOL.md')}

def wire_test():
    torch.manual_seed(6021);x=torch.randn(5,2048).bfloat16();x[0]=0.;x[1,:128]=torch.linspace(-448,448,128).bfloat16()
    ids=torch.tensor([[0,1],[0,2],[0,3],[0,4],[0,5]]);g=torch.rand(5,2).bfloat16()
    rows=torch.arange(1,6);send=torch.zeros(5,dtype=torch.long);extra=torch.randn(5,8).bfloat16()
    seen={}
    for fmt in ('fp8','bf16'):
        buf=encode(x,ids,g,extra,rows,send,3,fmt)
        order=np.array([4,3,1,0,2])
        r,s,h,e,w,z=decode(buf[order],3,2048,64)
        assert torch.equal(r,rows[order]) and torch.equal(s,send[order]) and torch.equal(e,ids[order]) and torch.equal(g[order],w) and torch.equal(z,extra[order])
        if fmt=='fp8':
            # Independent exhaustive finite-code decoder, plus scalar nearest representable check away from ties.
            rawflags=buf[:,16+3*2+16:16+3*2+16+2048].copy()
            codes=rawflags.astype('i4');ex=(codes>>3)&15;man=codes&7
            value=np.where(ex==0,man/8*2.**-6,(1+man/8)*np.exp2(ex-7))*np.where(codes&128,-1,1)
            scale=buf[:,-32:].copy().view('<f2').astype('f4')
            scalar=torch.from_numpy((value.reshape(5,-1,128)*scale[:,:,None]).reshape(5,2048).astype('f4')).bfloat16()
            assert torch.equal(scalar[order],h)
            xnorm=(x.float().numpy().reshape(5,16,128)/scale[:,:,None]).reshape(5,2048)
            grid=np.sort(np.unique(torch.arange(256,dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()))
            grid=grid[np.isfinite(grid)]
            up=np.clip(np.searchsorted(grid,xnorm),0,len(grid)-1);lo=np.maximum(up-1,0)
            d=np.minimum(np.abs(xnorm-grid[up]),np.abs(xnorm-grid[lo]))
            assert np.allclose(np.abs(xnorm-value),d,rtol=2e-6,atol=1e-8)
        else:assert torch.equal(h,x[order])
        for bad in (buf[:,:-1],buf.copy()):
            if bad.shape==buf.shape:bad[:,:16].reshape(len(bad),16)[:,8]=99
            try:decode(bad,3,2048,64)
            except ValueError:pass
            else:raise AssertionError('Corrupt or partial packet accepted')
        seen[fmt]=dict(records=len(buf),row_bytes=buf.shape[1],sha256=hashlib.sha256(buf.tobytes()).hexdigest())
    return seen

def documents():
    docs=read(P4/'results/dev.json')['items']
    return [dict(id=d['id'],cluster=d['cluster'],ids=d['ids'][:64]) for d in docs]

def streams(model,inputs,arms):
    core=model.model;state={a.name:Forward(a,inputs[a.name][1]) for a in arms}
    visits={};hidden={};kw={}
    for cfg in arms:
        k=cfg.name;ids,_=inputs[k];h=core.embed_tokens(ids);hidden[k]=h
        pos=torch.arange(ids.shape[1]);kw[k]=dict(attention_mask=core._update_causal_mask(None,h,pos,None,False),
                    position_ids=pos[None],use_cache=False,cache_position=pos,position_embeddings=core.rotary_emb(h,pos[None]))
    for l,layer in enumerate(core.layers):
        for cfg in arms:
            k=cfg.name;st=state[k];x=hidden[k]
            if k=='native':
                h,logits=layer(x,output_router_logits=True,**kw[k]);st.ids.append(route(layer.mlp,logits,h.dtype)[1].byte())
            else:
                with patch.object(layer.mlp,'forward',MethodType(lambda b,x:st.run(b,x),layer.mlp)):
                    h=layer(x,**kw[k])[0]
            hidden[k]=h
        if len(arms)>6:print('layer',l+1,'/',len(core.layers),flush=True)
    for cfg in arms:
        k=cfg.name;y=model.lm_head(core.norm(hidden.pop(k)));yield k,y,state.pop(k)

def metric(y,r,ref,rt,ids):
    d=y.double()-ref.double()
    return dict(tokens=len(ids),nll_sum=float(torch.nn.functional.cross_entropy(y.double(),ids,reduction='sum')),
        correct=int((y.argmax(1)==ids).sum()),top1_changed=int((y.argmax(1)!=ref.argmax(1)).sum()),
        logit_sse=d.square().sum().item(),nlogits=d.numel(),max_abs=d.abs().max().item(),
        route_changed=int((r.sort(-1).values!=rt.sort(-1).values).any(-1).sum()),routes=r.numel()//8)

def scored(net,docs,arms,batchid):
    d=runner.Batch(net,docs,OUT);target=OUT/f'dev-{batchid}.json';start=perf_counter()
    if target.exists():
        old=read(target);assert old['inputs']==d.tag and old['sources']==provenance();return
    rows={}
    for name,y,st in streams(net,{a.name:(d.ids,d.mask) for a in arms},arms):
        r=torch.stack(st.ids).reshape(16,*d.ids.shape,8)
        if name=='native':ref=y;rt=r
        assert torch.equal(r[0],rt[0])
        items=[]
        for i,doc in enumerate(docs):
            n=len(doc['ids']);v=metric(y[i,:n-1],r[:,i,:n],ref[i,:n-1],rt[:,i,:n],d.ids[i,1:n])
            v.update(id=doc['id'],cluster=doc['cluster'])
            for field in ('dispatch_bytes','return_bytes','messages','signal_sse','prediction_sse','quantization_sse','mismatch_sse','return_error_sse','prediction_signal_sse'):
                v[field]=sum(l[field][i] for l in st.layers)
            items.append(v)
        rows[name]=dict(items=items,layers=st.layers)
    write(target,dict(inputs=d.tag,source_documents=filehash(P4/'results/dev.json'),sources=provenance(),rows=rows,elapsed_s=perf_counter()-start))

def greedy(net,docs):
    names=['native','bf16_grouped','bf16_shared32_single','fp8_grouped','fp8_shared32_single','fp8_original_home',
           'bf16_home_bf16_products','bf16_home_reverse','bf16_home_injected']
    arms=[a for a in ARMS if a.name in names];prefix=[d['ids'][:24] for d in docs[:2]]
    seq={a.name:torch.tensor(prefix) for a in arms};ids={a.name:[] for a in arms}
    for step in range(4):
        for k,y,_ in streams(net,{k:(s,torch.ones_like(s,dtype=torch.bool)) for k,s in seq.items()},arms):
            new=y[:,-1].argmax(1);ids[k].append(new.tolist());seq[k]=torch.cat([seq[k],new[:,None]],1)
        print('greedy',step,flush=True)
    write(OUT/'greedy.json',dict(documents=[r['id'] for r in docs[:2]],prefixes=prefix,source=provenance(),
          generations={k:np.array(v).T.tolist() for k,v in ids.items()}))

def parity(net,docs):
    docs=[dict(d,ids=d['ids'][:n]) for d,n in zip(docs,(8,6))]
    batch=runner.Batch(net,docs,OUT);result=wire_test()
    pairs={'bf16_grouped':grouped,'bf16_shared32_single':replace(single(fitted,.3),prediction='shared32')}
    for name,arm in pairs.items():
        cfg=next(c for c in ARMS if c.name==name)
        st=State4(arm,batch.mask)
        from contextlib import ExitStack
        with ExitStack() as stack:
            for layer in net.model.layers:
                stack.enter_context(patch.object(layer.mlp,'forward',MethodType(lambda b,x:forward4(b,x,st),layer.mlp)))
            yr=net(batch.ids,use_cache=False).logits
        _,y,q=next(streams(net,{name:(batch.ids,batch.mask)},[cfg]))
        d=(y.float()-yr.float())[batch.mask]
        result[name]=dict(max_abs=float(d.abs().max()),rmse=float(d.square().mean().sqrt()),
            changed_argmax=int((y[batch.mask].argmax(1)!=yr[batch.mask].argmax(1)).sum()),
            changed_route_sets=int((torch.stack(st.ids).sort(-1).values!=torch.stack(q.ids).sort(-1).values).any(-1).sum()),
            reference_return_B=sum(int(l['encoded_bytes'].sum()) for l in st.layers),actual_return_B=sum(sum(l['return_bytes']) for l in q.layers),
            reference_dispatch_B=sum(int(l['base_dispatch'].sum()) for l in st.layers),actual_dispatch_B=sum(sum(l['dispatch_bytes']) for l in q.layers))
        v=result[name];assert v['reference_return_B']==v['actual_return_B'] and v['reference_dispatch_B']==v['actual_dispatch_B']
        assert v['max_abs']==0. and v['changed_route_sets']==0,v
    write(OUT/'parity.json',dict(results=result,sources=provenance()))

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('job',choices=['wire','parity','score','greedy','all']);opt=p.parse_args()
    torch.set_num_threads(1)
    if opt.job=='wire':print(wire_test());return
    docs=documents();net=seed_model(CACHE4);torch.set_num_threads(2)
    if opt.job in ('parity','all'):parity(net,docs)
    if opt.job in ('score','all'):
        assert read(OUT/'parity.json')['sources']==provenance()
        for i in range(0,len(docs),4):scored(net,docs[i:i+4],ARMS,i//4)
    if opt.job in ('greedy','all'):greedy(net,docs)
if __name__=='__main__':main()
