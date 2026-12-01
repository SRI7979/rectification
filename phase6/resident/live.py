"""Granite HF inference, with an identical routed expert computation and four adapter placements."""
import argparse
from contextlib import ExitStack
from unittest.mock import patch
from types import MethodType
import random
from pathlib import Path

from packet_check import values
from device import *
import cases
import resident_granite as prior
from granite_native import no_codec
from model import granite_load,GRANITE_CACHE,P4,AutoTokenizer,ExtendedDevice,filehash

def routed(block,h):
    # Same algebra and order as GraniteMoeTopKGating.forward. Preserve the GPU top-k indices as an additional output.
    router=block.router;flat=h.view(-1,h.shape[-1]);logits=router.layer(flat).float()
    v,e=logits.topk(router.top_k,dim=1);g=torch.softmax(v,dim=1).type_as(flat)
    present=torch.zeros((len(flat),router.num_experts),dtype=g.dtype,device=h.device).scatter_(1,e,1)
    counts=present.long().sum(0).tolist()  # inherited native segmented GEMM interface
    _,order=e.flatten().sort(0);batch=order.div(router.top_k,rounding_mode='trunc')
    a,b=block.input_linear(flat[batch],counts).chunk(2,-1)
    weighted=block.output_linear(block.activation(a)*b,counts)*g.flatten()[order,None]
    return order,e,g,logits,weighted

class DeviceEngine:
    def __init__(self,model,layers):
        self.w=Parameters(model,layers);self.w.prepare_gemm();self.layers=tuple(layers);self.buffers={}
        self.legacy=prior.MeasuredMetal(ExtendedDevice(['variants.metal','mean.metal']))
        self.cpu={l:model_weights(model,l) for l in layers}
        self.host_weight_ptr={v.data_ptr():(l,k) for l,w in self.cpu.items() for k,v in w.items()}
        self.weights={};self.next={}
    def reserve(self,t,d,n):
        key=(t,d,n)
        if key not in self.buffers:
            self.buffers[key]=BufferSet(t,d,n,self.layers)
            if n.startswith('shared32'):self.buffers[key].prepare_gemm()
        return self.buffers[key]
    def install_legacy(self):
        for l,params in self.cpu.items():
            for k,v in params.items():
                self.weights[l,k]=[self.legacy.buf(cases.bits(v)) for _ in range(2)]
    def old(self,method,cache,net,ids,kv,collect):
        base=self.legacy
        if cache:
            class Cached:
                buffers=base.buffers
                bytes=base.bytes
                run=base.run
                read=base.read
                def buf(_,v):
                    tag=None if isinstance(v,int) else self.host_weight_ptr.get(v.ctypes.data)
                    if tag is None:return base.buf(v)
                    i=self.next.get(tag,0);self.next[tag]=1-i;return self.weights[tag][i]
                def release(_,ks):base.release([k for k in ks if k not in pinned])
            pinned={x for pair in self.weights.values() for x in pair};dev=Cached()
        else:dev=base
        with patch.object(cases,'model_weights',lambda m,l:self.cpu[l]):
            ex=prior.Execution(net,method,'metal',dev,ids.shape[-1],False)
            try:
                result=ex.execute(ids,kv)
                tr=torch.stack(ex.state.ids) if collect else None
                charge=sum(sum(l['returns']) for l in ex.state.wire_records)
                return result,tr,charge
            finally:ex.state.close()
    def direct(self,net,ids,kv,method,mode,collect):
        n,t=ids.shape;cap=self.reserve(t*n,net.config.hidden_size,method);cap.reset();tr=[];wire=[]
        def block(i):
            def impl(mod,h):
                order,e,g,logits,y=routed(mod,h)
                x=h.reshape(-1,h.shape[-1]);cap.plan(order,e,g,y,x,i,mod.router.num_experts)
                out=cap.forward(x,i,self.w,mode)
                if collect:
                    tr.append(e.byte());wire.append((cap.bufs['rt'][:,3]>=0).sum())
                return out.view_as(h),logits
            return impl
        with ExitStack() as stack:
            for i,layer in enumerate(net.model.layers):
                b=layer.block_sparse_moe
                stack.enter_context(patch.object(b,'forward',MethodType(block(i),b)))
            y=net(ids,past_key_values=kv,use_cache=True)
        return y,torch.stack(tr).cpu() if collect else None,int(torch.stack(wire).sum().cpu())*cap.stride if collect else None

def trial(net,eng,arm,x,gen,quality=False):
    a,mode=arm.split('/');ids=x;kv=None;steps=[];tokens=[];records=[];tr=None;logits=None;wires=[]
    eng.legacy.bytes.clear();torch.mps.synchronize();start=perf_counter()
    for i in range(gen):
        t0=perf_counter();q=quality and i==0
        if a in ('native','instrumented'):
            with ExitStack() as stack:
                routes=[]
                if q:
                    for layer in net.model.layers:
                        handle=layer.block_sparse_moe.router.register_forward_hook(lambda m,inputs,result:routes.append(result[-1].topk(8,dim=-1).indices.byte()))
                        stack.callback(handle.remove)
                if a=='instrumented':
                    for layer in net.model.layers:
                        b=layer.block_sparse_moe
                        def rebuilt(mod,h):
                            order,e,_,r,y=routed(mod,h);out=torch.zeros_like(h).flatten(0,1)
                            if q:routes.append(e.byte())
                            return out.index_add_(0,order.div(8,rounding_mode='trunc'),y).reshape_as(h),r
                        stack.enter_context(patch.object(b,'forward',MethodType(rebuilt,b)))
                out=net(ids,past_key_values=kv,use_cache=True);route=torch.stack(routes).cpu() if q and routes else None
            wire=0
        elif mode in ('staged','weights_only'):
            out,route,wire=eng.old(a,mode=='weights_only',net,ids,kv,q)
        else:
            out,route,wire=eng.direct(net,ids,kv,a,mode,q)
        ids=out.logits[:,-1].argmax(-1,keepdim=True);kv=out.past_key_values
        torch.mps.synchronize();steps.append((perf_counter()-t0)*1e3);tokens.append(ids);wires.append(wire)
        if q:logits=out.logits.float().cpu();tr=route
    wall=(perf_counter()-start)*1e3
    return dict(request_ms=wall,step_ms=steps,generated=torch.cat(tokens,dim=1).cpu().flatten().tolist(),wire=wires,
                legacy_copies=dict(eng.legacy.bytes),mps_live_tensor_B=torch.mps.current_allocated_memory(),
                driver_B=torch.mps.driver_allocated_memory()),logits,tr

ARMS=('native/native','grouped_bf16/staged','grouped_bf16/same','rotated2/staged','rotated2/same','shared32_single/staged','shared32_single/weights_only','shared32_single/same','shared32_single/rank','shared32_single/gemm_rank')

def score(y,r,base,rt,target):
    y=y[0].double();base=base[0].double();n=len(target)
    return dict(n=n,nll_sum=float(torch.nn.functional.cross_entropy(y,target,reduction='sum')),correct=int((y.argmax(-1)==target).sum()),
                logit_sse=float((y-base).square().sum()),logits=y.numel(),maxlogit=float((y-base).abs().max()),route_n=r.shape[0]*n,
                changes=int((r.sort(-1).values!=rt.sort(-1).values).any(-1).sum()),argmax_disagree=int((y.argmax(-1)!=base.argmax(-1)).sum()))

def savefile(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('job',choices=('probe','run'));ap.add_argument('--reps',type=int,default=9)
    ap.add_argument('--warm',type=int,default=3);args=ap.parse_args();torch.set_num_threads(1)
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0')!='0':raise RuntimeError('Disable fallback')
    if args.job=='run':
        gate=json.loads((HERE/'results/probe.json').read_text());assert gate['passed'] and gate['sources']==hashes()
        net=granite_load();tok=AutoTokenizer.from_pretrained(GRANITE_CACHE,local_files_only=True)
        docs=json.loads((P4/'results/dev.json').read_text())['items']
        docs=[dict(id=d['id'],ids=tok(d['text'],add_special_tokens=False)['input_ids']) for d in docs]
    else:net,docs=prior.small_model()
    net=net.eval().requires_grad_(False).to('mps');net.tie_weights()
    assert all(p.device.type=='mps' for p in net.parameters())
    d=net.config.hidden_size;L=len(net.model.layers)
    eng=DeviceEngine('granite',range(L));eng.install_legacy();torch.mps.synchronize()
    data=dict(passed=False,sources=hashes(),layers=L,model=net.config._name_or_path,arms=ARMS,install_B=eng.w.installed_bytes,
              gemm_extra_B=eng.w.gemm_bytes,quality=[],timing=[],dev_manifest=filehash(P4/'results/dev.json'),
              structure='All compressed modes retain the publisher segmented expert count readback; direct return tensors use current MPS stream.')
    path=HERE/f'results/{args.job}.json'
    for j,doc in enumerate(docs):
        # Two 12-token prompts test all paths + cache trajectories. Longer 48-token dev samples assess order effects.
        short=j<2
        tokens=doc['ids'][:(13 if short else 49)]
        x=torch.tensor([tokens[:-1]],device='mps');target=torch.tensor(tokens[1:]);row={};refs={}
        arms=(('native/native','instrumented/native',*ARMS[1:]) if short else ('shared32_single/same','shared32_single/rank','shared32_single/gemm_rank'))
        for arm in arms:
            o,y,r=trial(net,eng,arm,x,3 if short else 1,True);which=a=arm.split('/')[0]
            if arm=='instrumented/native':which='native'
            if arm.endswith('staged') or arm in ('native/native','shared32_single/same') and which not in refs:
                refs[which]=(y,r,o)
            base,rt,orig=refs[which]
            comp=score(y,r,base,rt,target)
            if (arm in ('grouped_bf16/same','instrumented/native') and short):
                assert not(comp['maxlogit'] or comp['changes']) and o['generated']==orig['generated'],(arm,comp,o,orig)
            row[arm]=dict(**comp,greedy=o['generated'],matched_greedy=sum(a==b for a,b in zip(o['generated'],orig['generated'])),
                          comparator=which+('/staged' if short and which!='native' else '/same' if which!='native' else '/native'),
                          prefill_return_B=o['wire'][0],copies=o['legacy_copies'])
            if short and arm.endswith('/same') and which!='native':
                assert o['wire'][0]==orig['wire'][0] or (comp['changes']>0)
        data['quality'].append(dict(document=doc['id'],inputs=tokens,scores=row));savefile(path,data)
        if args.job=='run' and short:
            active=list(ARMS);rng=random.Random(661229+j);samples={k:[] for k in active};orders=[]
            for repeat in range(args.warm+args.reps):
                order=active.copy();rng.shuffle(order)
                if repeat>=args.warm:orders.append(order)
                for arm in order:
                    rec,_,_=trial(net,eng,arm,x,3)
                    if repeat>=args.warm:samples[arm].append(rec)
            data['timing'].append(dict(document=doc['id'],orders=orders,warmups=args.warm,repeats=args.reps,samples=samples))
            savefile(path,data);print('timings complete',doc['id'],flush=True)
    data['passed']=True;savefile(path,data);print(args.job,'passed',flush=True)
def hashes():
    return source_hashes()|{f:filehash(HERE/f) for f in ('live.py','packet_check.py')}|{'prior_resident':filehash(OLD/'resident_granite.py')}
if __name__=='__main__':
    import os
    main()
