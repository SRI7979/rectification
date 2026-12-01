"""Two-rank sharded BF16 checkpoint with either BF16 or block-FP8 on both EP legs."""
import argparse
import json
import os
import platform
from pathlib import Path
import random
import subprocess
import sys
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import fp8_joint as packet

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'phase5/dist'))
import inference
from dist_runner import CpuCodec, Timer, peer_counts, exchange
from shared import route_plan, route_slots, u16, u32, write_int, file_sha, save_json

ARMS = ('bf16_bf16', 'fp8_fp8')


def host_decode(body, width, arm):
    if not len(body):return torch.empty(0,width,dtype=torch.bfloat16)
    arr = body.contiguous().cpu().numpy()
    if arm == 'bf16_bf16':
        return torch.from_numpy(arr.copy()).view(torch.bfloat16)
    code = arr[:, :width].astype(np.int32)
    mag = code & 127
    if (mag == 127).any():
        raise ValueError('Nonfinite E4M3FN on the wire')
    exp, man = mag >> 3, mag & 7
    x = np.where(exp == 0, man * 2.**-9, (1.+man/8.) * np.exp2(exp-7)).astype(np.float32)
    scale = arr[:, width:].copy().view('<f2').astype(np.float32)
    x = np.copysign(x, np.where(code & 128, -1., 1.).astype(np.float32))
    return torch.from_numpy((x.reshape(len(code), width//128, 128)*scale[:, :, None]).reshape(len(code), width)).bfloat16()


def pack(x, token, peer, k, e, g, layer, arm, returning, audit, oracle):
    m, width = x.shape
    start = 16 if returning else 40
    body = width*2 if arm == 'bf16_bf16' else width+2*(width//packet.BLOCK)
    wire = torch.zeros((m,start+body),device=x.device,dtype=torch.uint8)
    write_int(wire,0,token,4)
    write_int(wire,4,peer,2)
    write_int(wire,6,token%2,2)
    wire[:,8]=layer
    wire[:,9]=0 if arm=='bf16_bf16' else 2
    wire[:,10]=0 if returning else k
    write_int(wire,12,torch.full_like(token,width),2)
    wire[:,14]=int(returning)
    if not returning:
        wire[:,16:24]=e.byte()
        wire[:,24:40]=g.contiguous().view(torch.uint8)
    if oracle or audit:
        b,decoded=packet.reference_payload(x,arm)
    if oracle:
        wire[:,start:]=torch.from_numpy(b).to(x.device)
    else:
        packet.put_payload(wire,start,x,arm)
    if audit:
        hdr=wire[:,:16].cpu().contiguous().numpy().copy().view(packet.HEAD).reshape(-1)
        expected=np.zeros(m,dtype=packet.HEAD)
        expected['token']=token.cpu();expected['peer']=peer.cpu();expected['home']=expected['token']%2
        expected['layer']=layer;expected['width']=width;expected['format']=0 if arm=='bf16_bf16' else 2
        expected['slots']=0 if returning else k.cpu();expected['flags']=int(returning)
        assert np.array_equal(hdr,expected) and np.array_equal(wire[:,start:].cpu().numpy(),b)
        if not returning:
            assert torch.equal(wire[:,16:24].long(),e) and torch.equal(wire[:,24:40].view(torch.bfloat16),g)
        assert torch.equal(packet.get_payload(wire,start,width,arm).cpu(),decoded)
    return wire


def unpack(wire,start,width,arm,audit,oracle):
    if oracle:
        return host_decode(wire[:,start:],width,arm).to(wire.device)
    value=packet.get_payload(wire,start,width,arm)
    if audit:
        assert torch.equal(value.cpu(),host_decode(wire[:,start:],width,arm))
    return value


def joint_stage(codec,name,state,f,p,layer,rank,world,E,timer,reorder,check,expert_fn):
    arm,audit,oracle=codec
    h,e,g,tokens=(f[k] for k in ('h','ids','gates','tokens'))
    width=h.shape[1]
    row,peer,es,gs,ks=route_plan(tokens,e,g,rank,world,E,reorder=reorder,layer=layer)
    tx=pack(h[row],tokens[row],peer,ks,es,gs,layer,arm,False,audit,oracle)
    ns,nr=peer_counts(peer,2)
    rx=exchange(tx,ns,nr)
    ids=rx[:,16:24].long()
    gates=rx[:,24:40].view(torch.bfloat16)
    tags=u32(rx,0)
    if audit:
        valid=torch.arange(8,device=h.device)[None,:]<rx[:,10:11]
        assert (u16(rx,4)==rank).all() and (u16(rx,6)==1-rank).all() and (tags%2==1-rank).all()
        assert ((ids[valid]//(E//2))==rank).all() and (gates[~valid]==0).all() and (rx[:,8]==layer).all()
    remote=unpack(rx,40,width,arm,audit,oracle)
    le,lg,_=route_slots(e,g,e//(E//2)==rank)
    # The same rank-private, BF16 gate-weighted expert callback is used by the frozen Live entry.
    grouped=expert_fn(torch.cat((remote,h)),torch.cat((ids,le)),torch.cat((gates,lg)))
    y,local=grouped.split((len(remote),len(h)))
    rt=pack(y,tags,torch.full_like(tags,rank),None,None,None,layer,arm,True,audit,oracle)
    received=exchange(rt.flip(0) if reorder else rt,nr,ns)
    tag=u32(received,0)
    if audit:
        assert torch.equal(torch.sort(tag).values,torch.sort(tokens[row]).values)
        assert (u16(received,4)==1-rank).all() and (u16(received,6)==rank).all()
        assert (received[:,8]==layer).all() and (received[:,14]==1).all()
    restored=unpack(received,16,width,arm,audit,oracle)
    out=local.float().index_add_(0,tag//2,restored.float()).bfloat16()
    return out,received,dict(dispatch_B=tx.nbytes,return_B=rt.nbytes,count_B=8,
        dispatch_padding_B=3*(8*len(row)-ks.sum()),dispatch_records=len(row),return_records=len(rt))


class LegacyGrouped:
    """Unmeasured Phase 5 reference performs its original grouping and dense CPU return codec."""
    def __init__(self,width):
        self.cpu=CpuCodec('grouped_bf16',width,2)
        self.packet_bytes=self.cpu.packet_bytes

    def encode(self,y,tokens,send,layer,**kwargs):
        return self.cpu.encode(y.cpu(),tokens.cpu(),send.cpu(),layer).to(y.device)

    def combine(self,wire,ix,local,*,home_ids,**kwargs):
        return self.cpu.combine(wire.cpu(),ix.cpu(),local.cpu(),home_ids=home_ids.cpu()).to(local.device)


class Model(inference.Live):
    def __init__(self, model, arch, rank, world, device):
        super().__init__(model, arch, rank, world, device)
        if arch == 'granite':
            # Granite stacks its experts in two large tensors per layer. Materialize
            # each selected slice so the other rank's experts can be physically freed.
            for layer in self.layers:
                block = layer.block_sparse_moe
                for projection in (block.input_linear, block.output_linear):
                    part = projection.weight
                    if part.untyped_storage().nbytes() > part.nbytes:
                        projection.weight = torch.nn.Parameter(part.clone(), requires_grad=False)
                    assert projection.weight.untyped_storage().nbytes() == projection.weight.nbytes
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    def configure(self,name,audit=False,oracle=False):
        self.name=name
        self.predict=False
        self.codec=LegacyGrouped(self.width) if name=='grouped_bf16' else (name,audit,oracle)

    def begin(self,n,record):
        self.timer=Timer(self.device)
        self.routes=[];self.stats=[];self.record=record;self.state=None
        self.tag=torch.arange(n,device=self.device)*2+self.rank


def split_check(rank,device,width):
    # Independent little two-rank test for a local-only rank, all-empty exchanges,
    # and noncanonical arrival. Only the normal live MoE route function selects owners.
    n=3-rank;g=torch.full((n,8),1/8,device=device,dtype=torch.bfloat16)
    token=torch.arange(n,device=device)*2+rank
    h=(torch.arange(n*width,device=device).reshape(n,width)%131-65).bfloat16()/33
    def private(x,ids,gates):
        valid=gates!=0
        assert ((ids[valid]//8)==rank).all()
        return (x.float()*gates.float().sum(1,keepdim=True)).bfloat16()
    scenarios=[]
    for one_remote in (False,True):
        owner=1 if one_remote else rank
        e=(8*owner+torch.arange(8,device=device)).expand(n,-1)
        for arm in ARMS:
            args=(None,dict(h=h,ids=e,gates=g,tokens=token),None,0,rank,2,16,None,True,False,private)
            output,_,stat=joint_stage((arm,True,False),arm,*args)
            expected=h if owner==rank else packet.reference_payload(packet.reference_payload(h,arm)[1],arm)[1].to(device)
            assert torch.equal(output,expected) and stat['dispatch_records']==(n if owner!=rank else 0)
            scenarios.append(dict(arm=arm,one_remote=one_remote,exact=True,dispatch_records=stat['dispatch_records'],return_records=stat['return_records']))
    return scenarios


def resolve_device(backend,rank,gate_file,width,allow_fallback):
    gate=json.loads(gate_file.read_text())
    assert gate['source_sha256']==file_sha(HERE/'fp8_joint.py') and gate['backend']==backend and gate['passed'] and len(gate['devices'])==2
    selected=[v for v in gate['gates'] if v['width']==width and v['arm'] in ARMS]
    assert selected and all(v['passed'] and len(v['ranks'])==2 and all(j['checks'] and all(j['checks'].values()) for j in v['ranks']) for v in selected)
    required={(a,layout,rev) for a in ARMS for layout in ('balanced','empty_one_side','skew') for rev in (True,False)}
    assert {(z['arm'],z['layout'],z['reverse']) for z in selected}>=required
    dev=torch.device('cpu') if backend=='gloo' else torch.device('cuda',int(os.environ['LOCAL_RANK']))
    recorded=gate['devices'][rank]
    assert recorded['rank']==rank and recorded['torch']==str(torch.__version__) and recorded['device']==str(dev) and recorded['machine']==platform.machine() and recorded['system']==platform.platform()
    environment={'rank':rank,'device':str(dev),'torch':str(torch.__version__),'system':platform.platform()}
    if backend=='nccl':
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False
        pr=torch.cuda.get_device_properties(dev)
        assert pr.major>=8 and torch.cuda.is_bf16_supported() and str(pr.uuid)==recorded['uuid'] and [pr.major,pr.minor]==recorded['sm'] and pr.name==recorded['gpu']
        assert [*torch.cuda.nccl.version()]==list(recorded['nccl']) and torch.version.cuda==recorded['torch_cuda']
        assert len({v['uuid'] for v in gate['devices']})==2
        peer=torch.cuda.can_device_access_peer(dev.index,1-dev.index)
        if not peer and not allow_fallback:raise ValueError('P2P unavailable; inspect the recorded topology and use --allow-fallback to label this transport')
        environment.update(uuid=str(pr.uuid),gpu=pr.name,sm=recorded['sm'],peer_access=bool(peer),
            topology=subprocess.check_output(['nvidia-smi','topo','-m'],text=True))
    return dev,environment


def tiny(arch,width):
    from transformers import GraniteMoeConfig,GraniteMoeForCausalLM,OlmoeConfig,OlmoeForCausalLM
    torch.manual_seed(67341)
    opts=dict(hidden_size=width,intermediate_size=32,num_hidden_layers=2,num_attention_heads=8,num_key_value_heads=2,
              num_experts_per_tok=8,vocab_size=128,pad_token_id=0,max_position_embeddings=256)
    if arch=='olmoe':
        cfg=OlmoeConfig(num_experts=16,**opts);klass=OlmoeForCausalLM
    else:
        cfg=GraniteMoeConfig(num_local_experts=16,**opts);klass=GraniteMoeForCausalLM
    cfg._attn_implementation='eager'
    return klass(cfg).eval().bfloat16()


def native(model,x,steps,architecture):
    routes=[]
    def capture(block,inp,out):
        logits=out[1].float()
        if architecture=='olmoe':logits=logits.softmax(dim=1)
        routes.append(logits.topk(8,dim=1).indices)
    cache=None;ids=x;gen=[]
    with ExitStack() as stack:
        for l in model.model.layers:
            b=getattr(l,'mlp',None) or l.block_sparse_moe
            stack.callback(b.register_forward_hook(capture).remove)
        out=model(ids,use_cache=True);logits=out.logits.float();cache=out.past_key_values
    for j in range(steps):
        if j:
            out=model(ids,use_cache=True,past_key_values=cache);cache=out.past_key_values
        ids=out.logits[:,-1].argmax(-1,keepdim=True);gen.append(ids)
    return dict(logits=logits,routes=torch.stack(routes),ids=torch.cat(gen,1))


def request(model,engine,x,steps,arm,audit=False,oracle=False,bench=False):
    engine.configure(arm,audit,oracle)
    cache=None;ids=x;tokens=[];ts=[];stats=[]
    gpu=x.is_cuda
    def sync():
        if gpu:torch.cuda.synchronize(x.device)
    temps=ExitStack()
    if arm!='grouped_bf16':temps.enter_context(patch.object(inference,'stage',joint_stage))
    with temps:
        dist.barrier();sync()
        if gpu:torch.cuda.reset_peak_memory_stats(x.device)
        now=perf_counter()
        for step in range(steps):
            start=perf_counter();engine.begin(ids.numel(),not bench and step==0)
            out=model(ids,use_cache=True,past_key_values=cache);cache=out.past_key_values
            ids=out.logits[:,-1].argmax(-1,keepdim=True);sync();ts.append((perf_counter()-start)*1000)
            stats.extend(engine.stats)
            if not bench:
                tokens.append(ids)
                if step==0:logits=out.logits.float();routes=torch.stack(engine.routes)
        wall=(perf_counter()-now)*1000
    t=torch.tensor([wall,*ts],device=x.device,dtype=torch.float64)
    dist.all_reduce(t,op=dist.ReduceOp.MAX)
    ret=dict(slowest_rank_request_ms=t[0].item(),slowest_rank_ttft_ms=t[1].item(),slowest_rank_itl_ms=t[2:].tolist(),
        peak_torch_B=torch.cuda.max_memory_allocated(x.device) if gpu else None)
    if arm!='grouped_bf16':ret['bytes']={k:int(sum(s[k] for s in stats)) for k in stats[0]}
    if not bench:ret.update(logits=logits,routes=routes,ids=torch.cat(tokens,1))
    return ret


def score(item,ref,labels):
    logit=item['logits'];route=item['routes'];diff=logit.double()-ref['logits'].double()
    return dict(nll_sum=float(F.cross_entropy(logit.flatten(0,1).double(),labels.flatten(),reduction='sum')),
        targets=labels.numel(),correct=int((logit.argmax(-1)==labels).sum()),logit_sse=float(diff.square().sum()),logit_elements=diff.numel(),
        logit_max_abs=float(diff.abs().max()),routing_sets_changed=int((route.sort(-1).values!=ref['routes'].sort(-1).values).any(-1).sum()),
        routing_sets=route.numel()//8,greedy_ids=item['ids'].cpu().tolist(),greedy_matches=int((item['ids']==ref['ids']).sum()),
        bytes=item.get('bytes'))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend',required=True,choices=['gloo','nccl']);p.add_argument('--model',required=True,choices=['granite','olmoe'])
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--checkpoint',type=Path);group.add_argument('--tiny',action='store_true')
    p.add_argument('--joint-gate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--documents',type=Path,default=HERE/'workloads.json');p.add_argument('--prompt',type=int,default=8)
    p.add_argument('--batch-per-rank',type=int,default=1);p.add_argument('--generate',type=int,default=2)
    p.add_argument('--warmup',type=int,default=3);p.add_argument('--reps',type=int,default=12)
    p.add_argument('--quality-only',action='store_true');p.add_argument('--allow-fallback',action='store_true')
    a=p.parse_args();r=int(os.environ['RANK']);w=int(os.environ['WORLD_SIZE']);torch.set_num_threads(1)
    assert w==2 and a.generate>=2 and a.prompt>=2 and a.batch_per_rank>=1 and a.warmup>=1 and a.reps>=2
    if a.output.exists():raise ValueError('Use a new output file')
    width=1024 if a.tiny or a.model=='granite' else 2048
    device,env=resolve_device(a.backend,r,a.joint_gate,width,a.allow_fallback)
    dist.init_process_group(a.backend)
    try:
        probe=split_check(r,device,width)
        if a.tiny:
            model=tiny(a.model,width);g=torch.Generator().manual_seed(67342+r)
            raw=torch.randint(1,127,(a.batch_per_rank,a.prompt+1),generator=g)
            x,labels,docs=raw[:,:-1],raw[:,1:],[f'random-rank{r}-{i}' for i in range(a.batch_per_rank)]
            source=None
        else:
            # Validate publisher checkpoint once per host, before any distributed model uses it.
            from checkpoint import verify
            if r==0:verify(a.model,a.checkpoint)
            dist.barrier()
            x,labels,docs=inference.workload(a.documents,a.checkpoint,r,2,a.batch_per_rank,a.prompt)
            model=inference.load_cpu(a.model,a.checkpoint);source=file_sha(a.checkpoint/'model.safetensors.index.json')
        assert model.config.hidden_size==width
        model=model.eval().to(device);x=x.to(device);labels=labels.to(device)
        reference=native(model,x,a.generate,a.model);engine=Model(model,a.model,r,2,device)
        grouped=request(model,engine,x,a.generate,'grouped_bf16')
        q={'native':score(reference,reference,labels)}
        for arm in ARMS:
            observed=request(model,engine,x,a.generate,arm,audit=True)
            gold=grouped if arm=='bf16_bf16' else request(model,engine,x,a.generate,arm,oracle=True)
            assert all(torch.equal(observed[k],gold[k]) for k in ('logits','routes','ids')),('live oracle differs',arm)
            assert torch.isfinite(observed['logits']).all()
            q[arm]=score(observed,reference,labels)|dict(exact_replica_logits_routes_greedy=True)
        del grouped,reference,observed,gold
        orders=[];raw={k:[] for k in ARMS};rng=random.Random(67344)
        if not a.quality_only:
            for it in range(a.warmup+a.reps):
                order=list(ARMS);rng.shuffle(order)
                for arm in order:
                    z=request(model,engine,x,a.generate,arm,bench=True)
                    assert z['bytes']==q[arm]['bytes']
                    if it>=a.warmup:raw[arm].append(z)
                if it>=a.warmup:orders.append(order)
        this=dict(environment=env,documents=docs,split_checks=probe,expert_range=[engine.lo,engine.hi],quality=q,timing=raw)
        ranks=[None,None];dist.all_gather_object(ranks,this)
        if r==0:
            results={}
            for k in ['native',*ARMS]:
                records=[row['quality'][k] for row in ranks];tot=lambda f:sum(v[f] for v in records);n=tot('targets')
                s=dict(targets=n,ppl=float(np.exp(tot('nll_sum')/n)),accuracy=tot('correct')/n,
                      logit_rmse=float((tot('logit_sse')/tot('logit_elements'))**.5),routing_changed=tot('routing_sets_changed')/tot('routing_sets'))
                if k!='native':
                    s['all_rank_application_bytes']={key:sum(z['bytes'][key] for z in records) for key in records[0]['bytes']}
                    by=s['all_rank_application_bytes']
                    s['total_application_B_including_counts']=by['dispatch_B']+by['return_B']+by['count_B']
                    if orders:
                        times=[row['slowest_rank_request_ms'] for row in raw[k]];ttft=[row['slowest_rank_ttft_ms'] for row in raw[k]]
                        itl=[t for row in raw[k] for t in row['slowest_rank_itl_ms']]
                        for key,series in [('request',times),('ttft',ttft),('itl',itl)]:s[key+'_p50_p95_ms']=np.percentile(series,[50,95]).tolist()
                        if device.type=='cuda':s['peak_torch_B_max_rank']=max(z['peak_torch_B'] for row in ranks for z in row['timing'][k])
                        s['prefill_tokens_s']=2*a.batch_per_rank*a.prompt*1000/np.median(ttft);s['decode_tokens_s']=2*a.batch_per_rank*1000/np.median(itl)
                results[k]=s
            paired=None
            if orders:
                dt=np.array([z['slowest_rank_request_ms'] for z in raw['fp8_fp8']])-np.array([z['slowest_rank_request_ms'] for z in raw['bf16_bf16']])
                boot=np.random.default_rng(67345).choice(dt,size=(5000,len(dt)),replace=True)
                paired=dict(median_delta_ms=float(np.median(dt)),paired_bootstrap95_median_delta_ms=np.quantile(np.median(boot,axis=1),[.025,.975]).tolist())
            save_json(a.output,dict(passed=True,model=a.model,scope='random small operator smoke' if a.tiny else 'pretrained BF16 model with two rank-private expert shards and live routing',
                backend=a.backend,prompt=a.prompt,batch_per_rank=a.batch_per_rank,generate=a.generate,world=2,quality_only=a.quality_only,
                architecture=dict(width=width,layers=len(engine.layers),experts=engine.E,vocabulary=model.config.vocab_size),
                warmups=a.warmup,repeats=a.reps if orders else 0,checkpoint_index_sha256=source,workload_sha256=file_sha(a.documents) if not a.tiny else None,
                source_sha256={str(path.relative_to(ROOT)):file_sha(path) for path in (Path(__file__).resolve(),HERE/'fp8_joint.py',ROOT/'phase5/dist/inference.py',ROOT/'phase5/dist/shared.py',ROOT/'phase5/dist/dist_runner.py',ROOT/'phase5/dist/checkpoint.py')},
                joint_gate_sha256=file_sha(a.joint_gate),timed_orders=orders,summary=results,paired_request_fp8_minus_bf16=paired,ranks=ranks))
            print(a.output,flush=True)
    finally:dist.destroy_process_group()


if __name__=='__main__':
    main()
