"""Independent EP ranks exchanging real dispatch and return buffers using Gloo or NCCL."""
from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import os
import sys
from time import perf_counter
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from shared import (ARMS,ROOT,file_sha,save_json,weight_path,compact_slot,packet_width,
                    route_plan,route_slots,dispatch_pack,dispatch_unpack,private_expert_sum,
                    prediction,check_dispatch,u16,u32,nbytes,read)
from wire4 import encode4,decode4

CONTROLS=("fp32_predict","zero_gain","fp32_residual")

class CpuState:
    def __init__(self, n, dim, count):
        self.codes=torch.zeros(count,n,dim,dtype=torch.int8)
        self.scales=torch.zeros(count,n,dim//64,dtype=torch.float16)
    def get(self,i,rows):
        return (self.codes[i,rows].float().reshape(len(rows),-1,64)*self.scales[i,rows,:,None].float()).flatten(1)
    def put(self,i,rows,v):
        v=v.reshape(len(rows),-1,64)
        s=(v.abs().amax(-1)/127).half()
        code=(v/s.float().masked_fill(s==0,1)[:,:,None]).round().clamp(-127,127).to(torch.int8)
        self.scales[i,rows]=s;self.codes[i,rows]=code.flatten(1)
    def reset(self):self.codes.zero_();self.scales.zero_()
    @property
    def nbytes(self): return self.codes.nbytes+self.scales.nbytes

class CpuCodec:
    def __init__(self,candidate,d,world):
        self.arm=replace(ARMS["shared32_single" if candidate=="zero_gain" else candidate],ranks=world)
        if candidate=="zero_gain":self.arm=replace(self.arm,gain=0.)
        self.d=d;self.packet_bytes=packet_width(self.arm,d)
        self.histories=2 if self.arm.method=="echo" else int(self.arm.method in ("rect","single"))
    def state(self,capacity):
        return CpuState(capacity,self.d,self.histories)
    def encode(self,y,tokens,senders,layer,*,prediction=None,state=None,slots=None,return_local=False):
        a=self.arm
        u=y.float() if prediction is None else y.float()-prediction
        if self.histories:
            old=[state.get(i,slots.long()) for i in range(self.histories)]
            mix=old[0] if len(old)==1 else .35*old[0]+.65*old[1]
            u=u+a.gain*mix
        w=encode4(u,a,tokens,senders,layer)
        if self.histories or return_local:
            q=decode4(w,a,self.d,layer)
        if self.histories:
            error=u-q
            for i,o in enumerate(old):
                beta=(.7,.3)[i] if self.histories==2 else a.beta
                state.put(i,slots.long(),beta*o+(1-beta)*error if beta else error)
        packet=torch.from_numpy(w)
        return (packet,q) if return_local else packet
    def decode(self,wire,*,prediction=None):
        if not len(wire):return torch.empty(0,self.d)
        q=decode4(wire.numpy(),self.arm,self.d,0)
        return q if prediction is None else prediction+q
    def combine(self,wire,packet_index,local,*,prediction=None,home_ids=None):
        q=self.decode(wire,prediction=prediction)
        y=torch.zeros_like(local,dtype=torch.float32)
        for peer in range(packet_index.shape[1]):
            idx=packet_index[:,peer].long();keep=idx>=0
            y[keep]+=q[idx[keep]]
            y[home_ids==peer]+=local[home_ids==peer].float()
        return y.bfloat16()

class FloatResidual:
    """Unquantized FP32 residual transport, with the same 16-byte routing header."""
    def __init__(self,d,world):self.d=d; self.world=world;self.packet_bytes=16+4*d
    def state(self,capacity):return None
    def encode(self,y,tokens,senders,layer,*,prediction=None,return_local=False,**unused):
        from shared import write_int
        r=y.float()-prediction if prediction is not None else y.float()
        w=torch.zeros(len(y),self.packet_bytes,device=y.device,dtype=torch.uint8)
        write_int(w,0,tokens,4);write_int(w,4,senders,2);write_int(w,6,tokens%self.world,2)
        w[:,8]=layer;w[:,9]=32;write_int(w,12,self.d,2)
        w[:,16:]=r.contiguous().view(torch.uint8)
        return (w,r) if return_local else w
    def decode(self,wire,*,prediction=None):
        r=wire[:,16:].contiguous().view(torch.float32)
        return r if prediction is None else r+prediction
    combine=CpuCodec.combine

class Timer:
    def __init__(self,device):
        self.cuda=device.type=="cuda";self.pairs=[]
    def stamp(self):
        if self.cuda:
            t=torch.cuda.Event(enable_timing=True);t.record();return t
        return perf_counter()
    def call(self,label,fn,*args,**kwargs):
        start=self.stamp();v=fn(*args,**kwargs);self.pairs.append((label,start,self.stamp()))
        return v
    def read(self):
        r={}
        for k,a,b in self.pairs:r[k]=r.get(k,0)+(a.elapsed_time(b) if self.cuda else (b-a)*1000)
        return r

def software(backend):
    # Gate on both the physical protocol and numerical source, plus frozen scalar tables.
    files=[Path(__file__), Path(__file__).with_name("shared.py"),Path(__file__).with_name("verify.py"),
           ROOT/"phase3/codec.py",ROOT/"phase3/offset.py",ROOT/"phase3/results/calibrated.json",ROOT/"phase4/wire4.py"]
    if backend=="nccl":
        files+=sorted((ROOT/"phase5").glob("cuda*.py"))
        files+=sorted((ROOT/"phase5/cuda").glob("*.cu"))
    return {str(p.relative_to(ROOT)):file_sha(p) for p in files if p.is_file()}

def emptywire(y,c):
    return torch.empty((0,c.packet_bytes),device=y.device,dtype=torch.uint8)

def peer_counts(s,world):
    # All peers, including empty ones, participate in the count exchange.
    sent=torch.zeros(world,dtype=torch.int64,device=s.device)
    sent.scatter_add_(0,s,torch.ones_like(s))
    recv=torch.empty_like(sent)
    dist.all_to_all_single(recv,sent)
    return sent.cpu().tolist(),recv.cpu().tolist()

def exchange(buf,src,dst):
    out=buf.new_empty((sum(dst),buf.shape[1]))
    dist.all_to_all_single(out,buf.contiguous(),output_split_sizes=dst,input_split_sizes=src)
    return out

def index_returns(wire,world,rank,nlocal,planned_token,planned_peer,device,check):
    tokens=u32(wire,0);send=u16(wire,4);home=u16(wire,6)
    where=tokens//world
    pix=torch.full((nlocal,world),-1,device=device,dtype=torch.int32)
    pix[where,send]=torch.arange(len(wire),device=device,dtype=torch.int32)
    expected=torch.full_like(pix,-1)
    expected[planned_token//world,planned_peer]=torch.arange(len(planned_token),device=device,dtype=torch.int32)
    ref=expected[where,send].long()
    if check:
        assert (home==rank).all() and (tokens%world==rank).all() and (send!=rank).all()
        assert (ref>=0).all() and (pix>=0).sum()==len(wire)
        assert torch.equal(pix>=0,expected>=0)
    return pix,ref

def stage(codec,name,state,f,p,l,rank,world,E,timer,reorder,check,expert_fn=None):
    x,e,g,tokens=f["h"],f["ids"],f["gates"],f["tokens"];d=x.shape[1]
    row,peer,es,gs,ks=timer.call("route_group",route_plan,tokens,e,g,rank,world,E,reorder,l)
    planned=tokens[row]
    send=timer.call("dispatch_pack",dispatch_pack,planned,peer,es,gs,ks,x[row],rank,l)
    src,dst=timer.call("count_exchange_sync",peer_counts,peer,world)
    inc=timer.call("dispatch_all_to_all",exchange,send,src,dst)
    ti,ss,ho,ei,gi,ki,hi=timer.call("dispatch_unpack",dispatch_unpack,inc,d)
    if check:
        check_dispatch(inc,ti,ss,ho,ei,gi,ki,hi,l,rank,world,E)
        active=torch.arange(e.shape[1],device=x.device)<ki[:,None]
        query=(ti[:,None]*E+ei)[active];private=f["expert_key"]
        if len(query):
            assert len(private) and torch.equal(private[torch.searchsorted(private,query)],query)
        rt=dispatch_unpack(send,d)
        assert all(torch.equal(a,b) for a,b in zip((planned,peer,es,gs,ks,x[row]),(rt[0],rt[1],rt[3],rt[4],rt[5],rt[6])))
    ep,gp,_=route_slots(e,g,e.long()//(E//world)==rank)
    if expert_fn is None:
        orig=timer.call("local_expert_output_replay_and_gate",private_expert_sum,ti,ei,gi,f,E)
        local=timer.call("home_owned_output_replay_and_gate",private_expert_sum,tokens,ep,gp,f,E)
    else:
        values=timer.call("native_rank_owned_expert_mlp_and_gate",expert_fn,torch.cat((hi,x)),
                          torch.cat((ei,ep)),torch.cat((gi,gp)))
        orig,local=values.split((len(hi),len(x)))
    predicted=name.startswith("shared32") or name in ("fp32_predict","zero_gain")
    sp=hp=None
    if predicted:
        sp=timer.call("sender_predict",prediction,hi,ei,gi,p)
        hp=timer.call("home_predict",prediction,x,es,gs,p,row)
    slots=compact_slot(ti,rank,world)
    if check and hasattr(codec,"validate_plan"):
        codec.validate_plan(ti.int(),ss.int(),slots,state)
    if len(orig):
        res=timer.call("encode_pack_update",codec.encode,orig,ti.int(),ss.int(),l,prediction=sp,
                       state=state,slots=slots,return_local=check)
        wire,q=res if check else (res,None)
    else:wire,q=emptywire(x,codec),x.new_empty((0,d)).float()
    # Group by destination. Hash within each bucket deliberately disagrees with dispatch order.
    order=ti.argsort(descending=reorder,stable=True)
    order=order[ho[order].argsort(stable=True)]
    incoming=timer.call("return_all_to_all",exchange,wire[order],dst,src)
    pix,back=timer.call("return_associate",index_returns,incoming,world,rank,len(x),planned,peer,x.device,check)
    pred=hp[back] if hp is not None else None
    hids=torch.full((len(tokens),),rank,dtype=torch.int32,device=x.device)
    combined=timer.call("decode_predict_add_combine",codec.combine,incoming,pix,local,prediction=pred,home_ids=hids)
    stats=dict(outbound_dispatch_bytes=nbytes(send),outbound_return_bytes=nbytes(wire),
        outbound_logical_dispatch_bytes=len(peer)*(16+2*d)+3*int(ks.sum()) if check else None,
        count_exchange_user_bytes=(world-1)*8,remote_receives=len(incoming),remote_sends=len(wire))
    if check:
        assert (incoming[:,8]==l).all() and (u16(incoming,12)==d).all()
        if len(wire):
            assert torch.equal(codec.decode(wire,prediction=torch.zeros_like(sp) if predicted else None),q)
        # Audit endpoint agreement using a separate, unmeasured exchange. No audits enter timing/cohort bytes.
        a=torch.cat([wire[order,:8],(sp[order] if predicted else orig[order].float()).contiguous().view(torch.uint8)],1) if predicted else None
        if predicted:
            pa=exchange(a,dst,src)
            assert torch.equal(pa[:,:8],incoming[:,:8])
            diff=(pa[:,8:].contiguous().view(torch.float32)-pred).abs()
            maxerr=diff.max().item() if diff.numel() else 0.
            maxp=pred.abs().max().item() if pred.numel() else 0.
            assert maxerr<=3.e-5*(1+maxp),(maxerr,maxp)
            stats["endpoint_max_abs"]=maxerr
        stats["local_output_fp32_norm"]=float(combined.float().norm())
    return combined,incoming,stats

def percentile(x,q):return float(__import__("numpy").quantile(x,q))

@torch.inference_mode()
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--fixture",type=Path,required=True);arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--backend",choices=("gloo","nccl"),required=True)
    arg.add_argument("--mode",choices=("check","bench"),default="check");arg.add_argument("--gate",type=Path)
    arg.add_argument("--cuda-gate",type=Path,help="cuda_check.py physical-device report (required on NCCL)")
    arg.add_argument("--candidate",nargs="+",default=list(ARMS));arg.add_argument("--warmup",type=int,default=8)
    arg.add_argument("--reps",type=int,default=30);arg.add_argument("--ordered",action="store_true")
    args=arg.parse_args();torch.set_num_threads(1)
    rank=int(os.environ["RANK"]);world=int(os.environ["WORLD_SIZE"]);local_rank=int(os.environ["LOCAL_RANK"])
    device=torch.device("cuda",local_rank) if args.backend=="nccl" else torch.device("cpu")
    if device.type=="cuda":
        torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group(args.backend)
    try:
        fman=args.fixture/"manifest.json";spec=read(fman);assert world==spec["world"]
        check=args.mode=="check"; d=spec["width"];E=spec["experts"]
        cases=list(dict.fromkeys(args.candidate+(list(CONTROLS) if check else [])))
        if any(c not in ARMS and c not in CONTROLS for c in cases):raise ValueError("Unknown candidate")
        args.out.mkdir(parents=True,exist_ok=True)
        info=dict(device=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",backend=args.backend,
                  cuda=torch.version.cuda,torch=torch.__version__,world=world,
                  capability=list(torch.cuda.get_device_capability(device)) if device.type=="cuda" else None)
        if args.backend=="nccl":
            if not args.cuda_gate:raise ValueError("NCCL requires --cuda-gate from a physical device")
            cg=read(args.cuda_gate)
            assert cg["passed"] and cg["device"]=="cuda" and cg["hardware"]==info["device"]
            assert cg["torch"]==torch.__version__ and cg["kernel_sha256"]==file_sha(ROOT/"phase5/cuda/returns.cu")
            info["cuda_parity_sha256"]=file_sha(args.cuda_gate)
        if not check:
            if args.gate is None:raise ValueError("Benchmark needs --gate from offline independent verification")
            gate=read(args.gate)
            assert gate["passed"] and gate["fixture_sha256"]==file_sha(fman) and gate["source_sha256"]==software(args.backend)
            assert info==gate["rank_devices"][rank] and set(cases)<=set(gate["cases"])
        frames=[];weight_paths=[]
        for l in range(spec["layers"]):
            part=f"rank{rank}/{l:02d}.safetensors";path=args.fixture/part
            assert file_sha(path)==spec["files"][part]
            frames.append(load_file(str(path),device=str(device)))
            wp=weight_path(spec["architecture"],l)
            assert file_sha(wp)==spec["predictor_sha256"][str(l)]
            weight_paths.append(wp)
        sync=(lambda:torch.cuda.synchronize(device)) if device.type=="cuda" else (lambda:None)
        weight_bytes=0
        status={};results={}
        for name in cases:
            predicted=name.startswith("shared32") or name in ("zero_gain","fp32_predict")
            weights=[load_file(str(w),device=str(device)) for w in weight_paths] if predicted else [None]*len(frames)
            current_weights=sum(t.nbytes for w in weights if w for t in w.values())
            weight_bytes=max(weight_bytes,current_weights)
            if name.startswith("fp32_"):codec=FloatResidual(d,world)
            elif device.type=="cpu":codec=CpuCodec(name,d,world)
            else:
                sys.path.insert(0,str(ROOT/"phase5"))
                from cuda_codec import CudaCodec
                codec=CudaCodec("shared32_single" if name=="zero_gain" else name,d,world,device,
                                gain=0. if name=="zero_gain" else None)
            capacity=spec["tokens"]-len(frames[0]["tokens"]);state=codec.state(capacity)
            samples=[];details=[]
            for rep in range(2 if check else args.warmup+args.reps):
                if state is not None:state.reset()
                sync();dist.barrier();sync()
                if not check and device.type=="cuda":
                    torch.cuda.reset_peak_memory_stats(device);initial=torch.cuda.memory_allocated(device)
                timer=Timer(device);wall=perf_counter();start=timer.stamp()
                for l,(fixture,pars) in enumerate(zip(frames,weights)):
                    y,w,s=stage(codec,name,state,fixture,pars,l,rank,world,E,timer,not args.ordered and
                                (not check or rep==1),check)
                    if check:
                        path=args.out/f"rank{rank}"/f"r{rep}"/name/f"{l:02d}.safetensors"
                        path.parent.mkdir(parents=True,exist_ok=True)
                        save_file({"combined":y.cpu().contiguous(),"wire":w.cpu().contiguous()},str(path))
                    if rep==0:details.append(s)
                end=timer.stamp();sync()
                wall_ms=(perf_counter()-wall)*1000
                if not check:
                    t=timer.read();t["synchronized_critical_path_ms"]=wall_ms
                    t["device_timeline_ms"]=start.elapsed_time(end) if device.type=="cuda" else (end-start)*1000
                    if device.type=="cuda": t["peak_incremental_torch_bytes"]=torch.cuda.max_memory_allocated(device)-initial
                    samples.append(t)
            status[name]=dict(replicated_predictor_bytes=current_weights,state_bytes=state.nbytes if state is not None else 0,layer_records=details)
            if not check:
                # Individual rank samples and slowest-rank per repetition. Cluster latency is a maximum.
                keysets=[None]*world;dist.all_gather_object(keysets,sorted(set().union(*(s.keys() for s in samples))))
                keys=sorted(set().union(*keysets));arr=torch.tensor([[v.get(k,0.) for k in keys] for v in samples],device=device,dtype=torch.float64)
                dist.all_reduce(arr,op=dist.ReduceOp.MAX)
                warm=arr[:args.warmup].cpu().numpy();measured=arr[args.warmup:].cpu().numpy()
                results[name]=dict(slowest_rank={k:dict(p50=percentile(measured[:,j],.5),p95=percentile(measured[:,j],.95),
                    warm_p50=percentile(warm[:,j],.5),samples=measured[:,j].tolist()) for j,k in enumerate(keys)},
                    per_rank_samples=samples[args.warmup:])
            del weights,pars,codec,state
        report=dict(rank=rank,info=info,cases=cases,fixture_sha256=file_sha(fman),source_sha256=software(args.backend),
                    checked=check,weight_bytes_loaded=weight_bytes,rank_status=status,measurement=results,
                    scope="Fixed-route BF16 trace, both EP legs, endpoint predictor and codecs; replayed expert outputs, no LM inference")
        save_json(args.out/f"rank{rank}.json",report)
        dist.barrier()
        if rank==0:print(args.mode,args.backend,world,args.out,flush=True)
    finally:dist.destroy_process_group()
if __name__=="__main__":main()
