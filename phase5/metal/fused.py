"""Paired Apple GPU evaluation of an inline final projection in both predictive codec endpoints."""
import argparse
import hashlib
import json
import os
import random
import subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from backend import step,Step
from cases import HERE,ARMS,Case,bits,bf,fixture,trace,grouping,model_weights,dispatch_buckets,parts4
from optimized import ExtendedDevice
from bench import summarize
from environment4 import save,read,filehash
from prediction import grouped
from wire4 import decode4

DEST=HERE.parent/"results/fused"
ARMS_USED=("shared32_plain","shared32_single")
WIDTHS=("granite","olmoe")
SIZES=(1,8,32,96,256,1024,4096)

class Fused:
    def __init__(self,dev,name,f,model,l,state=None,debug=False):
        if name not in ARMS_USED:raise ValueError("Fusion currently implements always-on frozen shared32 only")
        self.dev=dev;self.b=[];self.name=name
        self.t,self.d=t,d=f["h"].shape
        keys=f["keys"];self.m=m=len(keys);row=keys//8;send=keys%8
        slot=row*7+send-(send>row%8).long()
        self.stride=stride=sum(parts4(ARMS[name],d));p=(d,8,l,m,t,stride,t*7,32)
        self.prm=p;new=self.new;self.banks=banks=int(name=="shared32_single");self.state_bytes=banks*7*t*(d+d//32)
        rt=new(torch.stack([row,send,slot,torch.zeros_like(row)],1).int().numpy())
        self.wire=new(m*stride);self.output=new(t*d*2);y=new(bits(f["y"]));local=new(bits(f["local"]))
        self.gather=np.full((t,8),-1,np.int32)
        self.gather[f["local_rows"],f["local_rows"]%8]=-2
        self.gather[row.numpy(),send.numpy()]=np.arange(m)
        table=new(self.gather)
        self.state=state if state is not None else (new(max(4,banks*7*t*d)),new(max(4,banks*7*t*d//32)))
        w=model_weights(model,l)
        self.predweight_bytes=sum(x.nbytes for x in w.values())
        hsent=torch.empty(m,d,dtype=torch.bfloat16)
        fields=[(torch.full((m,8),-1,dtype=torch.int32),torch.zeros(m,8,dtype=torch.bfloat16)) for _ in range(2)]
        for use,home,sender,_ in dispatch_buckets(f["h"],f["g"],f["ids"],keys,8,f["nexperts"],l,"bf16"):
            hsent[use]=sender[0]
            for (ids,gs),data in zip(fields,(sender,home)):
                n=data[1].shape[1];ids[use,:n]=data[1].int();gs[use,:n]=data[2]
        self.sender=[];self.home=[];final=[]
        for h,which,(ix,g),stages in zip((hsent,f["h"]),(torch.arange(m),row),fields,(self.sender,self.home)):
            hbuf=new(bits(h));whichbuf=new(which.int().numpy());idbuf=new(ix.numpy());gbuf=new(bits(g))
            V,C,U,bias=[new(bits(w[k])) for k in ("V","C","U","b")]
            x=new(len(h)*32*4);z=new(m*32*4)
            stages.extend([step("project",[hbuf,V,x],(len(h),1,256),p),
                    step("mix_latent",[x,whichbuf,idbuf,gbuf,C,z],(m,1,32),p)])
            final.append([z,idbuf,gbuf,U,bias])
        kind="single" if banks else "plain"
        # Production compiler eliminates every access to the bound four-byte debug placeholder.
        stub=new(4);self.debug=None
        ea=[y,rt,self.wire,*self.state,*final[0]]
        da=[self.wire,table,table,local,self.output,*final[1]]
        self.enc=[step("fused_pack_"+kind,[*ea,stub],(d//64,m,64),p)]
        self.combine=[step("fused_combine",[*da,stub],(d//64,t,64),p)]
        if debug:
            self.debug=(new(8*m*d),new(8*m*d))
            self.inspect_enc=[step("fused_inspect_"+kind,[*ea,self.debug[0]],(d//64,m,64),p)]
            self.inspect_dec=[step("fused_inspect_combine",[*da,self.debug[1]],(d//64,t,64),p)]
        self.path=self.sender+self.home+self.enc+self.combine
    new=Case.new
    close=Case.close

def hashes():
    return {k:filehash(HERE/k) for k in ("fused.py","fused.metal","codec.metal","backend.py","cases.py","runtime.mm","optimized.py")}

def scalar(dev,name,f,model,l,state=None,debug=False):
    c=Case(dev,name,f,model,l,state)
    if not debug:
        old=c.restored;c.restored=c.new(4)
        c.combine[0].ids[4]=c.restored
        c.b.remove(old);dev.release([old])
    return c

def memory(dev,c):return sum(dev.buffers[key] for key in c.b)

def cuda_free_load():
    ps=subprocess.run(["ps","-axo","command"],capture_output=True,text=True,check=True).stdout.splitlines()
    return dict(time_utc=datetime.now(timezone.utc).isoformat(),load_average=list(os.getloadavg()),
        active_research_workers={p:sum(("bin/python" in line and p in line and "/bin/zsh" not in line) for line in ps)
            for p in ("phase5/metal/staged.py","phase5/algorithms/live5.py","phase5/metal/trajectory.py","phase5/metal/greedy.py","phase5/metal/resident_granite.py")})

def equal(x,y,label):
    if not np.array_equal(x,y):
        raise AssertionError(f"{label}: {int((x!=y).sum())} different elements, max abs {np.max(np.abs(x.astype('f8')-y.astype('f8')))}")

def allocate_history(dev,banks,t,d):
    return (dev.buf(max(4,banks*t*7*d)),dev.buf(max(4,banks*t*7*d//32)))

def check(dev,model,name):
    t=12;d=1024 if model=="granite" else 2048;E=32 if model=="granite" else 64;bank=int(name=="shared32_single")
    # Separate persistent banks persist through different routed layers. The diagnostic encoder writes its own bank.
    old_a,old_b,old_c=[allocate_history(dev,bank,t,d) for _ in range(3)]
    layers=[];previous=set()
    try:
        for l in (0,5,8):
            real=trace(model,l);h,e,g,y=(real[k][:t] for k in ("h","experts","gates","raw"))
            f=grouping(h,e,g,y*g[:,:,None],E);m=len(f["keys"])
            a=scalar(dev,name,f,model,l,old_a,True);b=Fused(dev,name,f,model,l,old_b,False)
            c=Fused(dev,name,f,model,l,old_c,True)
            try:
                dev.run(a.sender+a.home+a.enc+a.dec+a.combine);dev.run(b.path)
                dev.run(c.sender+c.home+c.inspect_enc+c.inspect_dec)
                wire=dev.read(a.wire,(m,a.stride),"u1")
                for v in (b,c):
                    equal(wire,dev.read(v.wire,wire.shape,"u1"),"packet")
                    equal(dev.read(a.output,(t,d),"u2"),dev.read(v.output,(t,d),"u2"),"combined")
                send_pred=dev.read(a.predictors[0],(m,d),"f4");home_pred=dev.read(a.predictors[1],(m,d),"f4")
                s,local_q=dev.read(c.debug[0],(2,m,d),"f4");home,recon=dev.read(c.debug[1],(2,m,d),"f4")
                equal(s,send_pred,"encoder prediction");equal(home,home_pred,"receiver prediction")
                equal(s,home,"independent endpoint predictions")
                equal(local_q,decode4(wire,ARMS[name],d,l).numpy(),"sender reconstructed residual")
                equal(recon,dev.read(a.restored,(m,d),"f4"),"decoder output")
                for st,ref,prod in zip(old_c,old_a,old_b):
                    n=dev.buffers[ref];expected=dev.read(ref,(n,),"u1")
                    equal(expected,dev.read(st,(n,),"u1"),"diagnostic history")
                    equal(expected,dev.read(prod,(n,),"u1"),"production history")
                # Reorder only arriving wire rows. Corresponding home-side predictions retain original row order.
                rng=np.random.default_rng(5155+l);perm=rng.permutation(m);inv=perm.argsort()
                table=b.gather.copy();hit=table>=0;table[hit]=inv[table[hit]]
                shuffled=Step.from_buffer_copy(b.combine[0]);shuffled.ids[0]=b.new(wire[perm]);shuffled.ids[1]=b.new(table)
                dev.run([shuffled])
                equal(dev.read(a.output,(t,d),"u2"),dev.read(b.output,(t,d),"u2"),"permuted return combine")
                keys=f["keys"];wp=model_weights(model,l)
                cpu=grouped(h,e,g,wp|{"kind":"shared"},keys//8,keys%8,8)
                err=torch.from_numpy(s).double()-cpu.double()
                rel=float(err.norm()/cpu.double().norm().clamp_min(1e-12))
                assert rel<1e-4
                keyset=set(keys.tolist())
                layers.append(dict(layer=l,messages=m,revisiting_pairs=len(previous&keyset),packet_bytes=m*a.stride,
                    equal_header_bytes=16*m,equal_code_bytes=m*d//4,equal_parameter_bytes=m*(4*d//32),
                    equal_predictions_per_endpoint=m*d,equal_reconstructed_residual_elements=m*d,
                    equal_merged_bf16_elements=t*d,history_bytes_compared=bank*7*t*(d+d//32),shuffled_arrival_exact=True,
                    cpu_reference_prediction_relative_rms=rel,parameter_sha256=filehash((HERE.parents[1]/"phase4"/
                    ("granite_results" if model=="granite" else "prediction_results")/"models/shared32"/f"{l:02}.safetensors"))))
                previous|=keyset
            finally:
                a.close();b.close();c.close()
    finally:dev.release([*old_a,*old_b,*old_c])
    return dict(model=model,candidate=name,layers=layers)

def paired(dev,methods,warm=6,repeats=31,seed=1):
    rng=random.Random(seed);stats={name:dict(gpu=[],host=[],warm=[]) for name in methods};orders=[]
    for i in range(warm+repeats):
        keys=list(methods);rng.shuffle(keys);orders.append(keys)
        for k in keys:
            gpu,host=dev.run(methods[k]);store=stats[k]
            if i<warm:store["warm"].append(float(gpu[0]))
            else:store["gpu"].append(float(gpu[0]));store["host"].append(float(host[0]))
    baseline=np.array(stats["scalar"]["gpu"]);fused=np.array(stats["fused"]["gpu"]);delta=fused-baseline
    boot=np.random.default_rng(seed).integers(0,repeats,(3000,repeats))
    return dict(samples={k:dict(gpu=summarize(x["gpu"]),synchronized_host=summarize(x["host"]),
                warmup_gpu_us=x["warm"],launches=len(methods[k])) for k,x in stats.items()},
                schedule=orders,paired_median_gpu_delta_us=float(np.median(delta)),
                paired_bootstrap_median_delta_95_us=np.percentile(np.median(delta[boot],axis=1),[2.5,97.5]).tolist())

def measure(dev,model,name,f,size):
    a=scalar(dev,name,f,model,5);b=Fused(dev,name,f,model,5)
    try:
        load=cuda_free_load()
        stages=dict(path=(a.path,b.path),sender_final_fit_pack_state=(a.sender[-1:]+a.enc,b.enc),
                    receiver_final_unpack_combine=(a.home[-1:]+a.combine,b.combine))
        components={}
        for i,(label,(x,y)) in enumerate(stages.items()):
            components[label]=paired(dev,dict(scalar=x,fused=y),warm=6 if i==0 else 3,
                                    repeats=31 if i==0 else 13,seed=50131+size+101*i)
        # Component probes change history. Check both have had an equal number of writes and final outputs agree.
        dev.run(a.path);dev.run(b.path)
        equal(dev.read(a.wire,(b.m,b.stride),"u1"),dev.read(b.wire,(b.m,b.stride),"u1"),"benchmark final wire")
        equal(dev.read(a.output,(b.t,b.d),"u2"),dev.read(b.output,(b.t,b.d),"u2"),"benchmark final output")
        return dict(model=model,name=name,messages=size,width=b.d,tokens=b.t,packet_bytes=b.stride,
            state_bytes_per_path=b.state_bytes,weights_bytes_two_endpoints=2*b.predweight_bytes,
            scalar_resident_bytes=memory(dev,a),fused_resident_bytes=memory(dev,b),
            eliminated_prediction_workspace_bytes=8*b.m*b.d,eliminated_logical_prediction_read_write_bytes=16*b.m*b.d,
            source_sha256=hashes(),components=components,background_start=load,background_end=cuda_free_load(),final_packets_and_combined_equal=True)
    finally:a.close();b.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("job",choices=("check","bench"));p.add_argument("--sizes",nargs="+",type=int,default=list(SIZES))
    v=p.parse_args();torch.set_num_threads(1);dev=ExtendedDevice(["fused.metal"]);gate=DEST/"parity.json"
    try:
        if v.job=="check":
            result=[check(dev,m,n) for m in WIDTHS for n in ARMS_USED]
            save(gate,dict(passed=True,device=dev.lib.rl_info(dev.ctx).decode(),source_sha256=hashes(),results=result))
            print("fused parity passed",flush=True)
        else:
            g=read(gate);assert g["passed"] and g["source_sha256"]==hashes()
            from functools import lru_cache
            import cases
            cases.trace=lru_cache(maxsize=2)(cases.trace)
            for size in v.sizes:
                for m in WIDTHS:
                    f=fixture(m,size)
                    for n in ARMS_USED:
                        dst=DEST/f"{m}-{size:04}-{n}.json"
                        if dst.exists():
                            assert read(dst)["source_sha256"]==hashes()
                            continue
                        rec=measure(dev,m,n,f,size);save(dst,rec)
                        print(m,n,size,rec["components"]["path"]["paired_median_gpu_delta_us"],flush=True)
    finally:dev.close()
if __name__=="__main__":main()
