"""Probe full captured layer trajectories; repeat three sentinel batch sizes in reverse allocation and sweep order."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from fused import (DEST,HERE,ARMS_USED,WIDTHS,ExtendedDevice,scalar,Fused,allocate_history,trace,grouping,
                   equal,paired,fixture,hashes,cuda_free_load,filehash,read,save)

def raw_sha(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def trajectory(dev,model,t=12):
    d,E,L=(1024,32,24) if model=="granite" else (2048,64,16)
    runs={}
    for name in ARMS_USED:
        hist=int(name=="shared32_single")
        astate,bstate=[allocate_history(dev,hist,t,d) for _ in range(2)]
        seen=set();rows=[]
        try:
            for l in range(L):
                data=trace(model,l);h,e,g,y=(data[k][:t] for k in ("h","experts","gates","raw"))
                f=grouping(h,e,g,y*g[:,:,None],E);keys=set(f["keys"].tolist());m=len(keys)
                a=scalar(dev,name,f,model,l,astate);b=Fused(dev,name,f,model,l,bstate)
                try:
                    dev.run(a.path);dev.run(b.path)
                    w=dev.read(a.wire,(m,a.stride),"u1");o=dev.read(a.output,(t,d),"u2")
                    equal(w,dev.read(b.wire,w.shape,"u1"),"all-layer recurrent wire")
                    equal(o,dev.read(b.output,o.shape,"u2"),"all-layer recurrent combine")
                    for k,v in zip(astate,bstate):
                        n=dev.buffers[k];equal(dev.read(k,(n,),"u1"),dev.read(v,(n,),"u1"),"all-layer recurrent history")
                    rows.append(dict(layer=l,messages=m,revisits=len(keys&seen),packet_bytes=w.nbytes,
                        raw_input_hashes={k:raw_sha(v) for k,v in zip(("h","ids","gates","expert_outputs"),(h,e,g,y))},
                        output_sha256=hashlib.sha256(o.tobytes()).hexdigest(),packet_sha256=hashlib.sha256(w.tobytes()).hexdigest()))
                    seen|=keys
                finally:a.close();b.close()
        finally:dev.release([*astate,*bstate])
        runs[name]=rows
    return runs

def main():
    torch.set_num_threads(1);gate=DEST/"parity.json";source=hashes();assert read(gate)["source_sha256"]==source
    dev=ExtendedDevice(["fused.metal"]);extra_hash=filehash(Path(__file__))
    try:
        for model in WIDTHS:
            save(DEST/f"trajectory-{model}.json",dict(passed=True,source_sha256=source,check_sha256=extra_hash,
                 scope="Preexisting grouped BF16 development captures at all layers; independent recurrent banks, exact outputs and packets.",
                 raw=trajectory(dev,model)))
        for size in (4096,96,8):
            for model in reversed(WIDTHS):
                f=fixture(model,size)
                for name in reversed(ARMS_USED):
                    b=Fused(dev,name,f,model,5);a=scalar(dev,name,f,model,5)
                    try:
                        load=cuda_free_load()
                        timing=paired(dev,dict(fused=b.path,scalar=a.path),warm=8,repeats=19,seed=510835+size)
                        equal(dev.read(a.output,(a.t,a.d),"u2"),dev.read(b.output,(b.t,b.d),"u2"),"repeat combine")
                        save(DEST/f"repeat-{model}-{size:04}-{name}.json",dict(model=model,name=name,messages=size,
                            source_sha256=source,check_source=extra_hash,path=timing,background_start=load,background_end=cuda_free_load()))
                    finally:b.close();a.close()
    finally:dev.close()
if __name__=="__main__":main()
