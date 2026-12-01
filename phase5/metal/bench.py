"""Time resident kernels on the actual Apple GPU; preserve every command-buffer sample."""
import argparse
import hashlib
import random
import statistics
from cases import *
from backend import Device
from environment4 import read,save,filehash

def summarize(seq):
    return dict(p50_us=float(np.median(seq)),p95_us=float(np.percentile(seq,95)),samples_us=[round(x,4) for x in seq])
def measure(dev,f,model,name,n):
    c=Case(dev,name,f,model,5)
    components=dict(encode=c.enc,decode=c.dec,combine=c.combine)
    if c.sender:components.update(predict_sender=c.sender,predict_home=c.home)
    components["path"]=c.path
    out={}
    for part,steps in components.items():
        dev.run(steps,6)
        gpu,wall=dev.run(steps,31)
        out[part]=dict(gpu=summarize(gpu),sync_host=summarize(wall),kernels=len(steps))
    digest=hashlib.sha256(dev.read(c.output,(c.t,c.d),"u2").tobytes()).hexdigest()
    result=dict(model=model,name=name,messages=n,participating_positions=c.t,width=c.d,return_bytes=c.m*c.stride,
        packet_bytes=c.stride,state_bytes=c.state_bytes,two_endpoint_model_weight_buffers=c.predweight_bytes*2,
        resident_buffer_bytes=sum(dev.buffers.values()),components=out,output_sha256=digest)
    c.close();return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--sizes",nargs="+",type=int,default=[1,8,32,96,256,1024,4096]);args=p.parse_args()
    torch.set_num_threads(2);dev=Device();base=HERE.parent/"results/metal"
    gate=read(HERE.parent/"results/metal_check.json");assert len(gate["cases"])==2*len(ARMS)
    assert gate["implementation"]=={x:filehash(HERE/x) for x in ("codec.metal","runtime.mm","backend.py","cases.py")}
    for n in args.sizes:
        for model in ("granite","olmoe"):
            f=fixture(model,n);names=list(ARMS);random.Random(51234+n).shuffle(names)
            for name in names:
                path=base/f"{model}-{n:04}-{name}.json"
                if path.exists():continue
                row=measure(dev,f,model,name,n)
                save(path,row);print(n,model,name,round(row["components"]["path"]["gpu"]["p50_us"],1),flush=True)
    dev.close()
