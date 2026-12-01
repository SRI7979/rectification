"""Development challenge to the ordinary quantization baseline at the fixed caps."""
from dataclasses import asdict,replace
import torch
from common import OUT,HERE,read,locked,dev_items
from calibrate import messages
from codec import Arm,packet,decode
from live import run_batch

def controls():
    x,_=messages(torch.load(HERE/"temporal_results/trace.pt",weights_only=True))
    idx=torch.arange(len(x));rows=[]
    for b,g in [(2,32),(3,64)]:
        for r in (0,-32,32,128):
            a=Arm(bits=b,group=g,codec="offset",rot=r)
            p=packet(x,a,idx,idx%7,0);q=decode(p,a,2048)
            rows.append(dict(arm=asdict(a),relative_sse=((x-q).square().sum()/x.square().sum()).item(),packet=p.shape[1]))
    locked(OUT/"offset_trace.json",rows)
    return selected()
def selected():
    rows=read(OUT/"offset_trace.json");out=[]
    for b,g in [(2,32),(3,64)]:
        sub=[r for r in rows if r["arm"]["bits"]==b and r["arm"]["rot"]]
        out.extend([Arm(bits=b,group=g,codec="offset"),Arm(**min(sub,key=lambda x:x["relative_sse"])["arm"])])
    out.extend([Arm(bits=3,codec="sym"),Arm(bits=3,group=64,codec="affine")])
    return out
def execute(model):
    from stages import native,cr
    plains=controls()
    arms=[native,*plains,*[cr(a) for a in plains]]
    items=dev_items(2,6,64);locked(OUT/"challenge_plan.json",dict(arms=[asdict(a) for a in arms],items=items))
    run_batch(model,items,arms,OUT/"challenge")
