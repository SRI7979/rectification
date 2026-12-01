"""Fit static reconstruction tables on trace window one and screen on window two."""
from dataclasses import asdict,replace
from time import perf_counter
import numpy as np
import torch
from common import HERE,OUT,locked,filehash
from codec import Arm,rotate,packet,decode,parts,book_key

def messages(t):
    all_rows=[[],[]]
    for layer in range(16):
        vals=t["values"][layer]
        ids=t["ids"][layer].long()
        for i,token in enumerate(t["tokens"].tolist()):
            send=ids[i]//8
            for rank in send.unique().tolist():
                if token%8!=rank:
                    group=vals[i,send==rank].float().sum(0).bfloat16().float()
                    all_rows[int(token>=48)].append(group)
    return [torch.stack(rows) for rows in all_rows]

def train(data,b,symmetric):
    sample=data.flatten()[::max(1,data.numel()//90000)].contiguous().numpy()
    k=1<<b
    cb=np.quantile(sample,(np.arange(k)+.5)/k)
    for _ in range(40):
        ids=np.searchsorted((cb[1:]+cb[:-1])/2,sample)
        counts=np.bincount(ids,minlength=k)
        updated=np.divide(np.bincount(ids,sample,minlength=k),counts,out=cb.copy(),where=counts>0)
        if symmetric:updated=(updated-updated[::-1])/2
        if np.abs(updated-cb).max()<1e-5:break
        cb=updated
    return cb.astype(np.float32).tolist()

def vector_trial(train,test):
    # 16 pairs of centroids in R^2 = one nibble per pair; 2 bits/channel.
    def groups(x):return rotate(x,128).reshape(len(x),-1,32)
    y=groups(train)
    sample=(y/y.square().mean(-1,True).sqrt().clamp_min(1e-20)).reshape(-1,2)[::13].contiguous()
    cb=sample[torch.randperm(len(sample),generator=torch.Generator().manual_seed(31010))[:16]].clone()
    for _ in range(24):
        index=torch.cdist(sample,cb).argmin(-1)
        cb=torch.stack([sample[index==j].mean(0) if (index==j).any() else cb[j] for j in range(16)])
    y=groups(test); s=y.square().mean(-1,True).sqrt().half().float()
    z=(y/s.clamp_min(1e-20)).reshape(-1,2)
    start=perf_counter()
    ids=torch.cat([torch.cdist(chunk,cb).argmin(1) for chunk in z.split(8192)])
    err=(cb[ids].reshape_as(y)*s-y).square().sum()/y.square().sum()
    return dict(relative_sse=err.item(),seconds=perf_counter()-start,book=cb.tolist(),static_bytes=128,
                packet_bytes=656,messages=len(y),rot=128,group=32)
def run():
    torch.set_num_threads(2)
    source=HERE/"temporal_results/trace.pt"
    x,y=messages(torch.load(source,weights_only=True))
    grid=[]
    for bits in (2,3,4):
        for rot in (0,-32,32,128):
            for group in ((16,32,64) if bits==2 else (32,64)):
                grid.append(Arm(bits=bits,group=group,rot=rot))
    books={}
    for a in grid:
        t=rotate(x,a.rot).reshape(-1,a.group)
        normalized=t/t.square().mean(1,True).sqrt().clamp_min(1e-20)
        for codec in ("lloyd","asym") if a.bits==2 else ("lloyd",):
            books[book_key(replace(a,codec=codec))]=train(normalized,a.bits,codec=="lloyd")
    locked(OUT/"calibrated.json",books)
    extra=[]
    for a in grid:
        extra.append(replace(a,fit="ls"))
        if a.bits==2 and a.group==32:
            extra.extend([replace(a,param=f) for f in ("pow2","e5m2","hier")]+
                         [replace(a,fit="clip"),replace(a,codec="asym"),replace(a,codec="affine"),
                          replace(a,codec="affine_u8")])
    grid+=extra+[Arm(bits=3,codec="sym"),Arm(bits=4,codec="sym")]
    idx=torch.arange(len(y))
    result=[]
    for a in grid:
        start=perf_counter();p=packet(y,a,idx,idx%7,0);q=decode(p,a,2048)
        result.append(dict(arm=asdict(a),relative_sse=((q-y).square().sum()/y.square().sum()).item(),
                           packet_bytes=p.shape[1],seconds=perf_counter()-start))
    from runner import save
    save(OUT/"trace_screen.json",dict(source_sha256=filehash(source),train_messages=len(x),test_messages=len(y),
                                     trials=result,vector=vector_trial(x,y)))
if __name__=="__main__":run()
