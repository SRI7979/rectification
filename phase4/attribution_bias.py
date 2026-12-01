"""Cross-document decoder calibration and signed-error analysis on real grouped returns."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse,json,math,os,sys
import numpy as np
import torch
from safetensors import safe_open
from attribution import HERE,CappedLedger,quantize_state,decode_state
from codec import Arm,HEAD,packet,decode,rotate,scale_decode,parts,unpacked,packed,fromraw
from common import save,filehash
OUT=HERE/"attribution_results"
TRACE=Path(os.environ.get("RECT_PRED_TRACE",Path.home()/"Library/Caches/rectification-phase4/pairs"))
SPLITS=HERE/"results"
H=2048
ARMS={"symmetric_fp32":Arm(codec="sym"),"frozen_affine":Arm(codec="affine"),
      "fitted":Arm(codec="offset"),"rotated":Arm(group=16,rot=-32,codec="lloyd",fit="ls")}

def groups(split):
    manifest=json.loads((SPLITS/(split+".json")).read_text())
    seen=set();batches=[]
    for folder in sorted((TRACE/split).glob("batch*")):
        meta=json.loads((folder/"manifest.json").read_text())
        spec=meta["spec"];assert spec["source_sha256"]==filehash(SPLITS/(split+".json"))
        chosen=[]
        for i,row in enumerate(spec["items"]):
            n=len(row["ids"])
            ident=row["id"];assert ident not in seen;seen.add(ident)
            rand=np.random.default_rng(int.from_bytes(sha256(("attribution4/"+ident).encode()).digest()[:8],"little"))
            chosen.append(np.sort(rand.choice(n,min(16 if split=="fit" else 24,n),replace=False)))
        batches.append((folder,meta,chosen))
    if seen!={r["id"] for r in manifest["items"]}:raise ValueError(f"{split} capture incomplete: {len(seen)}")
    for folder,m,chosen in batches:
        for l in range(16):
            p=folder/f"{l:02d}.safetensors"
            with safe_open(p,framework="pt") as f:
                doc=f.get_tensor("document").long()
                ix=torch.cat([torch.where(doc==i)[0][torch.from_numpy(index)] for i,index in enumerate(chosen)])
                exp=f.get_tensor("experts")[ix].long()
                raw=f.get_tensor("raw")[ix]
                gates=f.get_tensor("gates")[ix]
                row=f.get_tensor("rows")[ix].long()
            weighted=(raw*gates.unsqueeze(-1)).float()
            sk=exp//8
            keys=(torch.arange(len(ix))[:,None]*8+sk).flatten()
            active,inv=torch.unique(keys,sorted=True,return_inverse=True)
            g=torch.zeros(len(active),H).index_add_(0,inv,weighted.flatten(0,1)).bfloat16().float()
            r=active//8;s=active%8;remote=(row[r]%8!=s)
            mult=torch.bincount(inv,minlength=len(active))
            ex=torch.zeros_like(mult).scatter_(0,inv,exp.flatten())
            ex=torch.where(mult==1,ex,64)
            yield folder.name,l,g[remote],row[r[remote]],s[remote],r[remote],ex[remote],mult[remote],doc[ix][r[remote]]

def encode_info(name,x,rows,send,l):
    a=ARMS[name];n=len(x)
    if name=="symmetric_fp32":
        t=x.reshape(n,-1,32);s=t.abs().amax(-1,True).masked_fill(t.abs().amax(-1,True)==0,1.)
        indices=((t/s).round().clamp(-1,1)+1).byte()
        buf=np.empty((n,784),np.uint8)
        h=np.zeros(n,HEAD);h["token"]=rows.numpy();h["sender"]=send.numpy();h["home"]=(rows%8).numpy()
        h["layer"]=l;h["bits"]=2;h["width"]=H;h["log_group"]=5;h["scale_bytes"]=4
        buf[:,:16]=h.view(np.uint8).reshape(n,16)
        buf[:,16:528]=packed(indices.reshape(n,H).numpy(),2)
        buf[:,528:]=s.contiguous().view(torch.uint8).numpy().reshape(n,-1)
        s=fromraw(buf[:,528:],torch.float32).unsqueeze(-1)
        c=torch.from_numpy(unpacked(buf[:,16:528],2)).reshape(n,-1,32)
        q=((c.float()-1)*s).reshape_as(x)
        anchor=-s
    else:
        buf=packet(x,a,rows,send,l);q=decode(buf,a,H)
        c=torch.from_numpy(unpacked(buf[:,16:528],2)).reshape(n,-1,a.group)
        meta=buf[:,528:];ng=H//a.group
        s=scale_decode(meta,"f16",ng)
        if a.codec=="affine":
            z=fromraw(meta[:,ng*2:],torch.float16).unsqueeze(-1);anchor=-s*z
        elif a.codec=="offset":anchor=fromraw(meta[:,ng*2:],torch.float16).unsqueeze(-1)
        else:anchor=torch.zeros_like(s) # rotation + zero-origin scalar codebook
    assert buf.shape==(n,784)
    # q from the packet is in model coordinates. For a rotated codec, compute
    # its wire coordinate reconstruction from the re-read codes, avoiding a second round trip.
    if a.rot:
        from codec import levels
        qw=levels(a)[c.long()]*s
    else:qw=q.reshape_as(c)
    ew=qw-rotate(x,a.rot).reshape_as(c)
    offsetbin=torch.bucketize((anchor/s.clamp_min(1e-30)).contiguous(),torch.tensor([-2.5,-1.5,-.5]))
    return q,c.long(),s,anchor,offsetbin,ew

def accumulate(table,idx,s,ew):
    # Each row accumulates numerator and denominator for one bounded LUT.
    normalized_step=s.expand_as(ew)
    i=idx.flatten()
    table[0]+=torch.bincount(i,weights=(-ew*normalized_step).flatten().double(),minlength=table.shape[1])
    table[1]+=torch.bincount(i,weights=(normalized_step*normalized_step).flatten().double(),minlength=table.shape[1])

def fit():
    torch.set_num_threads(1);t0=perf_counter()
    sums={n:torch.zeros(16,2,4,dtype=torch.float64) for n in ARMS}
    extra={n:torch.zeros(16,2,16,dtype=torch.float64) for n in ARMS}
    samples=defaultdict(int)
    for _,l,y,rows,sender,_,_,_,_ in groups("fit"):
        samples[l]+=len(y)
        for name in ARMS:
            q,c,s,_,ob,ew=encode_info(name,y,rows,sender,l)
            accumulate(sums[name][l],c,s,ew)
            accumulate(extra[name][l],c+4*ob,s,ew)
    coeff={n:(v[:,0]/v[:,1].clamp_min(1e-30)).half() for n,v in sums.items()}
    ext={n:(v[:,0]/v[:,1].clamp_min(1e-30)).half() for n,v in extra.items()}
    obj=dict(coefficients=coeff["fitted"],all_coefficients=coeff,conditional_offset=ext,
             calibration_seconds=perf_counter()-t0,counts=dict(samples),fit_sha256=filehash(SPLITS/"fit.json"),
             source_sha256=filehash(Path(__file__)))
    p=OUT/"decoder.pt";tmp=p.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(p)
    print("Calibrated",sum(samples.values()),"messages over",len(samples),"layers in",obj["calibration_seconds"],"seconds",flush=True)

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("stage",choices=["fit","eval"])
    a=arg.parse_args()
    if a.stage=="fit":fit()
    else:from attribution_eval import evaluate;evaluate()
