"""Development-only layer replay using frozen expert slices and fitted endpoint weights."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=Path.home()/"Library/Caches"
OUT=HERE/"results"
sys.path.insert(0,str(ROOT/"phase8/codec"))
import live
import packets
import entropy

prior=live.prior
ARCH={"olmoe":(16,64,"errorledger-olmoe"),"granite":(24,32,"rectification-granite-1b")}
DISPATCH=("fp8","nv4","mx4","int4")


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def atomic_json(path,obj):
    temp=path.with_suffix(".tmp")
    with temp.open("w") as f:json.dump(obj,f,allow_nan=False);f.write("\n")
    temp.replace(path)


def archive(model,split,l):
    base=CACHE/"rectification-phase5/algorithm-traces"/model/split
    if model=="olmoe" and split=="dev":base=CACHE/"rectification-phase4/pairs/dev/batch00"
    return base/f"{l:02}.safetensors"


def sample(model,split,l):
    src=archive(model,split,l);data=load_file(str(src))
    documents=data["document"].long()
    group=documents.unique(sorted=True)
    k,nt=(8,12) if split=="dev" else (2,48)
    assert len(group)==nt
    selected=[]
    for key in group:
        ix=torch.where(documents==key)[0]
        assert len(ix)>=k
        selected.extend(ix[(2*j+1)*len(ix)//(2*k)].item() for j in range(k))
    rec={a:v[selected] for a,v in data.items()}
    return rec,digest(src)


def block_decode(x,kind):
    if kind=="bf16":return x
    if kind=="fp8":return packets.legacy.reconstruct(*packets.legacy.fp8(x))
    return packets.restore(*packets.components(x,kind),kind)


class Keys:
    def __init__(self,rec,nexp):
        n,d=rec["h"].shape
        ids=rec["experts"].long();gates=rec["gates"]
        own=ids//(nexp//8)
        valid=own!=rec["rows"][:,None]%8
        t,j=torch.where(valid)
        key,inv=(t*8+own[t,j]).unique(return_inverse=True,sorted=True)
        self.idx=(t,j);self.inv=inv
        self.t=key//8;self.s=key%8
        self.rows=rec["rows"][self.t].long()
        self.n=n;self.w=d;self.ns=len(t);self.ng=len(key)
        self.gate=gates;self.ids=ids
        self.own=own[self.t]==self.s[:,None]
        self.original=self.group(rec["raw"][t,j]*gates[t,j,None])
        self.combined=self.combine(self.original)
        self.energy=float(self.combined.double().square().sum())
        assert self.energy>0 and self.ns>=self.ng>32 and (self.rows%8!=self.s).all()

    def group(self,vals):
        return torch.zeros(self.ng,self.w).index_add_(0,self.inv,vals.float()).bfloat16().float()

    def combine(self,vals):
        return torch.zeros(self.n,self.w).index_add_(0,self.t,vals.float())

    def distortion(self,vals):
        return float((self.combine(vals).double()-self.combined.double()).square().sum())/self.energy

    def predict(self,x,weights):
        result=torch.zeros(self.ng,self.w)
        counts=self.own.sum(1)
        for k in counts.unique().tolist():
            ix=torch.where(counts==k)[0];token=self.t[ix];mask=self.own[ix]
            e=self.ids[token][mask].reshape(-1,k);g=self.gate[token][mask].reshape(-1,k)
            result[ix]=prior.side.predict_endpoint((x[token],e,g,self.s[ix]),weights,8)
        return result

    def bytes(self,dispatch,ret):
        d=self.ng*(16+packets.payload_size(dispatch,self.w))+3*self.ns
        r=self.ng*(16+packets.payload_size(ret,self.w))
        return d,r


class Experts:
    """Map only the one expert currently evaluated; never instantiate a model."""
    def __init__(self,model):
        self.model=model;self.path=CACHE/ARCH[model][2]
        self.index=json.loads((self.path/"model.safetensors.index.json").read_text())["weight_map"]

    def evaluate(self,l,rec,keys,dispatch):
        x=[block_decode(rec["h"],kind) for kind in dispatch]
        t,j=keys.idx;eid=keys.ids[t,j]
        vals=torch.empty(len(x),len(t),keys.w,dtype=torch.bfloat16)
        for e in eid.unique().tolist():
            ix=torch.where(eid==e)[0]
            h=torch.cat([v[t[ix]] for v in x])
            prefix=f"model.layers.{l}."
            with ExitStack() as stack:
                shards={}
                def weight(key,fused=False):
                    key=prefix+key+".weight";name=self.index[key]
                    if name not in shards:
                        shards[name]=stack.enter_context(safe_open(self.path/name,framework="pt"))
                    shard=shards[name]
                    return shard.get_slice(key)[e,:,:] if fused else shard.get_tensor(key)
                if self.model=="granite":
                    a,b=F.linear(h,weight("block_sparse_moe.input_linear",True)).chunk(2,-1)
                    y=F.linear(F.silu(a)*b,weight("block_sparse_moe.output_linear",True))
                else:
                    p=f"mlp.experts.{e}."
                    y=F.linear(F.silu(F.linear(h,weight(p+"gate_proj")))*F.linear(h,weight(p+"up_proj")),weight(p+"down_proj"))
            vals[:,ix]=y.reshape(len(x),len(ix),-1)*keys.gate[t[ix],j[ix]][None,:,None]
        return dict(zip(dispatch,x)),{kind:keys.group(v) for kind,v in zip(dispatch,vals)}


def return_codec(u,key,l,kind):
    if kind in ("fit4","rot3"):
        bits=4 if kind=="fit4" else 3
        arm=prior.METHODS[f"fp8_ordinary{bits}"].codec
        ys=[];codes=[]
        for start in range(0,len(u),128):
            sl=slice(start,start+128)
            wire=live.ENCODE(u[sl],arm,key.rows[sl],key.s[sl],l)
            assert wire.shape[1]==16+packets.payload_size(kind,key.w)
            ys.append(live.DECODE(wire,arm,key.w,l))
            if bits==4:codes.append(prior.side.codec.unpacked(wire[:,16:16+key.w//2],4))
        return torch.cat(ys),np.concatenate(codes) if codes else None
    return block_decode(u.bfloat16(),kind).float(),None


def weights(model,kind,l):
    return (prior.granite_weights if model=="granite" else prior.side.weights)(kind,l)


def collect(model,l,ex,func):
    hist=[];samples=[];cal={};report={}
    for split in ("fit","dev"):
        rec,sha=sample(model,split,l)
        key=Keys(rec,ARCH[model][1])
        kinds=("fp8",) if split=="fit" else ("bf16",*DISPATCH)
        hidden,targets=ex.evaluate(l,rec,key,kinds)
        report[split]={"archive_sha256":sha,"selected_source_rows":rec["rows"].tolist(),
                       "selected_document":rec["document"].tolist(),"remote_groups":key.ng,
                       "remote_slots":key.ns,"positions":key.n,"combined_remote_energy":key.energy}
        pred=key.predict(hidden["fp8"],weights(model,"shared32",l))
        fit_codes={};entropy_obs={}
        for label,p in (("ordinary",0.),("predict",pred)):
            u=targets["fp8"]-p
            qfit,idx=return_codec(u,key,l,"fit4")
            if split=="fit":cal[label]=entropy.calibrate(u)
            fixedidx,qfixed,nclip=entropy.fixed_quant(u,cal[label])
            for suffix,codes,q in (("fit",idx,qfit),("fixed",fixedidx,qfixed)):
                mode=label+"_"+suffix
                if split=="fit":fit_codes[mode]=entropy.count(codes)
                else:
                    k=entropy.MODES.index(mode)
                    item=entropy.measure(hist[k],codes,mode,func,key.bytes("fp8","fit4")[0])
                    item.update(innovation_sse=float(u.double().square().sum()),return_error_sse=float((u-q).double().square().sum()),
                                fixed_step=cal[label] if suffix=="fixed" else None,
                                fixed_clipped_coordinates=nclip if suffix=="fixed" else None)
                    entropy_obs[mode]=(item,codes[:32].copy())
        if split=="fit":hist=[fit_codes[m] for m in entropy.MODES];continue
        report["entropy"]={m:entropy_obs[m][0] for m in entropy.MODES}
        samples=[entropy_obs[m][1] for m in entropy.MODES]
        report["replay_bf16_relative_error"]=key.distortion(targets["bf16"])
        report["replay_bf16_grouped_max_abs"]=float((key.original-targets["bf16"]).abs().max())
        allactions={}
        for kind in DISPATCH:
            y=targets[kind];x=hidden[kind]
            preds={"off":0.,"shared":key.predict(x,weights(model,"shared32",l)) if kind!="fp8" else pred,
                   "route":key.predict(x,weights(model,"mean",l))}
            for predictor,p in preds.items():
                returns=("fit4","rot3") if predictor!="off" else tuple(dict.fromkeys(("fp8","fit4","rot3",kind)))
                for ret in returns:
                    recon,_=return_codec(y-p,key,l,ret)
                    db,rb=key.bytes(kind,ret)
                    allactions[f"{kind}/{ret}/{predictor}"]={"distortion":key.distortion(recon+p),
                        "dispatch_bytes":db,"return_bytes":rb,"bytes":db+rb}
        report["actions"]=allactions
    return report,np.stack(hist),np.stack(samples)


@torch.inference_mode()
def run(model):
    torch.set_num_threads(1)
    out=OUT/model;out.mkdir(parents=True,exist_ok=True)
    ex=Experts(model);func=entropy.compile_reference()
    for l in range(ARCH[model][0]):
        record=out/f"layer{l:02}.json";array=out/f"layer{l:02}.npz"
        if record.is_file() and array.is_file():continue
        report,hist,samples=collect(model,l,ex,func)
        temp=array.with_suffix(".tmp")
        with temp.open("wb") as f:np.savez_compressed(f,fit_counts=hist,sample_codes=samples)
        temp.replace(array);atomic_json(record,report)
        print(model,l,report["replay_bf16_relative_error"],flush=True)
    arrays=[np.load(p) for p in sorted(out.glob("layer*.npz"))]
    temp=OUT/(f"entropy_{model}.tmp")
    with temp.open("wb") as f:np.savez_compressed(f,**{k:np.stack([a[k] for a in arrays]) for k in ("fit_counts","sample_codes")})
    temp.replace(OUT/f"entropy_{model}.npz")


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("models",nargs="+",choices=tuple(ARCH))
    for name in arg.parse_args().models:run(name)
