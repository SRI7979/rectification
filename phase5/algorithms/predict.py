"""Endpoint inputs, physically decoded predictors and sender decisions."""
from functools import lru_cache
import torch
import numpy as np
from safetensors.torch import load_file
from base import OUT,read
from fit import weightpath
from prediction import grouped
from prediction_api import dispatch_buckets
from study4 import fitted
from wire4 import encode4,decode4
from codec import HEAD

@lru_cache(maxsize=80)
def payload(model,name,layer):
    source="shared32" if name=="latent" else name
    return load_file(str(weightpath(model,source,layer)))
def weights(model,name,layer):
    obj=payload(model,name,layer)
    if name=="int8":
        obj={k[:-5]:(v.reshape(-1,64).float()*obj[k[:-5]+"_scale"].float()[:,None]).reshape(v.shape).bfloat16()
             for k,v in obj.items() if k.endswith("_code")}
    return dict(kind="mean" if name=="mean" else "shared",**obj)
def project(h,ids,gates,w,rows,send,ranks,name,latent_h=None):
    if name!="latent" and latent_h is None:return grouped(h,ids,gates,w,rows,send,ranks)
    rows=rows.long();g=gates[rows].float();e=ids[rows].long()
    own=e//(len(w["b"])//ranks)==send[:,None]
    # Explicit identical accumulation order for bias and expert latent coefficients.
    b=torch.zeros(len(rows),h.shape[-1]);z=h.float()@w["V"].float() if latent_h is None else latent_h
    if name=="latent":z=z.bfloat16().float()
    zsum=torch.zeros(len(rows),w["V"].shape[1])
    for j in range(e.shape[1]):
        i=torch.where(own[:,j])[0]
        b[i]+=w["b"][e[i,j]].float()*g[i,j,None]
    for ex in e[own].unique().tolist():
        i,s=torch.where(own&(e==ex))
        zsum[i]+=(z[rows[i]]@w["C"][ex].float())*g[i,s,None]
    if name=="latent":zsum=zsum.bfloat16().float()
    return b+zsum@w["U"].float()
def endpoints(model,name,l,h,g,ids,keys,ranks,nexperts,reuse=False):
    # Endpoint replicas can be installed independently from the same immutable physical weights.
    home_w=weights(model,name,l);sender_w=weights(model,name,l)
    remote=torch.empty(len(keys),h.shape[1]);home=torch.empty_like(remote)
    cached=h.float()@home_w["V"].float() if reuse and name!="mean" else None
    for ix,hf,sf,_ in dispatch_buckets(h,g,ids,keys,ranks,nexperts,l,"bf16"):
        hh,he,hg,hs=hf;sh,se,sg,ss=sf;row=torch.arange(len(ix))
        home[ix]=project(hh,he,hg,home_w,row,hs,ranks,name,cached[keys[ix]//ranks] if cached is not None else None)
        remote[ix]=project(sh,se,sg,sender_w,row,ss,ranks,name)
    return remote,home
def raw_quant(x,rows,send,layer):
    packet=encode4(x,fitted,rows,send,layer)
    return packet,decode4(packet,fitted,x.shape[-1],layer)
def flagview(packet):return packet[:,:16].copy().view(HEAD).reshape(-1)["flags"]
def mode(policy,y,p,rows,send,layer,cal=None):
    if policy=="on":return torch.ones(len(y))
    if policy=="static":return torch.full((len(y),),float(cal["static"]))
    if policy=="random":
        # One reproducible decision per token/sender/layer. No dependence on other tokens.
        a=(rows*131071+send*7993+layer*123457+51981).numpy().astype(np.uint32)
        a^=a>>np.uint32(16);a*=np.uint32(0x7feb352d);a^=a>>np.uint32(15)
        a*=np.uint32(0x846ca68b);a^=a>>np.uint32(16)
        return torch.from_numpy((a.astype(np.float64)/2**32<cal["rate"]).astype(np.float32))
    if policy in ("energy","partial"):
        # ||y-p||² <= ||y||² iff 2<y,p> >= ||p||². Midpoints at 1/4 and 3/4 for partial.
        dot=(y*p).sum(1);pn=p.square().sum(1)
        if policy=="energy":return (2*dot>=pn).float()
        return .5*((4*dot>=pn).float()+(4*dot>=3*pn).float())
    if policy=="range":
        def spread(z):
            lo,hi=torch.aminmax(z.reshape(len(z),-1,32),dim=2)
            return (hi-lo).square().sum(1)
        return (spread(y-p)<=spread(y)).float()
    if policy in ("sample","oracle"):
        if policy=="sample":
            # Cycle an eighth of physical code groups per layer (64 or 32 groups).
            y=y.reshape(len(y),-1,32)[:,layer%8::8].reshape(len(y),-1)
            p=p.reshape(len(p),-1,32)[:,layer%8::8].reshape(len(y),-1)
        def err(z):
            _,q=raw_quant(z,rows,send,layer)
            return (q-z).square().sum(1)
        return (err(y-p)<=err(y)).float()
    raise ValueError(policy)
def send_packet(y,p,alpha,correction,rows,send,layer):
    u=(y-p*alpha[:,None])+correction
    packet,decoded=raw_quant(u,rows,send,layer)
    flags=np.where(alpha.numpy()==0.,4,np.where(alpha.numpy()==.5,8,0)).astype(np.uint8)
    assert HEAD.fields["flags"][1]==14 and np.all(packet[:,14:16]==0)
    packet[:,14]=flags
    return packet,u-decoded
def receive(packet,p,layer,rows=None,send=None):
    head=packet[:,:16].copy().view(HEAD).reshape(-1)
    if not (np.all(head["width"]==p.shape[-1]) and np.all(head["layer"]==layer) and np.all(head["bits"]==2)
            and np.all(head["log_group"]==5) and np.all(head["scale_bytes"]==2)):
        raise ValueError("incompatible fitted packet header")
    if rows is not None and (not np.array_equal(head["token"],rows.numpy()) or
            not np.array_equal(head["home"],(rows%8).numpy()) or not np.array_equal(head["sender"],send.numpy())):
        raise ValueError("return key and endpoint context disagree")
    flags=head["flags"]
    if not np.isin(flags,[0,4,8]).all():raise ValueError("unsupported prediction mode")
    alpha=torch.from_numpy(np.where(flags==4,0.,np.where(flags==8,.5,1.)).astype(np.float32))
    return decode4(packet,fitted,p.shape[-1],layer)+alpha[:,None]*p
