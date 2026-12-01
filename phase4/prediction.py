"""Endpoint-local predictive transforms and an explicit token-to-sender dispatch record."""
from pathlib import Path
import struct
import numpy as np
import torch
from safetensors.torch import load_file

H=2048
HERE=Path(__file__).resolve().parent
ROOT=HERE/"prediction_results"
DHEAD=struct.Struct("<IHHBBBBHH")
DTYPE={"bf16":0,"e5m2":1}

def dispatch_wire(h,ids,gates,token,sender,layer,fmt="bf16",ranks=8,nexperts=64):
    """One route record to one sender. Token home retains a byte-equivalent record."""
    assert h.dtype==torch.bfloat16 and gates.dtype==torch.bfloat16
    e=ids.tolist()
    assert 1<=len(e)<=8 and all(0<=i<nexperts and i//(nexperts//ranks)==sender for i in e)
    raw=h.contiguous().view(torch.uint8) if fmt=="bf16" else h.float().to(torch.float8_e5m2).view(torch.uint8)
    return (DHEAD.pack(token,sender,token%ranks,layer,DTYPE[fmt],len(e),0,len(h),0)
            +bytes(e)+gates.contiguous().view(torch.uint8).numpy().tobytes()+raw.numpy().tobytes())

def dispatch_read(buf):
    token,sender,home,layer,fmt,k,_,width,_=DHEAD.unpack_from(buf)
    if fmt not in (0,1) or len(buf)!=16+3*k+width*(2 if fmt==0 else 1):raise ValueError("bad dispatch length")
    ids=torch.from_numpy(np.frombuffer(buf,dtype=np.uint8,count=k,offset=16).copy()).long()
    gf=torch.from_numpy(np.frombuffer(buf,dtype=np.uint8,count=2*k,offset=16+k).copy()).view(torch.bfloat16)
    x=torch.from_numpy(np.frombuffer(buf,dtype=np.uint8,offset=16+3*k).copy())
    x=x.view(torch.bfloat16) if fmt==0 else x.view(torch.float8_e5m2).to(torch.bfloat16)
    return x,ids,gf,(token,sender,home,layer)

def grouped(h,ids,gates,weights,rows,sender,ranks=8):
    """Predict active remote keys in supplied order using endpoint inputs and fixed parameters."""
    assert h.ndim==2 and ids.shape==gates.shape
    dim=h.shape[-1]; idx=rows.long(); E=ids.long()[idx]; G=gates.float()[idx]
    kind=weights["kind"]
    if kind=="none":return h.new_zeros(len(idx),dim,dtype=torch.float32)
    nexperts=weights["b"].shape[0]
    if nexperts%ranks:raise ValueError("unequal expert placement")
    pick=(E//(nexperts//ranks)==sender[:,None])
    E=E.masked_fill(~pick,0);G=G*pick
    p=torch.zeros(len(idx),dim)
    # Sender combines BF16 gate weights after casting the shared parameters to FP32.
    for slot in range(E.shape[1]):
        act=torch.where(pick[:,slot])[0]
        if len(act):p[act]+=weights["b"][E[act,slot]].float()*G[act,slot,None]
    if kind=="mean":return p
    if kind in ("diag","scalar"):
        wsum=torch.zeros_like(p)
        for slot in range(E.shape[1]):
            act=torch.where(pick[:,slot])[0]
            if len(act):wsum[act]+=weights["D"][E[act,slot]].float()*G[act,slot,None]
        return p+wsum*h[idx].float()
    # Cache Vh once per dispatched token on each endpoint. The caller specifies all
    # senders for a home chunk, or the participating tokens for a single sender.
    if kind.startswith("shared"):
        x=h.float()@weights["V"].float()
        latent=torch.zeros(len(idx),x.shape[-1])
        for e in E[pick].unique().tolist():
            i,s=torch.where(pick&(E==e))
            z=x[idx[i]]
            if kind=="shared-diag":z=z*weights["C"][e].float()
            else:z=z@weights["C"][e].float()
            latent[i]+=z*G[i,s,None]
        return p+latent@weights["U"].float()
    if kind=="layer":
        return p+(h[idx].float()@weights["A"].float()@weights["B"].float())*G.sum(1,keepdim=True)
    if kind=="expert":
        for e in E[pick].unique().tolist():
            i,s=torch.where(pick&(E==e))
            p[i]+=(h[idx[i]].float()@weights["A"][e].float()@weights["B"][e].float())*G[i,s,None]
        return p
    raise ValueError(kind)

def weights_from_file(path,kind):
    return {"kind":kind,**load_file(str(path))}
