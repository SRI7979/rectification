"""Two endpoint-local reconstructions. Only dispatch data and immutable fitted weights enter."""
from functools import lru_cache
import numpy as np
import torch
from prediction import DHEAD,ROOT,grouped,weights_from_file

@lru_cache(maxsize=32)
def weights(name,layer):
    if name=="zero":return {"kind":"none"}
    kind="shared-diag" if name.startswith("sharedD") else ("shared" if name.startswith("shared") else name)
    return weights_from_file(ROOT/"models"/name/f"{layer:02d}.safetensors",kind)

def dispatch_buckets(hidden,gates,ids,keys,ranks,nexperts,layer,fmt):
    rows=keys//ranks;send=keys%ranks
    assert hidden.dtype==torch.bfloat16 and gates.dtype==torch.bfloat16
    assert hidden.ndim==2 and nexperts>0 and nexperts%ranks==0
    assert len(keys)==len(keys.unique()) and torch.equal(keys,keys.sort().values)
    selected=ids[rows].long();sel=(selected//(nexperts//ranks)==send[:,None]);counts=sel.sum(1)
    assert (counts>0).all() and (rows%ranks!=send).all()
    for k in counts.unique().tolist():
        use=torch.where(counts==k)[0];token=rows[use];sender=send[use];home=token%ranks
        own=sel[use];e=selected[use][own].reshape(-1,k).byte()
        w=gates[token][own].reshape(-1,k).contiguous()
        x=hidden[token].contiguous(); width=x.shape[1];n=len(x)
        if fmt=="e5m2":xb=x.float().to(torch.float8_e5m2).view(torch.uint8).numpy()
        elif fmt=="bf16":xb=x.view(torch.uint8).numpy()
        else:raise ValueError(fmt)
        qb=xb.shape[1]
        wire=np.empty((n,16+3*k+qb),dtype=np.uint8)
        hd=np.dtype([("t","<u4"),("s","<u2"),("h","<u2"),("l","u1"),("f","u1"),
                     ("k","u1"),("pad","u1"),("w","<u2"),("flags","<u2")])
        header=np.zeros(n,dtype=hd)
        for key,v in (("t",token),("s",sender),("h",home),("l",layer),("f",int(fmt=="e5m2")),("k",k),("w",width)):
            header[key]=v
        wire[:,:16]=header.view(np.uint8).reshape(n,16)
        wire[:,16:16+k]=e.numpy();wire[:,16+k:16+3*k]=w.view(torch.uint8).numpy()
        wire[:,16+3*k:]=xb
        # The home mirrors dispatch precision using its original local activation.
        home_x=x.clone() if fmt=="bf16" else x.float().to(torch.float8_e5m2).to(torch.bfloat16)
        home_fields=(home_x,e.long().clone(),w.clone(),sender.clone())
        # The expert process has no access to other senders' route plans or h storage.
        sent_x=torch.from_numpy(wire[:,16+3*k:].copy())
        sent_x=sent_x.view(torch.bfloat16) if fmt=="bf16" else sent_x.view(torch.float8_e5m2).to(torch.bfloat16)
        sent_ids=torch.from_numpy(wire[:,16:16+k].copy()).long()
        sent_w=torch.from_numpy(wire[:,16+k:16+3*k].copy()).view(torch.bfloat16)
        actual_header=wire[:,:16].copy().view(hd).reshape(-1)
        sent_sender=torch.from_numpy(actual_header["s"].astype(np.int64))
        sender_fields=(sent_x,sent_ids,sent_w,sent_sender)
        yield use,home_fields,sender_fields,wire

def predict_endpoint(fields,params,ranks):
    h,ids,gates,send=fields
    return grouped(h,ids,gates,params,torch.arange(len(h)),send,ranks)

@torch.inference_mode()
def endpoints(name,layer,hidden_flat_BF16,gates_BF16,ids,sorted_remote_pair_keys,ranks,nexperts,fmt="bf16"):
    h=hidden_flat_BF16; keys=sorted_remote_pair_keys;w=weights(name,layer)
    home=torch.empty(len(keys),h.shape[1]);sender=torch.empty_like(home)
    for use,home_fields,sender_fields,_ in dispatch_buckets(h,gates_BF16,ids,keys,ranks,nexperts,layer,fmt):
        home[use]=predict_endpoint(home_fields,w,ranks)
        sender[use]=predict_endpoint(sender_fields,w,ranks)
    return sender,home
