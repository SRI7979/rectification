"""Eight virtual owners of the routed DeepSeek experts, with native shared expert and FP32 gates."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase6/deepseek"))
import experiment as prior
from study4 import fitted, cr
from wire4 import encode4, decode4
from prediction import grouped
from common import Store
sys.path.insert(0, str(ROOT / "phase6/sideinfo"))
from protocol import fp8, reconstruct, HEAD


def transfer(x, ids, gates, token, peer, layer, returning=False):
    """A complete record per active pair. The original publisher's gates require four bytes."""
    n, width = x.shape
    slots = ids.shape[1]
    assert n and width % 128 == 0 and ids.shape == gates.shape
    assert gates.dtype == torch.float32
    meta = np.zeros(n, dtype=HEAD)
    for name, value in dict(token=token, peer=peer, home=token%8, layer=layer, format=2,
                            slots=slots, features=0, width=width, flags=int(returning)).items():
        meta[name] = value
    code, scale = fp8(x)
    def raw(t):
        return t.contiguous().view(torch.uint8).numpy().reshape(n,-1)
    wire = np.concatenate((meta.view('u1').reshape(n,16),raw(ids.byte()),raw(gates),raw(code),raw(scale)),axis=1)
    rx = wire.copy()
    hdr = rx[:,:16].copy().view(HEAD).reshape(-1)
    assert np.array_equal(hdr,meta) and np.all(hdr['peer']!=hdr['home'])
    def component(start,end,dtype):
        if end==start:return torch.empty(n,0,dtype=dtype)
        return torch.from_numpy(rx[:,start:end].copy()).view(dtype)
    used = 16+5*slots
    remote_ids = component(16,16+slots,torch.uint8).long()
    remote_gates = component(16+slots,used,torch.float32)
    remote_h = reconstruct(component(used,used+width,torch.uint8),component(used+width,None,torch.float16))
    assert torch.equal(remote_ids,ids) and torch.equal(remote_gates,gates)
    assert wire.nbytes==n*(16+5*slots+width+2*(width//128))
    return remote_h, remote_ids, remote_gates, wire.nbytes


class Intervention:
    def __init__(self,name,parameters):
        self.name=name
        ident=name.removeprefix('fp8_')
        self.bits=0 if ident=='fp8' else int(ident[-1])
        if self.bits and (self.bits not in (3,4) or ident[:-1] not in ('ordinary','cr','pred','pred_cr')):
            raise ValueError(name)
        self.prediction='pred' in ident
        self.feedback='cr' in ident
        self.codec=replace(fitted,bits=self.bits,group=64,rot=128 if self.bits==3 else 0)
        if self.feedback:self.codec=cr(self.codec)
        self.sender={i:dict(w,kind='shared') for i,w in parameters.items()} if self.prediction else {}
        self.home={i:{k:v.clone() if torch.is_tensor(v) else v for k,v in w.items()} for i,w in self.sender.items()}
        self.state=None
        self.routes=[]
        self.dispatch_bytes=0
        self.return_bytes=0
        self.messages=0
        self.slots=0
        self.mismatch=0.

    def apply(self,block,x,ids,g,layer):
        """Drop in for moe_infer. The model still computes the gate and the native shared branch."""
        n,d=x.shape
        E=len(block.experts)
        assert self.name.startswith('fp8_') and E%8==0 and g.dtype==torch.float32
        cpu_ids, gates, h = ids.cpu(), g.cpu(), x.cpu()
        self.routes.append(cpu_ids)
        row=torch.arange(n)
        owners=cpu_ids//(E//8)
        keys,inv=(row[:,None]*8+owners).flatten().unique(sorted=True,return_inverse=True)
        remote=(keys%8!=keys//8%8)
        sel=keys[remote]
        rows,peers=sel//8,sel%8
        owned=owners[rows]==peers[:,None]
        counts=owned.sum(1)
        decoded=h.clone()
        sp=torch.zeros((len(sel),d))
        hp=torch.zeros_like(sp)
        # Inputs with the same slot count have the same physical record stride.
        for k in counts.unique().tolist():
            ix=torch.where(counts==k)[0]
            t,s=rows[ix],peers[ix]
            ids_at_home=cpu_ids[t][owned[ix]].view(-1,k)
            g_at_home=gates[t][owned[ix]].view(-1,k)
            rx,ei,gw,size=transfer(h[t],ids_at_home,g_at_home,t,s,layer)
            self.dispatch_bytes+=size
            self.messages+=len(t)
            self.slots+=len(t)*k
            mirror=reconstruct(*fp8(h[t]))
            assert torch.equal(rx,mirror)
            decoded[t]=rx
            if self.prediction:
                # Both endpoints consume only their own copy of this sender's fields.
                sp[ix]=grouped(rx,ei,gw,self.sender[layer],torch.arange(len(t)),s)
                hp[ix]=grouped(mirror,ids_at_home,g_at_home,self.home[layer],torch.arange(len(t)),s)
        if self.prediction and len(sel):
            self.mismatch=max(self.mismatch,float((sp-hp).abs().max()))
            assert torch.equal(sp,hp)
        # One native expert evaluation per selected slot. Local slots see original h.
        order=cpu_ids.flatten().argsort()
        flatrow=order//cpu_ids.shape[1]
        ofs=(owners!=row[:,None]%8).flatten()[order]
        source=torch.where(ofs[:,None],decoded[flatrow],h[flatrow]).to(x.device)
        bins=cpu_ids.flatten().bincount(minlength=E).tolist()
        answers=[block.experts[e](part) for e,part in enumerate(source.split(bins)) if len(part)]
        raw=x.new_empty((len(order),d))
        raw[order.to(x.device)]=torch.cat(answers)
        real=raw.float().cpu()*gates.flatten()[:,None]
        y=torch.zeros(len(keys),d).index_add_(0,inv,real).bfloat16().float()
        observed=y[remote]
        if len(sel):
            if self.feedback and self.state is None:self.state=Store('q8',n,8,d)
            u=observed-sp
            if self.feedback:u=u+.75*self.state.get(sel)
            if self.bits:
                packet=encode4(u,self.codec,rows,peers,layer)
                q=decode4(packet,self.codec,d,layer)
                self.return_bytes+=packet.nbytes
            else:
                zero=cpu_ids[rows,:0]
                q,_,_,size=transfer(u.bfloat16(),zero,gates[rows,:0],rows,peers,layer,True)
                q=q.float()
                self.return_bytes+=size
            if self.feedback:self.state.put(sel,u-q)
            y[remote]=q+hp
        return torch.zeros(n,d).index_add_(0,keys//8,y).bfloat16().to(x.device)
