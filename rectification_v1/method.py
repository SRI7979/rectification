"""Sender-local codecs and residual stores for the Rectification v1 study."""
from dataclasses import dataclass, replace
from time import perf_counter
import struct

import torch

HEADER = struct.Struct("<IHHBBBBHH")  # token, sender, home, layer, bits, log2(group), scale bytes, H, flags


@dataclass(frozen=True)
class Arm:
    method: str
    bits: int = 0
    group: int = 32
    gain: float = 0
    storage: str = "none"
    codec: str = "sym"
    scale_bytes: int = 2
    ranks: int = 8
    depth: int = 16

    @property
    def key(self):
        return "-".join(map(str,(self.method,self.bits,self.group,f"{self.gain:g}",self.storage,
                                  self.codec,self.scale_bytes,self.ranks,self.depth)))

    def plain(self):
        return replace(self,method="plain",gain=0,storage="none")


def width_bytes(bits, group, codec, scale_bytes, width=2048):
    assert width % group == 0 and width * bits % 8 == 0
    payload = width*bits//8 if bits else width*2
    metadata = width//group*scale_bytes*(2 if codec=="affine" else 1) if bits else 0
    return payload, metadata, HEADER.size


def rounded_scale(v,nbytes):
    if nbytes==2:
        v=v.half().float()
    return v.masked_fill(v==0,1.)


def encode(x,b,g,codec,sbytes):
    a=x.reshape(len(x),-1,g)
    if b==1:
        scale=a.abs().mean(-1,keepdim=True)
        if sbytes==2:scale=scale.half().float()
        return torch.where(a>=0,scale,-scale).reshape_as(x)
    if codec=="affine":
        lo=a.amin(-1,keepdim=True); hi=a.amax(-1,keepdim=True)
        limit=2**b-1
        scale=rounded_scale((hi-lo)/limit,sbytes)
        z=-lo/scale
        # Both FP16 parameters are transmitted. Preserve the minimum anchor
        # in one-sided groups; make zero representable in mixed-sign groups.
        z=torch.where((lo<0)&(hi>0),z.round(),z)
        z=z.half().float() if sbytes==2 else z
        return (((a/scale+z).round().clamp_(0,limit)-z)*scale).reshape_as(x)
    limit=2**(b-1)-1
    scale=rounded_scale(a.abs().amax(-1,keepdim=True)/limit,sbytes)
    return ((a/scale).round().clamp_(-limit,limit)*scale).reshape_as(x)


class Store:
    def __init__(self,kind,tokens,ranks,width):
        self.kind,self.ranks,self.width=kind,ranks,width
        self.keys=self.scales=None
        if kind=="sparse":
            self.keys=torch.empty(0,dtype=torch.int32)
            self.data=torch.empty(0,width,dtype=torch.bfloat16)
        else:
            n=tokens*(ranks if kind=="fp32" else ranks-1)
            dtype={"fp32":torch.float32,"bf16":torch.bfloat16,"q8":torch.int8}[kind]
            self.data=torch.zeros(n,width,dtype=dtype)
            if kind=="q8":self.scales=torch.zeros(n,width//64,dtype=torch.float16)

    def positions(self,keys):
        if self.kind=="fp32":return keys
        rows,send=keys//self.ranks,keys%self.ranks
        return rows*(self.ranks-1)+send-(send>rows%self.ranks).long()

    def get(self,keys):
        if self.kind=="sparse":
            result=torch.zeros(len(keys),self.width)
            if len(self.keys):
                loc=torch.searchsorted(self.keys,keys.int()).clamp_max(len(self.keys)-1)
                hit=self.keys[loc]==keys
                result[hit]=self.data[loc[hit]].float()
            return result
        i=self.positions(keys)
        data=self.data[i].float()
        if self.scales is not None:
            data=(data.reshape(len(keys),-1,64)*self.scales[i].float().unsqueeze(-1)).flatten(1)
        return data

    def put(self,keys,value):
        if self.kind=="sparse":
            merged=torch.unique(torch.cat([self.keys,keys.int()]),sorted=True)
            data=torch.empty(len(merged),self.width,dtype=torch.bfloat16)
            data[torch.searchsorted(merged,self.keys)]=self.data
            data[torch.searchsorted(merged,keys.int())]=value.bfloat16()
            self.keys,self.data=merged,data
            return value.bfloat16().float()
        pos=self.positions(keys)
        if self.kind=="q8":
            v=value.reshape(len(keys),-1,64)
            s=(v.abs().amax(-1)/127).half()
            safe=s.float().masked_fill(s==0,1).unsqueeze(-1)
            codes=(v/safe).round().clamp_(-127,127).to(torch.int8)
            self.scales[pos]=s;self.data[pos]=codes.flatten(1)
            return (codes.float()*s.float().unsqueeze(-1)).flatten(1)
        stored=value.to(self.data.dtype)
        self.data[pos]=stored
        return stored.float()

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (self.data,self.keys,self.scales) if t is not None)


class State:
    def __init__(self,arm,mask):
        self.arm=arm
        self.mode="native" if arm.method=="native" else "study"
        self.ranks=arm.ranks
        self.mask=mask
        self.ids=[];self.layers=[];self.stores=[]
        self.seen=None
        self.store_seconds=0.
        self.state_bytes=0

    def record(self,w,ids):
        self.ids.append(ids.to(torch.uint8))

    def combine(self,values,ids,nexperts):
        arm=self.arm
        nt,_,h=values.shape
        batch,length=self.mask.shape
        layer=len(self.ids)-1
        if self.seen is None:
            self.seen=torch.zeros(nt*self.ranks,dtype=torch.bool)
            self.energy=torch.zeros(batch,dtype=torch.float64)
            if arm.method in ("rect","echo"):
                self.stores=[Store(arm.storage,nt,self.ranks,h) for _ in range(2 if arm.method=="echo" else 1)]
        token=torch.where(self.mask.flatten())[0]
        keys=token[:,None]*self.ranks+ids[token].long()//(nexperts//self.ranks)
        active,inv=keys.flatten().unique(sorted=True,return_inverse=True)
        groups=torch.zeros(len(active),h)
        groups.index_add_(0,inv,values[token].flatten(0,1).float())
        groups=groups.bfloat16().float()
        rows=active//self.ranks
        remote=active%self.ranks!=rows%self.ranks
        pairs=active[remote];window=rows[remote]//length
        def bins(v):
            return torch.bincount(window,weights=v.double(),minlength=batch)
        count=torch.bincount(window,minlength=batch)
        revisit=bins(self.seen[pairs]);self.seen[pairs]=True
        local=torch.bincount(rows[~remote]//length,minlength=batch)
        bits=arm.bits if layer<arm.depth else 0
        zeros=torch.zeros(batch,dtype=torch.float64)
        err=cor=target_energy=zeros
        if bits and len(pairs):
            y=groups[remote]
            t=perf_counter()
            old=[s.get(pairs) for s in self.stores]
            correction=(.35*old[0]+.65*old[1] if arm.method=="echo" else old[0]) if old else None
            u=y+arm.gain*correction if old else y
            self.store_seconds+=perf_counter()-t if old else 0
            q=encode(u,bits,arm.group,arm.codec,arm.scale_bytes)
            residual=u-q
            if old:
                t=perf_counter()
                new=[]
                for i,store in enumerate(self.stores):
                    beta=(.7,.3)[i] if arm.method=="echo" else 0.
                    z=beta*old[i]+(1-beta)*residual if beta else residual
                    new.append(store.put(pairs,z))
                self.store_seconds+=perf_counter()-t
                now=.35*new[0]+.65*new[1] if arm.method=="echo" else new[0]
                self.energy+=bins(now.square().sum(1)-correction.square().sum(1))
                cor=bins((correction*arm.gain).square().sum(1))
            err=bins((q-y).square().sum(1));target_energy=bins(y.square().sum(1))
            groups[remote]=q
        self.state_bytes=sum(s.nbytes for s in self.stores)
        components=width_bytes(bits,arm.group,arm.codec,arm.scale_bytes,h)
        self.layers.append(dict(remote=count, local=local, revisits=revisit, direct_sse=err,
                                source_sse=target_energy, correction_sse=cor,
                                outstanding_sse=self.energy.clone(), payload=count*components[0],
                                scales=count*components[1], header=count*components[2]))
        return torch.zeros(nt,h).index_add_(0,rows,groups).bfloat16()
