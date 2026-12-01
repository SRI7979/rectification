"""Live gating, grouped returns and fresh sender-local state for each model call."""
from time import perf_counter
from unittest.mock import patch
import torch
from common import runner, Store
from codec import parts,packet,decode

class State:
    def __init__(self,arm,mask):
        self.arm=arm
        self.mask=mask
        self.mode="native" if arm.method=="native" else "phase3"
        self.ranks=arm.ranks
        self.ids=[];self.layers=[];self.stores=[]
        self.store_seconds=0.;self.state_bytes=0
        self.encode_seconds=self.decode_seconds=0.
        self.energy=self.last=None

    def record(self,weights,ids):
        self.ids.append(ids.to(torch.uint8))

    def combine(self,values,ids,nexperts):
        a=self.arm; nt,_,h=values.shape; batch,length=self.mask.shape
        token=torch.where(self.mask.flatten())[0]; layer=len(self.ids)-1
        send=ids[token].long()
        send=send//(nexperts//a.ranks) if a.placement=="block" else send%a.ranks
        keys=token[:,None]*a.ranks+send
        active,inv=keys.flatten().unique(sorted=True,return_inverse=True)
        groups=torch.zeros(len(active),h)
        groups.index_add_(0,inv,values[token].flatten(0,1).float())
        groups=groups.bfloat16().float()
        rows=active//a.ranks
        loc=torch.where(active%a.ranks!=rows%a.ranks)[0]
        pairs=active[loc]
        window=rows[loc]//length
        def bins(idx,w=None):
            return torch.bincount(idx,weights=None if w is None else w.double(),minlength=batch)
        if self.last is None:
            self.last=torch.full((nt*a.ranks,),-1,dtype=torch.int16)
            self.energy=torch.zeros(batch,dtype=torch.float64)
            if a.method in ("rect","echo"):
                self.stores=[Store(a.storage,nt,a.ranks,h) for _ in range(2 if a.method=="echo" else 1)]
        count=bins(window); prev=self.last[pairs]; self.last[pairs]=layer
        pbytes,sbytes,hbytes=parts(a,h)
        layer_metrics=dict(remote=count,payload=count*pbytes,scales=count*sbytes,header=count*hbytes,
                           local=bins(rows[active%a.ranks==rows%a.ranks]//length),
                           revisits=bins(window,prev>=0),delay_sum=bins(window,(layer-prev)*(prev>=0)))
        for key in ("direct_sse","source_sse","correction_sse","encoded_bytes","state_traffic",
                    "encoder_s","decoder_s"):
            layer_metrics[key]=torch.zeros(batch,dtype=torch.float64)
        # Bound the transient codec workspace independently of sequence length.
        for start in range(0,len(pairs),128):
            ix=slice(start,start+128); k=pairs[ix]; w=window[ix]; tg=loc[ix]
            y=groups[tg]; u=y
            t=perf_counter()
            hist=[s.get(k) for s in self.stores]
            if hist:
                corr=.35*hist[0]+.65*hist[1] if len(hist)==2 else hist[0]
                u=y+a.gain*corr
                self.store_seconds+=perf_counter()-t
            t=perf_counter()
            wire=packet(u,a,rows[tg],k%a.ranks,layer)
            et=perf_counter()-t
            t=perf_counter();q=decode(wire,a,h);dt=perf_counter()-t
            # Sender can reproduce the deterministic decoder; simulation shares q.
            groups[tg]=q
            c=bins(w)
            layer_metrics["encoder_s"]+=et*c/len(k);layer_metrics["decoder_s"]+=dt*c/len(k)
            layer_metrics["encoded_bytes"]+=c*(wire.nbytes//len(k))
            if hist:
                t=perf_counter();r=u-q
                new=[]
                for i,s in enumerate(self.stores):
                    beta=(.7,.3)[i] if a.method=="echo" else 0.
                    new.append(s.put(k,beta*hist[i]+(1-beta)*r if beta else r))
                now=.35*new[0]+.65*new[1] if a.method=="echo" else new[0]
                self.store_seconds+=perf_counter()-t
                layer_metrics["correction_sse"]+=bins(w,(corr*a.gain).square().sum(1))
                self.energy+=bins(w,now.square().sum(1)-corr.square().sum(1))
                rowbytes={"fp32":4*h,"bf16":2*h,"q8":h+2*h//64}[a.storage]
                layer_metrics["state_traffic"]+=c*(2*rowbytes*len(hist))
            layer_metrics["direct_sse"]+=bins(w,(q-y).square().sum(1))
            layer_metrics["source_sse"]+=bins(w,y.square().sum(1))
        assert torch.equal(layer_metrics["encoded_bytes"],count*(pbytes+sbytes+hbytes))
        layer_metrics["outstanding_sse"]=self.energy.clone()
        self.layers.append(layer_metrics)
        self.state_bytes=sum(s.nbytes for s in self.stores)
        return torch.zeros(nt,h).index_add_(0,rows,groups).bfloat16()

def run_batch(model,items,arms,dest):
    from layers import evaluate
    from test_layers import check
    from common import OUT
    if not (OUT/"layer_parity.json").exists():check(model)
    evaluate(model,items,arms,dest,State)
