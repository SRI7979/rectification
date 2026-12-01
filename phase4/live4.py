"""Per-forward local states. Frozen model grouping, live downstream layers and physical packets."""
from time import perf_counter
from unittest.mock import patch
import torch
from environment4 import RESULT,CACHE4,read,runner
from common import Store
from communication import expert_forward
import layers
from attribution import CappedLedger
from wire4 import parts4,encode4,decode4

class State4:
    def __init__(self,arm,mask):
        self.arm=arm;self.mask=mask;self.ranks=arm.ranks
        self.mode="native" if arm.method=="native" else "phase4"
        self.ids=[];self.layers=[];self.stores=[]
        self.last=None;self.capstore=None;self.state_bytes=0;self.store_seconds=0.
        self.h=self.gates=None

    def record(self,w,ids):
        self.ids.append(ids.to(torch.uint8))
        if self.arm.prediction:self.gates=w

    def combine(self,values,ids,nexperts):
        a=self.arm;nt,_,h=values.shape;b,length=self.mask.shape;layer=len(self.ids)-1
        tok=torch.where(self.mask.flatten())[0];home=tok%a.ranks
        if nexperts%a.ranks:raise ValueError("invalid contiguous expert placement")
        owners=ids[tok].long()//(nexperts//a.ranks)
        active,inv=(tok[:,None]*a.ranks+owners).flatten().unique(sorted=True,return_inverse=True)
        groups=torch.zeros(len(active),h).index_add_(0,inv,values[tok].flatten(0,1).float()).bfloat16().float()
        rows=active//a.ranks;loc=torch.where(active%a.ranks!=rows%a.ranks)[0]
        keys=active[loc];window=rows[loc]//length
        def bins(index,weights=None):
            return torch.bincount(index,weights=weights.double() if weights is not None else None,minlength=b)
        if self.last is None:
            self.last=torch.full((nt*a.ranks,),-1,dtype=torch.int16)
            self.energy=torch.zeros(b,dtype=torch.float64)
            if a.cap:self.capstore=CappedLedger(a.cap,h)
            elif a.method in ("rect","echo","single"):
                self.stores=[Store(a.storage,nt,a.ranks,h) for _ in range(2 if a.method=="echo" else 1)]
        prev=self.last[keys];self.last[keys]=layer;count=bins(window)
        slots=bins(tok//length,(owners!=home[:,None]).sum(1))
        payload,params,header=parts4(a,h)
        m=dict(remote=count,local=bins(rows[active%a.ranks==rows%a.ranks]//length),payload=count*payload,
               scales=count*params,header=count*header,revisits=bins(window,prev>=0),delay_sum=bins(window,(layer-prev)*(prev>=0)),
               base_dispatch=count*(2*h+16)+slots*3)
        for key in ("encoded_bytes","corrected_sends","eligible_sse","correction_sse","expired_sse","expired_rows",
                    "written_sse","direct_sse","source_sse","state_traffic","encoder_s","decoder_s","prediction_s",
                    "extra_dispatch","prediction_sse","endpoint_disagreement_sse","bookkeeping_bytes","repack_lower_bytes"):
            m[key]=torch.zeros(b,dtype=torch.float64)
        cap_old=hit=cap_new=None
        if self.capstore:
            t=perf_counter();before=len(self.capstore.keys)
            cap_old,hit,removed,energy=self.capstore.begin(layer,keys)
            kept=len(self.capstore.keys);self.store_seconds+=perf_counter()-t
            cap_new=torch.empty_like(cap_old)
            m["expired_sse"]=bins(removed//a.ranks//length,energy);m["expired_rows"]=bins(removed//a.ranks//length)
            # Conservative logical movement of payload for retained rows recopied by begin and commit.
            rowbytes=h+2*(h//64)
            m["repack_lower_bytes"]+=count.double()/max(len(keys),1)*(4*kept*rowbytes)
        predictions=None
        if a.prediction:
            from prediction_api import endpoints
            t=perf_counter()
            predictions=endpoints(a.prediction,layer,self.h,self.gates,ids,keys,a.ranks,nexperts)
            seconds=perf_counter()-t
            m["prediction_s"]+=count.double()*seconds/max(len(keys),1)
            # Both ends derive their estimate from the agreed shared BF16 dispatch package.
            self.h=self.gates=None
        for j in range(0,len(keys),128):
            sl=slice(j,j+128);k=keys[sl];w=window[sl];where=loc[sl];y=groups[where]
            e=y;rp=0
            if predictions is not None:
                sp,rp=predictions[0][sl],predictions[1][sl]
                e=y-sp
                m["prediction_sse"]+=bins(w,e.square().sum(1))
                m["endpoint_disagreement_sse"]+=bins(w,(sp-rp).square().sum(1))
            t=perf_counter()
            hist=([cap_old[sl]] if self.capstore else [s.get(k) for s in self.stores])
            if hist:
                old=.35*hist[0]+.65*hist[1] if len(hist)==2 else hist[0]
                u=e+a.gain*old;self.store_seconds+=perf_counter()-t
                valid=hit[sl] if self.capstore else prev[sl]>=0
                m["corrected_sends"]+=bins(w,valid)
                m["eligible_sse"]+=bins(w,old.square().sum(1))
                m["correction_sse"]+=bins(w,(a.gain*old).square().sum(1))
            else:u=e
            t=perf_counter();packet=encode4(u,a,rows[where],k%a.ranks,layer)
            enc=perf_counter()-t;t=perf_counter();decoded=decode4(packet,a,h,layer);dec=perf_counter()-t
            q=rp+decoded if predictions is not None else decoded
            groups[where]=q;c=bins(w).double()
            m["encoder_s"]+=c*enc/len(k);m["decoder_s"]+=c*dec/len(k)
            m["encoded_bytes"]+=c*(packet.nbytes//len(k))
            if hist:
                t=perf_counter();r=u-decoded
                rowbytes={"q8":h+2*(h//64),"bf16":2*h,"fp32":4*h}[a.storage]
                if self.capstore:
                    cap_new[sl]=r
                    m["state_traffic"]+=(bins(w,hit[sl])+c)*rowbytes
                else:
                    new=[]
                    for i,s in enumerate(self.stores):
                        beta=(.7,.3)[i] if a.method=="echo" else a.beta
                        new.append(s.put(k,beta*hist[i]+(1-beta)*r if beta else r))
                    stored=.35*new[0]+.65*new[1] if len(new)==2 else new[0]
                    m["written_sse"]+=bins(w,stored.double().square().sum(1))
                    m["state_traffic"]+=c*(2*rowbytes*len(hist))
                self.store_seconds+=perf_counter()-t
            m["direct_sse"]+=bins(w,(q-y).square().sum(1));m["source_sse"]+=bins(w,y.square().sum(1))
        if self.capstore:
            t=perf_counter();stored=self.capstore.commit(keys,cap_new)
            self.store_seconds+=perf_counter()-t
            m["written_sse"]+=bins(window,stored.double().square().sum(1))
            self.state_bytes=self.capstore.peak_bytes
            m["bookkeeping_bytes"]+=bins(self.capstore.keys.long()//a.ranks//length)*5
            m["packing_scratch_peak_bytes"]=torch.full((b,),float(self.capstore.peak_transient_bytes))
        else:
            self.state_bytes=sum(s.nbytes for s in self.stores)
            m["packing_scratch_peak_bytes"]=torch.zeros(b)
        self.energy+=m["written_sse"]-m["eligible_sse"]-m["expired_sse"]
        m["outstanding_sse"]=self.energy.clone()
        assert torch.equal(m["encoded_bytes"],count*(payload+params+header))
        self.layers.append(m)
        return torch.zeros(nt,h).index_add_(0,rows,groups).bfloat16()

def forward4(block,h,state):
    if state.arm.prediction:state.h=h.flatten(0,1)
    return expert_forward(block,h,state)

def run(model,items,arms,dest):
    with patch.object(layers,"expert_forward",forward4):
        return layers.evaluate(model,items,list(dict.fromkeys(arms)),dest,State4)
