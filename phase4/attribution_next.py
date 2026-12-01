"""A one-layer specialization that transfers ownership of a single sorted write table."""
import torch
from attribution import CappedLedger,quantize_state,decode_state
from attribution_bias import H,OUT,ARMS,groups
from codec import packet,decode
from common import save
from efficiency import bench

class NextLayerLedger:
    """State contains exactly the previous layer's writes. begin releases that table."""
    def __init__(self,width):
        self.width=width;self.layer=-1;self.closed=True;self.clear()
        self.peak_bytes=0
    def clear(self):
        self.keys=torch.empty(0,dtype=torch.int32)
        self.codes=torch.empty(0,self.width,dtype=torch.int8)
        self.scale=torch.empty(0,self.width//64,dtype=torch.float16)
    @property
    def nbytes(self):return self.keys.nbytes+self.codes.nbytes+self.scale.nbytes
    def begin(self,layer,keys,diagnostic=True):
        if not self.closed or layer!=self.layer+1:raise ValueError("invalid layer sequence")
        self.layer=layer;self.closed=False
        keys=keys.int()
        if torch.any(keys[1:]<=keys[:-1]):raise ValueError("keys must be in strictly increasing order")
        hit=torch.zeros(len(keys),dtype=torch.bool)
        old=torch.zeros(len(keys),self.width)
        drop=torch.ones(len(self.keys),dtype=torch.bool)
        if len(self.keys):
            i=torch.searchsorted(self.keys,keys).clamp_max(len(self.keys)-1)
            hit=self.keys[i]==keys
            used=i[hit];drop[used]=False
            old[hit]=decode_state(self.codes[used],self.scale[used])
        gone=self.keys[drop].long()
        expired=decode_state(self.codes[drop],self.scale[drop]).double().square().sum(1) if diagnostic else None
        self.clear()
        return old,hit,gone,expired
    def commit(self,keys,r):
        if self.closed or len(keys)!=len(r):raise ValueError("invalid write")
        self.closed=True
        self.keys=keys.to(dtype=torch.int32,copy=True)
        self.codes,self.scale=quantize_state(r)
        self.peak_bytes=max(self.peak_bytes,self.nbytes)
        return decode_state(self.codes,self.scale)

@torch.inference_mode()
def test():
    torch.set_num_threads(1)
    reference=CappedLedger(1,H);fast=NextLayerLedger(H);lprev=None
    count=expired=hits=0;layers=[];arm=ARMS["fitted"]
    for _,layer,y,rows,sender,*_ in groups("dev"):
        if layer==0:reference=CappedLedger(1,H);fast=NextLayerLedger(H)
        keys=rows*8+sender
        f=fast.begin(layer,keys);g=reference.begin(layer,keys)
        assert all(torch.equal(x,v) for x,v in zip(f,g))
        u=y+.75*f[0]
        q=decode(packet(u,arm,rows,sender,layer),arm,H)
        residual=u-q
        assert torch.equal(fast.commit(keys,residual),reference.commit(keys,residual))
        count+=len(keys);expired+=len(f[2]);hits+=int(f[1].sum())
        layers.append(dict(layer=layer,rows=len(keys),live_bytes=fast.nbytes,reference_live=reference.nbytes))
        if layer==8:
            sample0=lprev;sample1=(keys,residual)
        lprev=(keys,residual)
    def step(kind,n):
        # Alternate visits between two neighboring real layers to preserve overlap.
        a,b=sample0,sample1
        if n:
            a=(a[0][:n],a[1][:n]);b=(b[0][:n],b[1][:n])
        store=kind();store.begin(0,a[0]);store.commit(*a)
        lay=0
        def one():
            nonlocal lay
            k,r=(b,a)[lay%2];lay+=1
            store.begin(lay,k)
            return store.commit(k,r)
        return one
    fast_make=lambda:NextLayerLedger(H)
    slow_make=lambda:CappedLedger(1,H)
    measurements=[]
    for n in (1,96):
        measurements.append(dict(messages=n,bench=bench({k:step(kind,n) for k,kind in (
            ("general",slow_make),("next_only",fast_make))},17)))
    save(OUT/"next_layer.json",dict(layers=layers,messages=count,hits=hits,explicitly_evicted=expired,
        all_keys_states_energies_exact=True,peak_persistent_bytes=max(x["live_bytes"] for x in layers),
        full_table_payload_copies_on_commit=0,metadata_bytes_per_entry=4,measurements=measurements))

if __name__=="__main__":test()
