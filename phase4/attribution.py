"""Bounded eligible-state ledger and packet-only conditional-mean decoder."""
from functools import lru_cache
from pathlib import Path
import sys
import torch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"phase3"))
from codec import parts, scale_decode, unpacked, fromraw

def quantize_state(value):
    groups=value.reshape(len(value),value.shape[-1]//64,64)
    scales=(groups.abs().amax(-1)/127).half()
    safe=scales.float().masked_fill(scales==0,1.).unsqueeze(-1)
    return (groups/safe).round().clamp(-127,127).to(torch.int8).reshape_as(value),scales

def decode_state(codes,scales):
    return (codes.reshape(len(codes),scales.shape[1],64).float()*scales.float().unsqueeze(-1)).reshape_as(codes)

class CappedLedger:
    """At the start of layer l, a write at l-d is eligible iff 1 <= d <= cap.

    begin consumes each hit exactly once. It evicts every other row whose last
    eligible layer is now over. commit installs this layer's writes. Sorted keys
    and a single uint8 write layer per row are the persistent lookup metadata.
    Allocations backing evicted rows are dropped. No token×rank table is retained.
    """
    def __init__(self,cap,width):
        if cap is not None and cap<1:raise ValueError("cap must be positive or None")
        if width%64:raise ValueError("state group size is 64")
        self.cap,self.width=cap,width
        self.keys=torch.empty(0,dtype=torch.int32)
        self.age=torch.empty(0,dtype=torch.uint8)
        self.codes=torch.empty(0,width,dtype=torch.int8)
        self.scales=torch.empty(0,width//64,dtype=torch.float16)
        self.peak_bytes=0
        self.peak_transient_bytes=0
        self.peak_metadata_bytes=0
        self.layer=-1
        self._open=False
    @property
    def nbytes(self):
        return self.keys.nbytes+self.age.nbytes+self.codes.nbytes+self.scales.nbytes
    @property
    def metadata_bytes(self):return self.keys.nbytes+self.age.nbytes
    def begin(self,layer,pairs):
        if self._open or layer!=self.layer+1 or not 0<=layer<256:raise ValueError("invalid layer order")
        self.layer=layer;self._open=True
        pairs=pairs.to(torch.int32)
        if torch.any(pairs[1:]<=pairs[:-1]):raise ValueError("keys must be unique and sorted")
        old=torch.zeros(len(pairs),self.width)
        hit=torch.zeros(len(pairs),dtype=torch.bool)
        consumed=torch.zeros(len(self.keys),dtype=torch.bool)
        if len(pairs) and len(self.keys):
            ix=torch.searchsorted(self.keys,pairs).clamp_max(len(self.keys)-1)
            hit=self.keys[ix]==pairs
            if self.cap is not None:
                hit&=(layer-self.age[ix].int())<=self.cap
            read=ix[hit];consumed[read]=True
            old[hit]=decode_state(self.codes[read],self.scales[read])
        expired=~consumed
        if self.cap is None:expired.zero_()
        else:expired&=(layer-self.age.int())>=self.cap
        discarded=self.keys[expired].long()
        energy=decode_state(self.codes[expired],self.scales[expired]).double().square().sum(1)
        keep=~(expired|consumed)
        old_size=self.nbytes
        self.keys,self.age,self.codes,self.scales=(x[keep] for x in (self.keys,self.age,self.codes,self.scales))
        # Total simultaneous state-table tensor bytes around compaction; excludes
        # generic floating-point codec workspace and diagnostic energy reductions.
        self.peak_transient_bytes=max(self.peak_transient_bytes,old_size+self.nbytes)
        return old,hit,discarded,energy
    def commit(self,pairs,residual):
        if not self._open or len(pairs)!=len(residual):raise ValueError("begin/commit mismatch")
        self._open=False
        codes,scales=quantize_state(residual)
        stored=decode_state(codes,scales)
        n=len(pairs)+len(self.keys)
        keys,order=torch.cat([self.keys,pairs.int()]).sort()
        if torch.any(keys[1:]==keys[:-1]):raise ValueError("duplicate write")
        pos=torch.empty_like(order);pos[order]=torch.arange(n)
        out_codes=torch.empty(n,self.width,dtype=torch.int8)
        out_scales=torch.empty(n,self.width//64,dtype=torch.float16)
        age=torch.full((n,),self.layer,dtype=torch.uint8)
        split=len(self.keys)
        old,new=pos[:split],pos[split:]
        age[old]=self.age
        out_codes[old]=self.codes;out_scales[old]=self.scales
        out_codes[new]=codes;out_scales[new]=scales
        self.peak_transient_bytes=max(self.peak_transient_bytes,self.nbytes+keys.nbytes+age.nbytes+
                                      out_codes.nbytes+out_scales.nbytes+codes.nbytes+scales.nbytes+
                                      pos.nbytes+order.nbytes)
        self.keys,self.age,self.codes,self.scales=keys,age,out_codes,out_scales
        self.peak_bytes=max(self.peak_bytes,self.nbytes)
        self.peak_metadata_bytes=max(self.peak_metadata_bytes,self.metadata_bytes)
        return stored
    def terminal_energy(self):
        return decode_state(self.codes,self.scales).double().square().sum().item()

@lru_cache(4)
def load_table(path=None,skew=False):
    obj=torch.load(path or HERE/"attribution_results/decoder.pt",weights_only=True)
    return obj["conditional_offset"]["fitted"] if skew else obj["coefficients"]

def conditional_decode(buf,arm,width,layer,table=None):
    """Fit-time tables and packet are sufficient; both endpoints can mirror this."""
    if arm.codec!="offset" or arm.rot or arm.bits!=2 or arm.group!=32 or arm.param!="f16":
        raise ValueError("table belongs to the unrotated 2-bit fitted codec with groups of 32")
    code_bytes,_,_=parts(arm,width)
    ids=torch.from_numpy(unpacked(buf[:,16:16+code_bytes],2)).long().reshape(len(buf),-1,32)
    scales=scale_decode(buf[:,16+code_bytes:],arm.param,width//32)
    meta=buf[:,16+code_bytes:]
    intercept=fromraw(meta[:,2*(width//32):],torch.float16).unsqueeze(-1)
    coef=load_table(skew=(getattr(arm,"mean",False)==2)) if table is None else table
    if not 0<=layer<len(coef):raise ValueError("table does not cover this layer")
    if coef.shape[1]==16:
        skew=torch.bucketize((intercept/scales.clamp_min(1e-30)).contiguous(),torch.tensor([-2.5,-1.5,-.5]))
        index=ids+4*skew
    elif coef.shape[1]==4:index=ids
    else:raise ValueError("unknown conditional table")
    base=ids.float()*scales+intercept
    return (base+scales*coef[layer].float()[index]).flatten(1)
