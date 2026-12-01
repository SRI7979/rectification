"""Concrete little-endian wire format for sender-local expert returns."""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import numpy as np
import torch
from common import HEADER, OUT, read

# A job installs the same codec manifest on each rank before inference.
HEAD = np.dtype([("token","<u4"),("sender","<u2"),("home","<u2"),("layer","u1"),
                 ("bits","u1"),("log_group","u1"),("scale_bytes","u1"),("width","<u2"),("flags","<u2")])
assert HEAD.itemsize == HEADER.size == 16
@dataclass(frozen=True)
class Arm:
    method: str = "plain"
    bits: int = 2
    group: int = 32
    codec: str = "lloyd"
    rot: int = 0            # positive signed, negative fixed, 0 identity
    param: str = "f16"
    fit: str = "rms"
    gain: float = 0.
    storage: str = "none"
    ranks: int = 8
    placement: str = "block"
    spatial: bool = False

    @property
    def key(self):
        return "_".join(str(v) for v in vars(self).values())
    def plain(self):
        return replace(self,method="plain",gain=0.,storage="none",spatial=False)

def parts(a,h=2048):
    if not a.bits:
        return h*2,0,HEAD.itemsize
    g=h//a.group
    metadata={"f16":2*g,"pow2":g,"e5m2":g,"hier":2+g}[a.param]
    if a.codec in ("affine","offset"): metadata+=2*g
    if a.codec=="affine_u8": metadata+=g
    return h*a.bits//8,metadata,HEAD.itemsize

@lru_cache(None)
def basis(n):
    h=torch.ones(1,1)
    while len(h)<n:
        h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)])
    return h / math.sqrt(n)

@lru_cache(None)
def signs(width):
    rng=np.random.Generator(np.random.PCG64(31009))
    return torch.from_numpy((2*rng.integers(0,2,width,dtype=np.int32)-1).astype("float32"))

def rotate(x,rot,inv=False):
    if not rot:return x
    if rot>0 and not inv:x=x*signs(x.shape[-1])
    n=abs(rot)
    out=(x.reshape(-1,n) @ basis(n)).reshape_as(x)
    return out*signs(x.shape[-1]) if rot>0 and inv else out

def packed(codes,b):
    n,h=codes.shape
    if b in (2,4):
        cols=8//b
        x=codes.reshape(n,-1,cols)
        out=x[:,:,0].copy()
        for k in range(1,cols):out|=x[:,:,k]<<(b*k)
        return out
    shifts=np.arange(b,dtype=np.uint8)
    return np.packbits(((codes[:,:,None]>>shifts)&1).reshape(n,-1),axis=1,bitorder="little")

def unpacked(data,b):
    n=len(data); mask=(1<<b)-1
    if b in (2,4):
        cols=8//b; x=np.empty((n,data.shape[1],cols),np.uint8)
        for k in range(cols):x[:,:,k]=(data>>(k*b))&mask
        return x.reshape(n,-1)
    bits=np.unpackbits(data,axis=1,bitorder="little").reshape(n,-1,b)
    return (bits*(1<<np.arange(b,dtype=np.uint8))).sum(2,dtype=np.uint8)

def raw(x):
    return x.contiguous().view(torch.uint8).numpy().reshape(len(x),-1)

def fromraw(a,dtype):
    return torch.from_numpy(a.copy()).view(dtype).float()

def scale_encode(s,fmt):
    n=len(s)
    if fmt=="f16": return raw(s.half())
    if fmt=="e5m2":return raw(s.to(torch.float8_e5m2))
    if fmt=="pow2":
        exp=(s.clamp_min(2.**-126).log2().round().clamp(-126,127)+127).byte()
        return exp.masked_fill(s==0,0).numpy().reshape(n,-1)
    peak=s.reshape(n,-1).amax(1,keepdim=True).half()
    ratio=s.reshape(n,-1)/peak.float().clamp_min(2.**-24)
    return np.concatenate((raw(peak),raw((ratio*255).round().clamp(0,255).byte())),1)

def scale_decode(blob,fmt,g):
    if fmt=="f16":v=fromraw(blob[:,:2*g],torch.float16)
    elif fmt=="e5m2":v=fromraw(blob[:,:g],torch.float8_e5m2)
    elif fmt=="pow2":
        e=torch.from_numpy(blob[:,:g].copy()).float()
        v=(e-127).exp2().masked_fill(e==0,0.)
    else:v=fromraw(blob[:,:2],torch.float16)*torch.from_numpy(blob[:,2:g+2].copy()).float()/255
    return v.unsqueeze(-1)

@lru_cache(None)
def fitted():
    return read(OUT/"calibrated.json")

def book_key(a):
    return f"{a.bits}/{a.group}/{a.rot}/{a.codec}"

@lru_cache(None)
def levels(a):
    return torch.tensor(fitted()[book_key(a)],dtype=torch.float32)
def nearest(z,cb):
    return torch.bucketize(z.contiguous(),(cb[1:]+cb[:-1])*.5)

def parameters(x,a,layer):
    n,h=x.shape
    y=rotate(x,a.rot).reshape(n,-1,a.group)
    if a.codec=="offset":
        from offset import fit
        assert a.param=="f16"
        ids,scale,intercept=fit(y,a.bits)
        return ids.byte().reshape(n,h),np.concatenate((raw(scale),raw(intercept)),axis=1)
    if a.codec.startswith("affine"):
        low=y.amin(-1,keepdim=True);high=y.amax(-1,keepdim=True)
        s=(high-low)/((1<<a.bits)-1)
        # Preserve the v1 constant-group rule, including underflow to a zero half.
        sb=scale_encode(s,a.param)
        scale=scale_decode(sb,a.param,h//a.group)
        safe=scale.masked_fill(scale==0,1.)
        if a.param=="f16":sb=scale_encode(safe,a.param)
        z=-low/safe
        z=torch.where((low<0)&(high>0),z.round(),z)
        if a.codec=="affine_u8":z=z.round().clamp(0,255).byte()
        else:z=z.half()
        ids=(y/safe+z.float()).round().clamp_(0,(1<<a.bits)-1)
        return ids.to(torch.uint8).reshape(n,h),np.concatenate((sb,raw(z)),1)
    if a.codec=="sym":
        limit=(1<<(a.bits-1))-1
        sb=scale_encode(y.abs().amax(-1,keepdim=True)/limit,a.param)
        s=scale_decode(sb,a.param,h//a.group)
        s=s.masked_fill(s==0,1.)
        sb=scale_encode(s,a.param)
        ids=(y/s).round().clamp(-limit,limit)+limit
        return ids.byte().reshape(n,h),sb
    cb=levels(a)
    s=y.square().mean(-1,keepdim=True).sqrt()
    if a.fit=="clip":s=s*.90
    if a.fit=="ls":
        init=cb[nearest(y/s.clamp_min(1e-20),cb)]
        s=(y*init).sum(-1,keepdim=True)/init.square().sum(-1,keepdim=True).clamp_min(1e-20)
    sb=scale_encode(s.clamp_min(0.),a.param)
    s=scale_decode(sb,a.param,h//a.group)
    normalized=y/s.clamp_min(1e-20)
    ids=nearest(normalized,cb)
    if a.spatial and layer<15:
        from spatial import shape_codes
        d=spatial_direction(layer,a.rot)
        lo=(ids-1).clamp(min=0);hi=(ids+1).clamp(max=len(cb)-1)
        other=torch.where((ids==0)|((ids<len(cb)-1)&((normalized-cb[hi]).abs()<(normalized-cb[lo]).abs())),hi,lo)
        flip=shape_codes(y.reshape(n,h),(cb[ids]*s).reshape(n,h),(cb[other]*s).reshape(n,h),d)
        ids=torch.where(flip.reshape_as(ids),other,ids)
    return ids.byte().reshape(n,h),sb

@lru_cache(None)
def spatial_direction(layer,rot):
    from spatial import static_direction
    return rotate(static_direction(layer),rot)

def decode_codes(ids,meta,a):
    n,h=ids.shape
    s=scale_decode(meta,a.param,h//a.group)
    indices=ids.reshape(n,-1,a.group).long()
    if a.codec=="offset":
        val=indices.float()*s+fromraw(meta[:,2*(h//a.group):],torch.float16).unsqueeze(-1)
    elif a.codec.startswith("affine"):
        size=2 if a.codec=="affine" else 1
        tail=meta[:,-size*(h//a.group):]
        z=fromraw(tail,torch.float16 if size==2 else torch.uint8).unsqueeze(-1)
        val=(indices.float()-z)*s
    elif a.codec=="sym":val=(indices.float()-((1<<(a.bits-1))-1))*s
    else:val=levels(a)[indices]*s
    return rotate(val.reshape(n,h),a.rot,True)

def packet(x,a,rows,send,layer):
    n,h=x.shape
    code_bytes,param_bytes,_=parts(a,h)
    buf=np.empty((n,16+code_bytes+param_bytes),np.uint8)
    hdr=np.zeros(n,HEAD)
    for name,v in [("token",rows),("sender",send),("home",rows%a.ranks),("layer",layer),("bits",a.bits),
                   ("log_group",a.group.bit_length()-1),("scale_bytes",0 if not a.bits else (2 if a.param=="f16" else 1)),
                   ("width",h),("flags",(1 if a.rot else 0)|(2 if a.spatial else 0))]:
        hdr[name]=v
    buf[:,:16]=hdr.view(np.uint8).reshape(n,16)
    if not a.bits:
        buf[:,16:]=raw(x.bfloat16())
    else:
        codes,meta=parameters(x,a,layer)
        buf[:,16:16+code_bytes]=packed(codes.numpy(),a.bits)
        buf[:,16+code_bytes:]=meta
    return buf

def decode(buf,a,width):
    code_bytes,param_bytes,_=parts(a,width)
    assert buf.shape[1]==16+code_bytes+param_bytes
    if not a.bits:return fromraw(buf[:,16:],torch.bfloat16)
    codes=torch.from_numpy(unpacked(buf[:,16:16+code_bytes],a.bits))
    return decode_codes(codes,buf[:,16+code_bytes:],a)
