"""Block-four wire formats for remote activation dispatch and grouped return."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase6/sideinfo"))
import protocol as legacy

FORMATS = {"nv4": 3, "mx4": 4, "int4": 5}
FORMAT_BY_ID = {v:k for k,v in FORMATS.items()}
LEVELS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
MIDPOINTS = (LEVELS[1:] + LEVELS[:-1]) * .5


def payload_size(kind, width):
    if width % 128:
        raise ValueError("Unsupported feature width")
    sizes = dict(bf16=2*width, fp8=width+2*(width//128),
                 nv4=width//2+width//16+4, mx4=width//2+width//32,
                 int4=width//2+2*(width//32), fit4=width//2+4*(width//64),
                 rot3=3*width//8+4*(width//64))
    return sizes[kind]


def e2m1(values):
    mag = values.abs().contiguous()
    lower = torch.bucketize(mag, MIDPOINTS)
    # A tie lands in the lower bin. Odd low nibble rounds upward to even.
    round_up = lower.bitwise_and(1).bool() & (mag == MIDPOINTS[lower.clamp_max(6)])
    magnitude = (lower + round_up).byte()
    return magnitude | (torch.signbit(values).byte() << 3)


def components(x, kind):
    n, width = x.shape
    group = 16 if kind == "nv4" else 32
    z = x.float().reshape(n, width//group, group)
    mx = z.abs().amax(-1)
    if not torch.isfinite(mx).all():
        raise ValueError("Nonfinite source cannot be quantized")
    row = None
    if kind == "nv4":
        row = mx.amax(1, keepdim=True) / 2688.
        row = torch.where(row == 0, 1., row)
        multiplier = ((mx/6.)/row).clamp_max(448.).to(torch.float8_e4m3fn)
        scales = multiplier.view(torch.uint8)
        val = multiplier.float()*row
    elif kind == "mx4":
        # frexp returns an exact binary exponent (also at powers of two).
        exponent = (torch.frexp(mx).exponent-3).clamp(-127, 127)
        exponent = torch.where(mx == 0, 0, exponent)
        scales = (exponent+127).byte()
        val = torch.exp2(exponent.float())
    elif kind == "int4":
        scales = (mx/7.).half()
        if not torch.isfinite(scales).all():
            raise ValueError("INT4 half scale overflow")
        val = scales.float()
    else:
        raise ValueError(kind)
    norm = torch.where(val[:,:,None] > 0, z / torch.where(val>0,val,1.)[:,:,None], 0.)
    if kind == "int4":
        code = norm.round().clamp_(-7,7).to(torch.int8).view(torch.uint8) & 15
    else:
        code = e2m1(norm)
    code = code.reshape(n, width)
    packed = code[:,::2] | (code[:,1::2] << 4)
    return packed, scales, row


def restore(packed, scales, row, kind):
    # No access to the input or the encoder's floating-point reconstruction.
    c = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
    if kind == "int4":
        code = c.to(torch.int16)
        values = torch.where(code >= 8, code-16, code).float()
        factor = scales.float()
    else:
        values = torch.where(c>=8,-LEVELS[c.long()&7],LEVELS[c.long()&7])
        if kind == "mx4":
            factor = torch.exp2(scales.float()-127)
        else:
            factor = scales.contiguous().view(torch.float8_e4m3fn).float() * row
    return (values.reshape(len(c),scales.shape[1],-1)*factor[:,:,None]).flatten(1).bfloat16()


def encode(x, ids, gates, extra, rows, peers, layer, kind, returning=False):
    n,width = x.shape
    if x.dtype != torch.bfloat16 or not n or width%128 or extra.shape!=(n,0):
        raise ValueError("Invalid vector or unsupported side channel")
    if gates.dtype != torch.bfloat16 or ids.shape != gates.shape:
        raise ValueError("Invalid routing fields")
    k=ids.shape[1]
    if (returning and k) or (not returning and not 1<=k<=8):
        raise ValueError("Invalid slot count")
    meta=np.zeros(n,legacy.HEAD)
    for name,v in (("token",rows),("peer",peers),("home",rows%8),("layer",layer),("format",FORMATS[kind]),
                   ("slots",k),("width",width),("flags",int(returning))):
        meta[name]=v
    code,scales,row=components(x,kind)
    fields=[meta.view("u1").reshape(n,16),legacy.raw(ids.byte()),legacy.raw(gates),legacy.raw(code),legacy.raw(scales)]
    if row is not None:
        fields.append(legacy.raw(row))
    buf=np.ascontiguousarray(np.concatenate(fields,axis=1))
    assert buf.shape==(n,16+3*k+payload_size(kind,width))
    return buf


def decode(buf, layer, width, nexperts, returning=False):
    if buf.ndim!=2 or buf.dtype!=np.uint8 or not len(buf) or buf.shape[1]<16:
        raise ValueError("Invalid packet")
    header=buf[:,:16].copy().view(legacy.HEAD).reshape(-1)
    kind=FORMAT_BY_ID[int(header["format"][0])]
    k=int(header["slots"][0])
    if ((returning and k) or (not returning and not 1<=k<=8) or
        not np.all((header["format"]==FORMATS[kind])&(header["slots"]==k)&(header["features"]==0)&
                   (header["width"]==width)&(header["layer"]==layer)&(header["flags"]==int(returning))&
                   (header["home"]==header["token"]%8)&(header["peer"]<8)&(header["peer"]!=header["home"]))):
        raise ValueError("Invalid record routing, format or layer")
    if buf.shape[1] != 16+3*k+payload_size(kind,width):
        raise ValueError("Packet extent mismatch")
    def field(p,q,typ):
        if q==p:return torch.empty((len(buf),0),dtype=typ)
        return torch.from_numpy(buf[:,p:q].copy()).view(typ)
    ids=field(16,16+k,torch.uint8).long()
    gates=field(16+k,16+3*k,torch.bfloat16)
    if k and not np.all(ids.numpy()//(nexperts//8)==header["peer"][:,None]):
        raise ValueError("Expert ownership mismatch")
    p=16+3*k;q=p+width//2
    packed=field(p,q,torch.uint8)
    scale_end=buf.shape[1]-(4 if kind=="nv4" else 0)
    scales=field(q,scale_end,torch.float16 if kind=="int4" else torch.uint8)
    row=field(scale_end,scale_end+4,torch.float32) if kind=="nv4" else None
    activation=restore(packed,scales,row,kind)
    return (torch.from_numpy(header["token"].astype("i8")),torch.from_numpy(header["peer"].astype("i8")),
            activation,ids,gates,gates[:,:0])


def dispatch(hidden,ids,gates,active,remote,nexperts,layer,kind,latent):
    if kind not in FORMATS:
        return legacy.dispatch(hidden,ids,gates,active,remote,nexperts,layer,kind,latent)
    if latent is not None:raise ValueError("No latent channel registered")
    keys=active[remote];rows=keys//8;peers=keys%8
    own=ids[rows]//(nexperts//8)==peers[:,None];counts=own.sum(1)
    h=torch.empty(len(keys),hidden.shape[1],dtype=torch.bfloat16)
    g=torch.zeros(len(keys),8,dtype=torch.bfloat16);e=torch.full((len(keys),8),-1,dtype=torch.long)
    buckets=[];sizes=torch.zeros(len(keys),dtype=torch.int64)
    for k in counts.unique().tolist():
        ix=torch.where(counts==k)[0];t=rows[ix];s=peers[ix]
        eid=ids[t][own[ix]].view(-1,k);weights=gates[t][own[ix]].view(-1,k);x=hidden[t]
        wire=encode(x,eid,weights,weights[:,:0],t,s,layer,kind)
        tr,sr,xr,er,gr,zr=decode(wire,layer,x.shape[1],nexperts)
        assert torch.equal(t,tr) and torch.equal(s,sr) and torch.equal(eid,er) and torch.equal(weights,gr)
        mirror=restore(*components(x,kind),kind)
        assert torch.equal(xr,mirror)
        h[ix]=xr;g[ix,:k]=gr;e[ix,:k]=er
        buckets.append(legacy.Bucket(ix,(xr,er,gr,sr,zr),(mirror,eid,weights,s,weights[:,:0])))
        sizes[ix]=wire.shape[1]
    return buckets,h,e,g,sizes,{}
