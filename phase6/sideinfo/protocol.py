"""Independent sender deserializer for variable, packed CPU dispatch records."""
import numpy as np
import torch
from time import perf_counter
from dataclasses import dataclass
from shared import HERE
BLOCK=128
HEAD=np.dtype([('token','<u4'),('peer','<u2'),('home','<u2'),('layer','u1'),('format','u1'),
               ('slots','u1'),('features','u1'),('width','<u2'),('flags','<u2')])
FMT={'bf16':0,'fp8':2}
RETURN=1

def fp8(x):
    g=x.float().reshape(len(x),-1,BLOCK)
    mag=g.abs().amax(-1,keepdim=True)
    if not torch.isfinite(mag).all():raise ValueError('Non-finite FP8 input')
    scale=(mag/448.).clamp_min(2**-24).half()
    scale[mag==0]=1.
    if not torch.isfinite(scale).all():raise ValueError('FP16 block scale overflow')
    codes=(g/scale.float()).clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8).reshape(len(x),-1)
    return codes,scale.squeeze(-1).contiguous()

def reconstruct(code,scales):
    return (code.contiguous().view(torch.float8_e4m3fn).float().reshape(len(code),-1,BLOCK)*scales.float()[:,:,None]).reshape(len(code),-1).bfloat16()

def raw(x):return x.contiguous().view(torch.uint8).reshape(len(x),-1).numpy()

def encode(x,ids,gates,extra,rows,peer,layer,fmt,returning=False):
    n,width=x.shape;k=ids.shape[1];sl=extra.shape[1]
    if n==0 or width%BLOCK or x.dtype!=torch.bfloat16 or gates.dtype!=torch.bfloat16 or extra.dtype!=torch.bfloat16:raise ValueError('Invalid dispatch tensors')
    meta=np.zeros(n,HEAD)
    for name,v in [('token',rows),('peer',peer),('home',rows%8),('layer',layer),('format',FMT[fmt]),
                   ('slots',k),('features',sl),('width',width),('flags',RETURN if returning else 0)]:meta[name]=v
    payload=[meta.view('u1').reshape(n,16),raw(ids.byte()),raw(gates),raw(extra)]
    if fmt=='bf16':payload.append(raw(x))
    else:
        c,s=fp8(x);payload.extend([raw(c),raw(s)])
    return np.ascontiguousarray(np.concatenate(payload,axis=1))

def decode(wire,layer,width,nexperts,returning=False):
    if wire.ndim!=2 or not len(wire) or wire.dtype!=np.uint8 or wire.shape[1]<16:raise ValueError('Invalid record matrix')
    head=wire[:,:16].copy().view(HEAD).reshape(-1)
    k=int(head['slots'][0]);z=int(head['features'][0]);fmt=int(head['format'][0])
    if fmt not in FMT.values() or not np.all((head['slots']==k)&(head['features']==z)&(head['width']==width)&(head['format']==fmt)&
                    (head['layer']==layer)&(head['home']==head['token']%8)&(head['peer']!=head['home'])&(head['peer']<8)&(head['flags']==int(returning))):
        raise ValueError('Wrong record fields')
    if (returning and (k or z)) or (not returning and (not 1<=k<=8 or z not in (0,8))):raise ValueError('Invalid roundtrip kind')
    if wire.shape[1]!=16+3*k+2*z+(2*width if fmt==0 else width+2*(width//BLOCK)):raise ValueError('Invalid packet pitch')
    def section(start,end,dtype):
        part=wire[:,start:end]
        return torch.from_numpy(part.copy()).view(dtype) if part.shape[1] else torch.empty((len(wire),0),dtype=dtype)
    ids=section(16,16+k,torch.uint8).long();g=section(16+k,16+3*k,torch.bfloat16)
    if k and not np.all((ids.numpy()//(nexperts//8))==head['peer'].astype('i8')[:,None]):raise ValueError('Expert ownership mismatch')
    extra=section(16+3*k,16+3*k+2*z,torch.bfloat16);p=16+3*k+2*z
    x=(section(p,None,torch.bfloat16) if fmt==0 else
       reconstruct(section(p,p+width,torch.uint8),section(p+width,None,torch.float16)))
    rows=torch.from_numpy(head['token'].astype('i8'));peer=torch.from_numpy(head['peer'].astype('i8'))
    return rows,peer,x,ids,g,extra

@dataclass
class Bucket:
    keys:torch.Tensor
    sender:tuple
    owner:tuple

def dispatch(hidden,ids,gates,active,remote,nexperts,layer,fmt,latent):
    keys=active[remote];rows=keys//8;peer=keys%8;own=ids[rows]//(nexperts//8)==peer[:,None];counts=own.sum(1)
    decoded_h=torch.empty(len(keys),hidden.shape[1],dtype=torch.bfloat16)
    decoded_g=torch.zeros(len(keys),8,dtype=torch.bfloat16);decoded_e=torch.full((len(keys),8),-1,dtype=torch.long)
    buckets=[];sizes=torch.zeros(len(keys),dtype=torch.int64)
    clock=dict(pack_s=0.,sender_unpack_s=0.,home_reconstruct_s=0.)
    for k in counts.unique().tolist():
        ix=torch.where(counts==k)[0];t=rows[ix];s=peer[ix];mask=own[ix]
        eid=ids[t][mask].view(-1,k);g=gates[t][mask].view(-1,k);x=hidden[t];extra=latent[t] if latent is not None else g[:,:0]
        start=perf_counter();wire=encode(x,eid,g,extra,t,s,layer,fmt);clock['pack_s']+=perf_counter()-start
        start=perf_counter()
        tr,sr,xr,er,gr,zr=decode(wire,layer,x.shape[1],nexperts)
        clock['sender_unpack_s']+=perf_counter()-start
        assert torch.equal(tr,t) and torch.equal(sr,s) and torch.equal(eid,er) and torch.equal(g,gr) and torch.equal(extra,zr)
        # Independent owner path reads no sender reconstruction or quantizer output.
        start=perf_counter()
        xh=reconstruct(*fp8(x)) if fmt=='fp8' else x.clone()
        clock['home_reconstruct_s']+=perf_counter()-start
        assert torch.equal(xr,xh)
        decoded_h[ix]=xr;decoded_g[ix,:k]=gr;decoded_e[ix,:k]=er
        buckets.append(Bucket(ix,(xr,er,gr,sr,zr),(xh,eid,g,s,extra)))
        sizes[ix]=wire.shape[1]
    return buckets,decoded_h,decoded_e,decoded_g,sizes,clock
