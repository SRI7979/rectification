"""Additional cheap codecs, reusing the frozen Phase 3 packet format and decoder."""
from dataclasses import dataclass,replace
from functools import lru_cache
import numpy as np
import torch
from environment4 import P3
import codec

@dataclass(frozen=True)
class Arm4(codec.Arm):
    beta: float = 0.
    cap: int = 0
    mean: bool = False
    prediction: str = ""
    @property
    def key(self):
        return "-".join(map(str,(self.method,self.bits,self.group,self.codec,self.rot,self.param,self.fit,self.gain,self.storage,self.ranks,
                                  self.beta,self.cap,int(self.mean),self.prediction or "none")))
    def ordinary(self):
        return replace(self,method="plain",storage="none",gain=0.,beta=0.,cap=0,mean=False,prediction="")
@lru_cache(None)
def wire_arm(a):
    return replace(a,codec="offset") if a.codec=="minmax" else a
def parts4(a,h):return codec.parts(wire_arm(a),h)
def encode4(y,a,rows,send,layer):
    if a.codec!="minmax":return codec.packet(y,a,rows,send,layer)
    # Same two physical parameters as the fitted codec, single code assignment.
    n,h=y.shape; z=y.reshape(n,-1,a.group)
    lo,hi=torch.aminmax(z,dim=-1,keepdim=True)
    bias=lo.half()
    slope=((hi-lo)/((1<<a.bits)-1)).half()
    ids=((z-bias.float())/slope.float().clamp_min(1e-20)).round().clamp_(0,(1<<a.bits)-1).byte().reshape(n,h)
    head=np.zeros(n,codec.HEAD)
    for name,value in (("token",rows),("sender",send),("home",rows%a.ranks),("layer",layer),("bits",a.bits),
                       ("log_group",a.group.bit_length()-1),("scale_bytes",2),("width",h)):
        head[name]=value
    return np.concatenate((head.view(np.uint8).reshape(n,16),codec.packed(ids.numpy(),a.bits),codec.raw(slope),codec.raw(bias)),axis=1)
def decode4(buf,a,h,layer):
    if a.mean:
        from attribution import conditional_decode
        return conditional_decode(buf,a,h,layer)
    return codec.decode(buf,wire_arm(a),h)
