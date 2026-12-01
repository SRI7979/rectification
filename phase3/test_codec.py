"""Packet, mapping, causality, zero gain and reset checks."""
from dataclasses import replace
import numpy as np
import torch
from common import HEADER
from codec import Arm,basis,rotate,packed,unpacked,packet,decode,parts
from method import encode as frozen
from live import State

def main():
    torch.manual_seed(321);torch.set_num_threads(2)
    for b in (2,3,4):
        c=np.random.default_rng(17).integers(1<<b,size=(3,2048),dtype=np.uint8)
        w=packed(c,b)
        scalar=sum(int(v)<<(b*i) for i,v in enumerate(c[0])).to_bytes(2048*b//8,"little")
        assert w[0].tobytes()==scalar and np.array_equal(unpacked(w,b),c)
    x=torch.randn(8,2048)*.012;x[0]=0;x[1]=.025;x[2]=-.033
    ix=torch.arange(len(x));rank=(ix+1)%8
    for rot in (32,-32,128):
        assert torch.allclose(x,rotate(rotate(x,rot),rot,True),atol=3e-8)
        assert torch.allclose(basis(abs(rot)).T@basis(abs(rot)),torch.eye(abs(rot)),atol=1e-6)
    for b in (2,3,4):
        for c in ("affine","sym"):
            a=Arm(bits=b,codec=c)
            wire=packet(x,a,ix,rank,6)
            assert HEADER.unpack(wire[5,:16].tobytes())[:4]==(5,6,5,6)
            q=decode(wire,a,2048)
            assert torch.equal(q,frozen(x,b,32,c,2)) and wire.nbytes==len(x)*sum(parts(a))
        for param in ("f16","pow2","e5m2","hier"):
            a=Arm(bits=b,param=param,rot=128)
            p=packet(x,a,ix,rank,6);q=decode(p.copy(),a,2048)
            assert torch.isfinite(q).all() and (q[0]==0).all() and p.shape[1]==sum(parts(a))
    for b,g in ((2,32),(3,64)):
        a=Arm(bits=b,group=g,codec="offset")
        p=packet(x,a,ix,rank,1);q=decode(p,a,2048)
        assert torch.isfinite(q).all() and torch.equal(q[:3],x[:3].half().float())
        assert p.shape[1]==(784 if b==2 else 912)
        # Scalar reader uses the bytes only and an independent bit extraction.
        import struct
        buf=p[4].tobytes()
        val=int.from_bytes(buf[16:16+2048*b//8],"little")
        meta=16+2048*b//8
        for j in (0,15,31,32,100,2047):
            step=struct.unpack_from("<e",buf,meta+2*(j//g))[0]
            bias=struct.unpack_from("<e",buf,meta+2*(2048//g)+2*(j//g))[0]
            assert q[4,j].item()==step*((val>>(b*j))&((1<<b)-1))+bias
    a=Arm("grouped",0)
    assert torch.equal(decode(packet(x,a,ix,rank,1),a,2048),x.bfloat16().float())
    ids=torch.randint(64,(5,8))
    v=torch.randn(5,8,2048).bfloat16();mask=torch.tensor([[1,1,1,1,0]],dtype=torch.bool)
    a=Arm(codec="affine")
    def forward(state):
        out=[]
        for layer in range(4):
            state.record(None,ids)
            out.append(state.combine(v,ids,64))
        return torch.stack(out)
    plain=forward(State(a,mask));zero=forward(State(replace(a,method="rect",gain=0,storage="q8"),mask))
    assert torch.equal(plain,zero)
    r=replace(a,method="rect",gain=.75,storage="q8")
    first=forward(State(r,mask));second=forward(State(r,mask))
    assert torch.equal(first,second) and torch.equal(first[0],plain[0]) and not torch.equal(first[-1],plain[-1])
    print("Packet roundtrips, scalar bit order, v1 parity, transforms, padding, feedback and reset passed.")
if __name__=="__main__":main()
