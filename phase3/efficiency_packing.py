"""Post-screen byte-identical 3-bit CPU packing microbenchmark, separate from scored forwards."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import codec
from codec import parameters,packet,decode
from efficiency import HERE,messages,bench
from stages import trace_finalists


def pack3(codes,bits):
    if bits!=3:raise ValueError(bits)
    n,width=codes.shape
    fields=codes.reshape(n,width//8,8)
    a,b,c,d,e,f,g,h=(fields[:,:,i] for i in range(8))
    out=np.empty((n,width//8,3),dtype=np.uint8)
    out[:,:,0]=a|(b<<3)|(c<<6)
    out[:,:,1]=(c>>2)|(d<<1)|(e<<4)|(f<<7)
    out[:,:,2]=(f>>1)|(g<<2)|(h<<5)
    return out.reshape(n,-1)


def unpack3(wire,bits):
    if bits!=3:raise ValueError(bits)
    n,length=wire.shape
    packed=wire.reshape(n,length//3,3)
    a,b,c=(packed[:,:,i] for i in range(3))
    out=np.empty((n,length//3,8),dtype=np.uint8)
    out[:,:,0]=a&7
    out[:,:,1]=(a>>3)&7
    out[:,:,2]=(a>>6)|((b&1)<<2)
    out[:,:,3]=(b>>1)&7
    out[:,:,4]=(b>>4)&7
    out[:,:,5]=(b>>7)|((c&3)<<1)
    out[:,:,6]=(c>>2)&7
    out[:,:,7]=c>>5
    return out.reshape(n,-1)


def check():
    fields=np.zeros((8,8,8),dtype=np.uint8)
    for j in range(8):
        fields[j,:,j]=np.arange(8,dtype=np.uint8)
    fields=fields.reshape(-1,8)
    # Each bit maps to a distinct position in the 24-bit output. Compare each
    # scalar code at every slot in isolation, then exercise arbitrary combinations.
    rng=np.random.default_rng(31061)
    for x in [fields,rng.integers(0,8,(41,2048),dtype=np.uint8)]:
        assert np.array_equal(codec.packed(x,3),pack3(x,3))
        assert np.array_equal(unpack3(pack3(x,3),3),x)
    raw=rng.integers(0,256,(73,120),dtype=np.uint8)
    assert np.array_equal(unpack3(raw,3),codec.unpacked(raw,3))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--trace",type=Path,default=HERE/"temporal_results/trace.pt")
    ap.add_argument("--out",type=Path,default=HERE/"efficiency_results/packing.json")
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    torch.set_num_threads(1)
    check()
    x,k=messages(torch.load(args.trace,weights_only=True));a=trace_finalists(3)[0]
    rows,send=k//8,k%8
    y=packet(x,a,rows,send,6)
    q=decode(y,a,x.shape[1])
    codes,_=parameters(x,a,6)
    cbits=codes.numpy()
    compressed=codec.packed(cbits,3)
    wire_stage=bench({"generic_pack":lambda:codec.packed(cbits,3),"direct_pack":lambda:pack3(cbits,3),
                      "generic_unpack":lambda:codec.unpacked(compressed,3),"direct_unpack":lambda:unpack3(compressed,3)},31)
    funcs={"encode":lambda:packet(x,a,rows,send,6),"decode":lambda:decode(y,a,x.shape[1])}
    generic=bench(funcs,31)
    with patch.object(codec,"packed",pack3),patch.object(codec,"unpacked",unpack3):
        assert np.array_equal(y,funcs["encode"]())
        assert torch.equal(q,funcs["decode"]())
        direct=bench(funcs,31)
    result=dict(messages=len(x),width=x.shape[1],thread_count=1,repetitions=31,
        exact_field_basis=True,exact_random_bytes=True,exact_full_packet=True,exact_full_reconstruction=True,
        wire_stage=wire_stage,full_generic=generic,full_specialization=direct)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
