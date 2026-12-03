"""Leave-one-development-article-out entropy and framed rANS byte counts."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
LEGS = ("dispatch","combine")
MODES = ("layer","group","packet")
def save(path,data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,allow_nan=False))
    os.replace(tmp,path)

def normalize(counts,static):
    active=np.ones(256,dtype=bool) if static else counts>0
    mass=counts*(4096-int(active.sum()))/counts.sum()
    f=mass.astype(np.int64)+active
    order=np.argsort(-(mass-np.floor(mass)),kind="stable")
    f[order[:4096-int(f.sum())]]+=1
    return f.astype(np.uint16)

def entropy(h):
    x=h[h>0]/h.sum()
    return float(-sum(x*np.log2(x)))

def groups(data,width):
    for key in data.files:
        if key=="article":continue
        layer,leg,pitch=key.split("_")
        wire=data[key]
        start=wire.shape[1]-width-2*(width//128)
        assert int(pitch)==wire.shape[1] and start==16+3*int(wire[0,10])
        yield int(layer),LEGS.index(leg),wire,np.ascontiguousarray(wire[:,start:start+width])

def setup_lib():
    binary=Path(tempfile.gettempdir())/("rect-rans-"+hashlib.sha256((HERE/"rans.cpp").read_bytes()).hexdigest()[:16]+".so")
    if not binary.exists():subprocess.run(["c++","-O2","-std=c++17","-shared","-fPIC",str(HERE/"rans.cpp"),"-o",str(binary)],check=True)
    fn=ctypes.CDLL(str(binary)).measure
    ptr=lambda t: np.ctypeslib.ndpointer(dtype=t,flags="C_CONTIGUOUS")
    fn.argtypes=[ptr(np.uint8),ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr(np.uint16),ptr(np.int32),ctypes.c_int]
    return fn

def analyze(model,depth,width,fn):
    out=HERE/"results"/model
    out.mkdir(parents=True,exist_ok=True)
    paths=[HERE/"captures"/model/f"{i:02}.npz" for i in range(12)]
    hist=[]
    for path in paths:
        dest=out/(path.stem+"-hist.npy")
        if not dest.exists():
            h=np.zeros((depth,2,width//128,256),dtype=np.int64)
            with np.load(path) as data:
                for l,b,wire,x in groups(data,width):
                    for g in range(width//128):
                        h[l,b,g]+=np.bincount(x[:,128*g:128*g+128].ravel(),minlength=256)
            with dest.with_suffix(".partial").open("wb") as f:np.save(f,h)
            os.replace(dest.with_suffix(".partial"),dest)
        hist.append(np.load(dest))
    total=sum(hist)
    for i,path in enumerate(paths):
        dest=out/(path.stem+"-sizes.json")
        if dest.exists():continue
        train=total-hist[i]
        costs={k:[0,0] for k in ("raw","raw_aligned","messages","sample_packets",*MODES)}
        with np.load(path) as data:
            for l,b,wire,x in groups(data,width):
                n=len(x);pitch=wire.shape[1];side=pitch-width
                costs["raw"][b]+=wire.size
                costs["raw_aligned"][b]+=n*((pitch+127)//128)*128
                costs["messages"][b]+=n
                costs["sample_packets"][b]+=1
                for mode in MODES:
                    def encode(z,f,check):
                        lengths=np.empty(len(z),np.int32)
                        if fn(z,len(z),width,len(f),f,lengths,check):raise ValueError("rANS parity/format error")
                        return lengths
                    if mode=="packet":
                        size=0
                        for j,row in enumerate(x):
                            counts=np.bincount(row,minlength=256)
                            freq=normalize(counts,False)[None,:]
                            # Bitmap of present symbols, uint16 frequency for each.
                            table=32+2*np.count_nonzero(counts)
                            length=int(encode(row[None,:],freq,j==0)[0])
                            size+=128*((side+4+table+length+127)//128)
                    else:
                        h=train[l,b]
                        if mode=="layer":h=h.sum(0,keepdims=True)
                        freq=np.stack([normalize(v,True) for v in h])
                        lengths=encode(x,freq,1)
                        size=int((128*((side+4+lengths+127)//128)).sum())
                    costs[mode][b]+=int(size)
        save(dest,costs)
    sizes={k:np.sum([json.loads((out/(p.stem+"-sizes.json")).read_text())[k] for p in paths],axis=0).tolist() for k in json.loads((out/"00-sizes.json").read_text())}
    fields=[]
    for leg in range(2):
        H=total[:,leg];h=H.sum((0,1));sign,expo,mant=[np.bincount(v,weights=h) for v in (np.arange(256)>>7,(np.arange(256)>>3)&15,np.arange(256)&7)]
        layer=H.sum(1)
        fields.append(dict(byte=entropy(h),sign=entropy(sign),exp=entropy(expo),mant=entropy(mant),
            layer=sum(entropy(v)*v.sum() for v in layer)/h.sum(),
            group=sum(entropy(v)*v.sum() for row in H for v in row)/h.sum(),
            by_layer=[entropy(v) for v in layer],by_layer_group=[[entropy(v) for v in row] for row in H]))
    save(out/"summary.json",dict(sizes=sizes,entropy=fields))
    print(model,sizes,flush=True)
if __name__=="__main__":
    lib=setup_lib()
    for args in [("olmoe",16,2048),("granite",24,1024)]:analyze(*args,lib)
