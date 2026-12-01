"""Physical static-step rANS record ABI. Decoder consumes only contracted bytes and static tables."""
from dataclasses import dataclass
from functools import lru_cache
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
HEADER=np.dtype([("token","<u4"),("sender","<u2"),("home","<u2"),("layer","u1"),("bits","u1"),
                 ("log_group","u1"),("scale_bytes","u1"),("width","<u2"),("flags","<u2")])
FLAGS=0x80
TABLE_PER_FORWARD=36*8*7


@lru_cache(None)
def kernels():
    src=HERE/"fixed_wire.cpp"
    binary=Path(tempfile.gettempdir())/("phase8-fixed-"+hashlib.sha256(src.read_bytes()).hexdigest()[:24]+".so")
    if not binary.exists():
        with tempfile.TemporaryDirectory(dir=binary.parent) as tmp:
            temp=Path(tmp)/"fixed.so"
            subprocess.run(["c++","-shared","-fPIC","-O2","-std=c++17",str(src),"-o",str(temp)],check=True)
            temp.replace(binary)
    lib=ctypes.CDLL(str(binary))
    arr=lambda d:np.ctypeslib.ndpointer(dtype=d,flags="C_CONTIGUOUS")
    b,u,sz=arr(np.uint8),ctypes.c_uint,ctypes.c_size_t
    lib.emit.argtypes=[b,b,u,u,arr(np.uint16),b,sz,arr(np.int64)]
    lib.receive.argtypes=[b,sz,u,u,arr(np.uint16),b,arr(np.int64),b]
    lib.emit.restype=lib.receive.restype=ctypes.c_int
    return lib


@lru_cache(None)
def calibration(model,layer,predictive=True):
    if model not in {"olmoe","granite"}:raise ValueError(model)
    data=json.loads((HERE/"results"/f"{model}_tables.json").read_text())
    row=data["layers"][layer];assert row["layer"]==layer
    spec=row["mode"]["predict" if predictive else "ordinary"]
    freq=np.array(spec["freq"],dtype=np.uint16)
    assert freq.shape==(16,) and freq.sum()==1024 and freq.min()>=1
    return data["width"],float(np.float32(spec["step"])),freq


@dataclass
class Packet:
    records:np.ndarray
    lengths:np.ndarray
    headers:np.ndarray


def encode(u,rows,peers,model,layer,predictive=True):
    width,step,freq=calibration(model,layer,predictive)
    n=len(u)
    if u.shape!=(n,width) or not n or not torch.isfinite(u).all():raise ValueError("Invalid return vectors")
    idx=((u.float()/step).round().clamp_(-8,7)+8).byte().contiguous().numpy()
    headers=np.zeros(n,dtype=HEADER)
    for k,v in (("token",rows),("sender",peers),("home",rows%8),("layer",layer),("bits",4),
                ("width",width),("flags",FLAGS+int(predictive))):headers[k]=v
    headers=headers.view(np.uint8).reshape(n,16)
    buf=np.empty(n*(2*width+28),dtype=np.uint8);lengths=np.empty(n,dtype=np.int64)
    rc=kernels().emit(idx,headers,n,width,freq,buf,len(buf),lengths)
    if rc:raise ValueError(f"rANS emission status {rc}")
    return Packet(buf[:lengths.sum()].copy(),lengths,headers)


def receive(records,n,model,layer,predictive=True):
    width,step,freq=calibration(model,layer,predictive)
    wire=np.ascontiguousarray(records,dtype=np.uint8)
    if wire.ndim!=1 or n<=0:raise ValueError("Invalid variable record buffer")
    headers=np.empty((n,16),dtype=np.uint8);lengths=np.empty(n,dtype=np.int64)
    idx=np.empty((n,width),dtype=np.uint8)
    rc=kernels().receive(wire,len(wire),n,width,freq,headers,lengths,idx)
    if rc:raise ValueError(f"rANS parse status {rc}")
    h=headers.view(HEADER).reshape(-1)
    valid=((h["home"]==h["token"]%8)&(h["home"]!=h["sender"])&(h["sender"]<8)&(h["width"]==width)&
           (h["layer"]==layer)&(h["flags"]==FLAGS+int(predictive))&(h["bits"]==4)&(h["log_group"]==0)&(h["scale_bytes"]==0))
    if not valid.all():raise ValueError("Incompatible fixed-step record header")
    return (torch.from_numpy(idx).float()-8)*step,headers,lengths


def decode(packet,model,layer,predictive=True):
    decoded,headers,lengths=receive(packet.records,len(packet.lengths),model,layer,predictive)
    if not np.array_equal(lengths,packet.lengths) or not np.array_equal(headers,packet.headers):
        raise ValueError("Decoded framing differs from writer")
    return decoded
