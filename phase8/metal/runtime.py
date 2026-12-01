"""Native Apple GPU two-leg records on fixed real routes. No model loading."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from safetensors import safe_open

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
for path in ("phase8/codec","phase7/integer","phase6/resident"):
    sys.path.insert(0,str(ROOT/path))
import packets
sys.path.insert(0,str(ROOT/"phase7/integer"))
from fixed import weight_path
from fixtures import trace_path
from timer import timed
from prediction import grouped
from study4 import grouped as bf16_arm
from dataclasses import replace
from wire4 import encode4,decode4
from study4 import fitted
from common import Store
import codec

SOURCES=[ROOT/path for path in ["phase5/metal/codec.metal","phase6/resident/device.metal","phase7/integer/mix_fp.metal","phase8/metal/wire.metal"]]
IDS={"bf16":0,"fp8":2,"nv4":3,"mx4":4,"int4":5,"fit4":6,"rot3":7}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def shader():
    return torch.mps.compile_shader("\n".join(p.read_text() for p in SOURCES))

def put(x):
    return x.contiguous().to("mps")

def alloc(shape,dtype=torch.float32):
    return torch.empty(shape,dtype=dtype,device="mps")

def legacy_arm(k):
    return bf16_arm if k=="bf16" else replace(fitted,bits=3 if k=="rot3" else 4,rot=128 if k=="rot3" else 0,group=64)

class Capture:
    def __init__(self,model,layer,n):
        self.model,self.layer,self.n=model,layer,n
        self.source=trace_path(model,layer)
        experts=32 if model=="granite" else 64
        with safe_open(self.source,framework="pt",device="cpu") as f:
            ids=f.get_tensor("experts").long();owners=ids//(experts//8)
            keys=(torch.arange(len(ids))[:,None]*8+owners).unique()
            self.keys=keys[(keys%8)!=(keys//8%8)][:n]
            if len(self.keys)!=n:raise ValueError(f"{n} remote pairs required")
            self.rows,self.peer=self.keys//8,self.keys%8
            self.t=t=int(self.rows[-1])+1
            self.h=f.get_slice("h")[:t]
            gates=f.get_slice("gates")[:t]
            weighted=f.get_slice("raw")[:t]*gates[:,:,None]
        self.d=d=self.h.shape[1]
        self.ids=torch.full((n,8),-1,dtype=torch.int32)
        self.gates=torch.zeros(n,8,dtype=torch.bfloat16)
        self.local=torch.zeros(t,d,dtype=torch.bfloat16);self.y=torch.zeros(n,d)
        self.incoming=torch.full((t,8),-1,dtype=torch.int32)
        self.incoming[self.rows,self.peer]=torch.arange(n,dtype=torch.int32)
        local=torch.zeros(t,d)
        own=owners[self.rows]==self.peer[:,None]
        self.count=own.sum(1)
        for k in self.count.unique().tolist():
            ii=torch.where(self.count==k)[0];mask=own[ii]
            self.ids[ii,:k]=ids[self.rows[ii]][mask].reshape(-1,k).int()
            self.gates[ii,:k]=gates[self.rows[ii]][mask].reshape(-1,k)
        for s in range(8):
            active=own[:,s]
            self.y[active]+=weighted[self.rows[active],s].float()
            has=owners[:t,s]==torch.arange(t)%8
            local[has]+=weighted[has,s].float()
            j=torch.where(has)[0];self.incoming[j,j%8]=-2
        self.y=self.y.bfloat16();self.local=local.bfloat16()
        self.routes=torch.stack((self.rows,self.peer,self.count,torch.zeros(n)),1).int()
        self.bindings={"trace":sha(self.source),"weight_shared":sha(weight_path(model,layer))}
        for field in ("h","y","local","incoming","ids","gates"):
            setattr(self,"gpu_"+field,put(getattr(self,field)))

class Packet:
    def __init__(self,c,kind,ret,lib):
        self.kind,self.lib,self.ret,self.cap=kind,lib,ret,c
        shape=16+packets.payload_size(kind,c.d)+(torch.zeros_like(c.count) if ret else 3*c.count)
        self.shape=shape;plan=c.routes.clone();plan[:,3]=shape.cumsum(0)-shape
        self.plan=put(plan);self.nbytes=int(shape.sum())
        self.wire=alloc(self.nbytes,torch.uint8);self.row=alloc(c.n)
        self.out=alloc((c.n,c.d));self.sp=put(torch.tensor([c.d,IDS[kind],ret,c.layer],dtype=torch.int32))
        self.signs=put(codec.signs(c.d));self.grid=dict(threads=(c.d,c.n),group_size=(128,1))
    def pack(self,x):
        c=self.cap
        self.lib.header8(self.plan,c.gpu_ids,c.gpu_gates,self.wire,self.sp,threads=c.n)
        if self.kind=="nv4":self.lib.row8(x,self.row,self.sp,threads=c.n*32,group_size=32)
        self.lib.encode8(x,self.plan,self.row,self.signs,self.wire,self.sp,**self.grid)
    def decode(self):
        self.lib.decode8(self.wire,self.plan,self.signs,self.out,self.sp,**self.grid)
        return self.out

class Predict:
    def __init__(self,c,route,lib):
        self.lib,self.c,self.route=lib,c,route
        path=weight_path(c.model,c.layer)
        if route:path=path.parent.parent/"mean"/path.name
        self.path=path
        w=load_file(str(path));self.b=put(w["b"])
        self.out=alloc((c.n,c.d))
        self.p=put(torch.tensor([c.d,8,c.layer,c.n,c.t,0,0,32],dtype=torch.int32))
        if not route:
            self.v,self.u,self.C=put(w["V"].float()),put(w["U"].float()),put(w["C"])
            self.z,self.mix=alloc((c.n,32)),alloc((c.n,32))
            self.which=put(torch.arange(c.n,dtype=torch.int32))
    def run(self,x,e,g):
        c=self.c
        if self.route:self.out.zero_()
        else:
            torch.mm(x,self.v,out=self.z)
            self.lib.sorted_mix7(self.z,self.which,e,g,self.C,self.mix,threads=c.n*32,group_size=32)
            torch.mm(self.mix,self.u,out=self.out)
        self.lib.bias6(self.out,e,g,self.b,self.p,threads=(c.d,c.n),group_size=(64,1))
        return self.out

class Program:
    def __init__(self,c,spec,lib):
        self.c,self.spec,self.lib=c,spec,lib
        self.dispatch=Packet(c,spec["dispatch"],False,lib)
        self.ret=Packet(c,spec["return"],True,lib)
        self.active=int(bool(spec["pred"]))+2*int(spec["feedback"])
        self.x=alloc((c.n,c.d));self.innov=alloc((c.n,c.d))
        self.side_ids=alloc((c.n,8),torch.int32);self.side_gates=alloc((c.n,8),torch.bfloat16)
        self.out=alloc((c.t,c.d),torch.bfloat16)
        self.history=alloc((c.t*7,c.d) if spec["feedback"] else (1,),torch.int8)
        self.scales=alloc((c.t*7,c.d//64) if spec["feedback"] else (1,),torch.float16)
        self.grid=dict(threads=(c.d,c.n),group_size=(128,1))
        self.clear()
        if spec["pred"]:
            self.mirror=Packet(c,spec["dispatch"],False,lib)
            self.sender,self.owner=[Predict(c,spec["pred"]=="route",lib) for _ in range(2)]
        self.sp=self.hp=self.x
    def clear(self):
        self.history.zero_();self.scales.zero_()
    def run(self):
        c=self.c;lib=self.lib
        lib.operand8(c.gpu_h,self.dispatch.plan,self.x,c.d,**self.grid)
        self.dispatch.pack(self.x)
        dx=self.dispatch.decode()
        lib.read_fields8(self.dispatch.plan,self.dispatch.wire,self.side_ids,self.side_gates,threads=c.n)
        if self.spec["pred"]:
            self.mirror.pack(self.x);mx=self.mirror.decode()
            self.sp=self.sender.run(dx,self.side_ids,self.side_gates)
            self.hp=self.owner.run(mx,c.gpu_ids,c.gpu_gates)
        lib.innovation8(c.gpu_y,self.sp,self.history,self.scales,self.ret.plan,self.innov,c.d,self.active,**self.grid)
        self.ret.pack(self.innov);q=self.ret.decode()
        if self.spec["feedback"]:lib.state8(self.innov,q,self.ret.plan,self.history,self.scales,c.d,**self.grid)
        lib.combine8(c.gpu_incoming,c.gpu_local,q,self.hp,self.out,c.d,int(bool(self.spec["pred"])),
                     threads=(c.d,c.t),group_size=(128,1))
        return self.out

# Use the authoritative Phase 8 list without colliding with the legacy module named live.
import importlib.util
_loader=importlib.util.spec_from_file_location("metal8_live_reference",ROOT/"phase8/codec/live.py")
_live=importlib.util.module_from_spec(_loader);sys.modules[_loader.name]=_live;_loader.loader.exec_module(_live)
baselines=_live.baselines
