"""Fit-only static frequency models, scalar rANS round trips, and exact packet charges."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
MODES=("ordinary_fit","predict_fit","ordinary_fixed","predict_fixed")


def frequencies(counts):
    scaled=counts.astype(np.float64)*(1008/counts.sum())
    base=np.floor(scaled).astype(np.int64)
    left=int(1008-base.sum())
    base[np.argsort(-(scaled-base),kind="stable")[:left]]+=1
    freq=(base+1).astype(np.uint16)
    assert freq.sum()==1024 and freq.min()>=1
    return freq


def compile_reference():
    src=HERE/"rans.cpp"
    library=Path(tempfile.gettempdir())/("phase8-rans-"+hashlib.sha256(src.read_bytes()).hexdigest()[:16]+".so")
    if not library.is_file():
        with tempfile.TemporaryDirectory(dir=library.parent) as temp:
            target=Path(temp)/"rans.so"
            subprocess.run(["c++","-std=c++17","-shared","-fPIC","-O2",str(src),"-o",str(target)],check=True)
            target.replace(library)
    func=ctypes.CDLL(str(library)).encode_verify
    def arr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags="C_CONTIGUOUS")
    func.argtypes=[arr(np.uint8),ctypes.c_int,ctypes.c_int,arr(np.uint16),arr(np.uint32)]
    func.restype=ctypes.c_int
    return func


def stream_sizes(codes,fit_counts,func):
    codes=np.ascontiguousarray(codes);freq=frequencies(fit_counts)
    n,w=codes.shape
    size=np.empty(n,dtype=np.uint32)
    rc=func(codes,n,w,freq,size)
    if rc: raise RuntimeError(f"rANS round trip failed ({rc})")
    return size,freq


def fixed_quant(u,step):
    idx=(u/step).round()
    sat=(idx < -8) | (idx > 7)
    val=idx.clamp_(-8,7)
    return (val+8).byte().numpy(),val*step,int(sat.sum())


def calibrate(u):
    rms=float(u.square().mean(dtype=torch.float64).sqrt())
    options=[np.float32(max(rms*s,1.e-30)) for s in np.linspace(.125,1.125,33)]
    def mse(step):
        return float((u-fixed_quant(u,float(step))[1]).square().sum(dtype=torch.float64))
    return float(min(options,key=lambda s:(mse(s),s)))


def count(codes): return np.bincount(codes.ravel(),minlength=16)


def measure(fit_counts,codes,mode,func,dispatch,forwards=3):
    n,width=codes.shape
    sizes,freq=stream_sizes(codes,fit_counts,func)
    counts=count(codes)
    p=counts/counts.sum()
    prob=freq.astype(np.float64)/1024.
    nz=p>0
    fitted=mode.endswith("_fit")
    params=4*(width//64) if fitted else 0
    bare=sizes.astype(np.int64)+16+params+4
    fields={"header":n*16,"length":n*4,"state":n*4,"renormalization":int(sizes.sum())-4*n,
            "padding":int(((-bare)%4).sum()),"group_parameters":params*n,
            "table":56*forwards*(32+(0 if fitted else 4))}
    stored_return=sum(fields.values())
    base_return=n*(16+width//2+4*(width//64))
    records=dict(messages=n,width=width,symbols=int(counts.sum()),fit_counts=fit_counts.tolist(),
                 dev_counts=counts.tolist(),freq=freq.tolist(),entropy_bits=float(-np.sum(p[nz]*np.log2(p[nz]))),
                 fitted_crossentropy_bits=float(-np.sum(p[nz]*np.log2(prob[nz]))),dispatch=dispatch,
                 return_fitted_fixedwidth=base_return,rans_return=stored_return,return_fields=fields,
                 rans_total=dispatch+stored_return,fixedwidth_total=dispatch+base_return,
                 amortized_total=dispatch+stored_return-fields["table"],roundtrip_verified_symbols=int(counts.sum()))
    return records
