"""Frozen wire codec. CuPy launches CUDA C++ on PyTorch's active device stream."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "cuda" / "returns.cu"
BOOK = HERE.parent / "phase3" / "results" / "calibrated.json"


@dataclass(frozen=True)
class Spec:
    family: int
    banks: int = 0
    predictive: bool = False
    beta: float = 0.0


SPECS = {
    "grouped_bf16": Spec(0),
    "fitted2": Spec(1),
    "rotated2": Spec(2),
    "phase3_cr": Spec(1,1),
    "rotated_dual": Spec(2,2),
    "shared32_plain": Spec(1,predictive=True),
    "shared32_single": Spec(1,1,True,.3),
    "shared32_cr": Spec(1,1,True),
    "wide3_cr": Spec(3,1),
    "wide3_plain": Spec(3),
}


class State:
    def __init__(self, codec, capacity):
        if capacity < 0:raise ValueError("Negative sender capacity")
        self.codec = codec
        self.capacity = int(capacity)
        self.arrays = []
        for _ in range(codec.spec.banks):
            self.arrays.extend([
                torch.zeros((capacity,codec.width),dtype=torch.int8,device=codec.device),
                torch.zeros((capacity,codec.width//64),dtype=torch.float16,device=codec.device)
            ])

    @property
    def nbytes(self):
        return sum(t.numel()*t.element_size() for t in self.arrays)

    def reset(self):
        for tensor in self.arrays:tensor.zero_()


def normalize_device(device):
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda",torch.cuda.current_device())
    return dev


class CudaCodec:
    def __init__(self,candidate,width,world,device="cuda",*,gain=None):
        self._configure(candidate,width,world,device,gain)
        if self.device.type != "cuda":
            raise ValueError("CudaCodec requires a physical CUDA device")
        if torch.cuda.get_device_capability(self.device)[0] < 8:
            raise ValueError("This kernel uses native BF16 conversion on SM80 or newer")
        import cupy as cp
        self.cp = cp
        with cp.cuda.Device(self.device.index):
            opts = ("--std=c++17","--fmad=false",f"-DRECT_FORMAT={self.spec.family}",
                    f"-DRECT_BANKS={self.spec.banks}")
            self.module = cp.RawModule(code=SOURCE.read_text(),options=opts,backend="nvrtc")
            self.funcs = {name:self.module.get_function(name) for name in
                          ("encode_returns","decode_returns","combine_returns")}

    def _configure(self,candidate,width,world,device,gain):
        self.spec = SPECS[candidate]
        self.candidate = candidate
        self.width = int(width)
        self.world = int(world)
        if not 0 < width <= 65535 or width % 256 or not 2 <= world <= 65535:
            raise ValueError("width must be a positive multiple of 256 in uint16 and world >=2")
        self.device = normalize_device(device)
        self.gain = .75 if gain is None else float(gain)
        sizes = [16+2*width,16+width//4+4*(width//32),
                 16+width//4+2*(width//16),16+3*width//8+2*(width//256)]
        self.packet_bytes = sizes[self.spec.family]
        self.book = torch.tensor(json.loads(BOOK.read_text())["2/16/-32/lloyd"],dtype=torch.float32,
                                 device=self.device) if self.spec.family == 2 else None
        self.signs = None
        if self.spec.family == 3:
            rng = np.random.Generator(np.random.PCG64(31009))
            s = (2*rng.integers(0,2,width,dtype=np.int32)-1).astype(np.float32)
            self.signs = torch.as_tensor(s,device=self.device)

    def state(self,capacity):
        return State(self,capacity)

    def _tensor(self,x,shape,dtypes):
        if x is None or x.device != self.device or x.dtype not in dtypes or not x.is_contiguous() or tuple(x.shape)!=tuple(shape):
            raise ValueError(f"Expected a contiguous {shape} {dtypes} tensor on {self.device}")

    def _prediction(self,prediction,m):
        if self.spec.predictive:
            self._tensor(prediction,(m,self.width),(torch.float32,))
        elif prediction is not None:
            raise ValueError("This candidate has no predictor")

    def _launch(self,name,rows,args):
        if not rows:return
        if rows > 65535:raise ValueError("Chunk launches exceeding the CUDA grid's y limit")
        cp = self.cp
        with torch.cuda.device(self.device),cp.cuda.Device(self.device.index):
            with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
                # Raw byte views cover BF16 even on CuPy versions without BF16 dtype.
                # All device allocations remain owned by torch. DLPack aliases memory.
                params = tuple(cp.from_dlpack(x.detach().view(torch.uint8)) if torch.is_tensor(x)
                               else (np.uint64(0) if x is None else x) for x in args)
                self.funcs[name]((self.width//256,rows),(256,),params)

    def validate_plan(self,tokens,senders,slots=None,state=None,flags=None):
        """Check values once when a route plan is created. This synchronizes CUDA."""
        if tokens.numel() != senders.numel():raise ValueError("Invalid route lengths")
        if tokens.numel() and (bool((tokens<0).any()) or bool(((senders<0)|(senders>=self.world)|(senders==tokens%self.world)).any())):
            raise ValueError("Invalid remote route")
        if len(torch.unique(tokens.to(torch.int64)*self.world+senders))!=len(tokens):
            raise ValueError("Duplicate remote token/sender")
        if flags is not None and not bool(((flags==0)|(flags==4)|(flags==8)).all()):
            raise ValueError("Unknown prediction flag")
        if self.spec.banks:
            if state is None or slots is None or len(torch.unique(slots))!=len(slots) or bool(((slots<0)|(slots>=state.capacity)).any()):
                raise ValueError("Missing, duplicate or out-of-range state slots")

    def encode(self,y,tokens,senders,layer,*,prediction=None,state=None,slots=None,flags=None,return_local=False):
        m,w = y.shape
        self._tensor(y,(m,self.width),(torch.float32,torch.bfloat16))
        self._tensor(tokens,(m,),(torch.int32,))
        self._tensor(senders,(m,),(torch.int32,))
        self._prediction(prediction,m)
        if flags is not None:
            if not self.spec.predictive:raise ValueError("Choice flags require a predictor")
            self._tensor(flags,(m,),(torch.uint8,))
        if not 0 <= layer <= 255:raise ValueError("Layer is outside header range")
        if state is not None and state.codec is not self:raise ValueError("Incompatible history")
        if self.spec.banks:
            if state is None:raise ValueError("Compensated encode requires a fresh forward state")
            self._tensor(slots,(m,),(torch.int32,))
        arrays = list(state.arrays) if state else []
        arrays += [None]*(4-len(arrays))
        wire = torch.empty((m,self.packet_bytes),dtype=torch.uint8,device=self.device)
        local = torch.empty((m,w),dtype=torch.float32,device=self.device) if return_local else None
        self._launch("encode_returns",m,(y,np.int32(y.dtype==torch.bfloat16),prediction,tokens,senders,
                    slots,flags,*arrays,np.int32(state.capacity if state else 0),np.int32(w),
                    np.int32(self.world),np.int32(layer),np.float32(self.gain),np.float32(self.spec.beta),
                    self.book,self.signs,wire,local))
        return (wire,local) if return_local else wire

    def decode(self,wire,*,prediction=None):
        m = wire.shape[0]
        self._tensor(wire,(m,self.packet_bytes),(torch.uint8,))
        self._prediction(prediction,m)
        out = torch.empty((m,self.width),dtype=torch.float32,device=self.device)
        self._launch("decode_returns",m,(wire,prediction,np.int32(self.width),self.book,self.signs,out))
        return out

    def combine(self,wire,packet_index,local,*,prediction=None,home_ids=None):
        m = wire.shape[0]
        n = local.shape[0]
        self._tensor(wire,(m,self.packet_bytes),(torch.uint8,))
        self._tensor(packet_index,(n,self.world),(torch.int32,))
        self._tensor(local,(n,self.width),(torch.bfloat16,))
        if home_ids is not None:self._tensor(home_ids,(n,),(torch.int32,))
        self._prediction(prediction,m)
        out = torch.empty_like(local)
        self._launch("combine_returns",n,(wire,packet_index,local,home_ids,prediction,np.int32(m),
                     np.int32(self.width),np.int32(self.world),self.book,self.signs,out))
        return out
