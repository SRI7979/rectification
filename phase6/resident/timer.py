"""Retain Metal command-buffer endpoints on Torch's current stream and read completed hardware timestamps."""
from ctypes import CDLL,c_void_p,c_double
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import hashlib
import subprocess
import tempfile
import torch
@lru_cache(None)
def library():
    root=Path(torch.__file__).parent
    src=Path(__file__).with_suffix('.mm');key=hashlib.sha256(src.read_bytes()+torch.__version__.encode()).hexdigest()[:16]
    so=Path(tempfile.gettempdir())/f'rect6timer-{key}.dylib'
    if not so.exists():
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'libtimer.dylib'
            subprocess.run(['xcrun','clang++','-fobjc-arc','-std=c++17','-O2','-dynamiclib','-framework','Foundation','-framework','Metal',
                '-framework','MetalPerformanceShaders','-I'+str(root/'include'),'-I'+str(root/'include/torch/csrc/api/include'),
                '-L'+str(root/'lib'),'-ltorch_cpu','-Wl,-rpath,'+str(root/'lib'),str(src),'-o',str(out)],check=True)
            so.write_bytes(out.read_bytes())
    lib=CDLL(str(so));lib.command6.restype=c_void_p;lib.span6.argtypes=[c_void_p,c_void_p];lib.span6.restype=c_double
    return lib
def timed(fn):
    lib=library();torch.mps.synchronize();start=perf_counter()
    first=lib.command6();fn();last=lib.command6();torch.mps.synchronize()
    us=lib.span6(first,last)
    if us<0:raise RuntimeError('GPU command-buffer timestamps unavailable')
    return us,(perf_counter()-start)*1e6
