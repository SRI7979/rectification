"""Resident Metal buffers and timed command buffers using the public native API."""
from pathlib import Path
from ctypes import (CDLL, Structure, c_int, c_double, c_uint, c_void_p, c_size_t,
                    c_char, c_char_p, POINTER, sizeof)
import hashlib
import subprocess
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent

class Step(Structure):
    _fields_=[("name",c_char*64),("ids",c_int*20),("count",c_int),("gx",c_int),
              ("gy",c_int),("threads",c_int),("args",c_uint*8)]

def step(name,buffers,grid,params):
    s=Step();s.name=name.encode();s.count=len(buffers);s.ids[:s.count]=buffers
    s.gx,s.gy,s.threads=grid;s.args[:]=params
    return s

class Device:
    def __init__(self):
        src=HERE/"runtime.mm"
        key=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        so=Path(tempfile.gettempdir())/f"rectification-metal-{key}.dylib"
        if not so.exists():
            with tempfile.NamedTemporaryFile(dir=so.parent) as out:
                subprocess.run(["xcrun","clang++","-fobjc-arc","-std=c++17","-O2","-dynamiclib","-framework","Foundation","-framework","Metal",str(src),"-o",out.name],check=True)
                so.write_bytes(Path(out.name).read_bytes())
        self.lib=l=CDLL(str(so))
        for name,result,args in [
                ("open",c_void_p,[c_char_p]),("close",None,[c_void_p]),("error",c_char_p,[]),("info",c_char_p,[c_void_p]),
                ("buffer",c_int,[c_void_p,c_size_t,c_void_p]),("free",None,[c_void_p,c_int]),
                ("copy",c_int,[c_void_p,c_int,c_void_p,c_size_t]),
                ("run",c_int,[c_void_p,POINTER(Step),c_int,c_int,c_void_p,c_void_p])]:
            f=getattr(l,"rl_"+name);f.restype=result;f.argtypes=args
        self.ctx=l.rl_open((HERE/"codec.metal").read_bytes())
        if not self.ctx:raise RuntimeError(l.rl_error().decode())
        self.buffers={}
    def buf(self,value):
        if isinstance(value,int):n,ptr=value,None
        else:
            value=np.ascontiguousarray(value);n,ptr=value.nbytes,value.ctypes.data
        k=self.lib.rl_buffer(self.ctx,n,ptr)
        if k<0:raise RuntimeError(self.lib.rl_error().decode())
        self.buffers[k]=n
        return k
    def read(self,k,shape,dtype):
        a=np.empty(shape,dtype)
        if self.lib.rl_copy(self.ctx,k,a.ctypes.data,a.nbytes):raise RuntimeError("invalid Metal read")
        return a
    def release(self,keys):
        for k in keys:
            self.lib.rl_free(self.ctx,k);del self.buffers[k]
    def run(self,seq,count=1):
        gpu=np.empty(count);wall=np.empty(count)
        if self.lib.rl_run(self.ctx,(Step*len(seq))(*seq),len(seq),count,gpu.ctypes.data,wall.ctypes.data):
            raise RuntimeError(self.lib.rl_error().decode())
        return gpu,wall
    def close(self):
        if self.ctx:self.lib.rl_close(self.ctx);self.ctx=None
if __name__=="__main__":
    d=Device();print(d.lib.rl_info(d.ctx).decode());d.close()
