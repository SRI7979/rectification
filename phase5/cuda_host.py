"""Local correctness runner for the CUDA source using a cooperative CPU block simulator."""
import ctypes
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import threading

import numpy as np
import torch
from cuda_codec import CudaCodec, HERE

BUILD = Path(os.environ.get("RECT_KERNEL_CACHE",Path.home()/".cache"/"rectification"/"phase5-kernels"))
# The simulator has process-global fiber contexts. Prevent overlapping host launches.
LOCK = threading.Lock()


class HostCodec(CudaCodec):
    def __init__(self,candidate,width,world,device="cpu",*,gain=None):
        self._configure(candidate,width,world,device,gain)
        if self.device.type != "cpu":
            raise ValueError("HostCodec is a CPU verification tool")
        paths = [HERE/"cuda"/name for name in ("host.cpp","host_ops.hpp","returns.cu")]
        compiler = shlex.split(os.environ.get("CXX","clang++"))
        version = subprocess.check_output(compiler+["--version"])
        key = hashlib.sha256(version+b"".join(p.read_bytes() for p in paths)).hexdigest()[:20]
        BUILD.mkdir(parents=True,exist_ok=True)
        path = BUILD/f"{key}-{self.spec.family}-{self.spec.banks}.so"
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=BUILD,delete=False) as tmp:
                target = Path(tmp.name)
            try:
                subprocess.run(compiler+["-std=c++17","-D_XOPEN_SOURCE=700",
                    "-Wno-deprecated-declarations","-fPIC","-shared","-O2","-ffp-contract=off",
                    f"-DRECT_FORMAT={self.spec.family}",f"-DRECT_BANKS={self.spec.banks}",
                    str(paths[0]),"-o",target],check=True)
                os.replace(target,path)
            finally:
                target.unlink(missing_ok=True)
        self.lib = ctypes.CDLL(str(path))

    def _launch(self,name,rows,args):
        if not rows:return
        fn = getattr(self.lib,"cpu_"+name.split("_")[0])
        params = [ctypes.c_int(rows)]
        for x in args:
            if torch.is_tensor(x):params.append(ctypes.c_void_p(x.data_ptr()))
            elif x is None:params.append(ctypes.c_void_p())
            elif isinstance(x,np.integer):params.append(ctypes.c_int(x))
            elif isinstance(x,np.floating):params.append(ctypes.c_float(x))
            else:raise TypeError(type(x))
        with LOCK:
            fn.restype = None
            fn(*params)
