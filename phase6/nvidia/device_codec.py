"""High-rate device specializations. Share the sealed state recurrence, pack ABI, and CUDA binding."""
from pathlib import Path
from dataclasses import dataclass
import ctypes,hashlib,os,subprocess,sys,tempfile
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];P5=ROOT/'phase5'
sys.path.insert(0,str(P5))
from cuda_codec import CudaCodec,Spec,SOURCE,normalize_device
from cuda_host import HostCodec

@dataclass(frozen=True)
class Mode:
    bits:int
    group:int
    rotation:int
    history:int=0
    predictive:bool=False
    beta:float=0.
    symmetric:bool=False

def definitions():
    modes={}
    for prefix,g,r,b,sym in [('wide',256,128,3,True),('p3',64,128,3,False),('fit3',32,0,3,False),('fit4',32,0,4,False)]:
        for suffix,banks,pred,beta in [('ordinary',0,False,0.),('cr',1,False,0.),('dual',2,False,0.),('stateless',0,True,0.),('single',1,True,.3)]:
            modes[prefix+'_'+suffix]=Mode(b,g,r,banks,pred,beta,sym)
    return modes
MODES=definitions()
def source(cfg):
    frozen=SOURCE.read_text()
    if hashlib.sha256(frozen.encode()).hexdigest()!='d6c05c15bc8c2005b59fddc0006b98eaed011529d93074ecad9fa7c3613c8720':
        raise RuntimeError('Unrecognized Phase 5 kernel')
    if cfg.symmetric:return frozen
    # Link unchanged device support and public entry points around the new group quantizer.
    prefix=frozen[:frozen.index('constexpr int bits =')]
    decl=f'constexpr int bits={cfg.bits}, group={cfg.group}, rotation={cfg.rotation};\n'
    primitives=frozen[frozen.index('DEVICE int payload'):frozen.index('DEVICE float quantize(')]
    body=(HERE/'fit.cuh').read_text()
    tail=frozen[frozen.index('DEVICE float inverse('):].replace('group==256?8:(group==16?4:5)','group==64?6:5')
    return prefix+decl+primitives+body+tail

def flags(cfg):
    return [f'-DRECT_FORMAT={3 if cfg.symmetric else 1}',f'-DRECT_BANKS={cfg.history}']

class Phase6Codec(CudaCodec):
    def setup(self,name,width,world,device):
        cfg=MODES[name];self._configure('fitted2',width,world,device,None)
        self.spec=Spec(3 if cfg.symmetric else 1,cfg.history,cfg.predictive,cfg.beta);self.candidate=name
        self.packet_bytes=16+width*cfg.bits//8+(2 if cfg.symmetric else 4)*(width//cfg.group)
        if cfg.rotation:
            s=2*np.random.default_rng(31009).integers(0,2,width,dtype=np.int32)-1
            self.signs=torch.tensor(s,device=device,dtype=torch.float32)
        return cfg
    def __init__(self,name,width,world,device='cuda'):
        cfg=self.setup(name,width,world,device)
        if self.device.type!='cuda':raise ValueError('CUDA device required')
        major,minor=torch.cuda.get_device_capability(self.device)
        if major<8:raise ValueError('SM80 or newer required')
        import cupy as cp
        self.cp=cp
        with cp.cuda.Device(self.device.index):
            opts=('--std=c++17','--fmad=false',f'--gpu-architecture=compute_{major}{minor}',*flags(cfg))
            self.module=cp.RawModule(code=source(cfg),options=opts,backend='nvrtc')
            self.funcs={n:self.module.get_function(n) for n in ('encode_returns','decode_returns','combine_returns')}

class Host6(Phase6Codec):
    _launch=HostCodec._launch
    def __init__(self,name,width,world,device='cpu'):
        cfg=self.setup(name,width,world,device)
        if self.device.type!='cpu':raise ValueError('Host reference requires CPU')
        native=P5/'cuda';text=source(cfg);cc=os.environ.get('CXX','clang++')
        wrapper=(native/'host.cpp').read_text();ops=(native/'host_ops.hpp').read_bytes()
        digest=hashlib.sha256(text.encode()+wrapper.encode()+ops+str(flags(cfg)).encode()+subprocess.check_output([cc,'--version'])).hexdigest()
        cache=Path(tempfile.gettempdir())/'rect6-cuda-host';cache.mkdir(exist_ok=True)
        dest=cache/(digest+'.so')
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=cache) as td:
                td=Path(td);(td/'returns.cu').write_text(text);(td/'host.cpp').write_text(wrapper);(td/'host_ops.hpp').write_bytes(ops)
                subprocess.run([cc,'-std=c++17','-D_XOPEN_SOURCE=700','-Wno-deprecated-declarations','-fPIC','-shared','-O2','-ffp-contract=off',*flags(cfg),str(td/'host.cpp'),'-o',str(td/'lib.so')],check=True)
                os.replace(td/'lib.so',dest)
        self.lib=ctypes.CDLL(str(dest))

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build_id():
    return {str(f.relative_to(ROOT)):sha(f) for f in (Path(__file__),HERE/'fit.cuh',HERE/'gate.py',SOURCE,P5/'cuda_codec.py')}
