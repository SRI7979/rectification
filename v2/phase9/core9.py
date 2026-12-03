import ctypes,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
sys.path.insert(0,str(H.parent/'fp8_entropy'))
from analyze import groups,normalize
def read(p):return json.loads(p.read_text())
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));os.replace(tmp,p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def library():
    src=H/'wire.cpp';p=Path(tempfile.gettempdir())/('rect9-'+sha(src)[:16]+'.so')
    if not p.exists():subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',src,'-o',p],check=True)
    fun=ctypes.CDLL(str(p)).codec
    fun.argtypes=[ctypes.c_void_p,*([ctypes.c_int]*4),*([ctypes.c_void_p]*6)]
    return fun
class Codec:
    def __init__(self,m,g):
        self.group=g;self.fn=library()
        self.f=np.load(H/'tables'/f'{m}-{g}.npy')
        self.c=(self.f.cumsum(-1)-self.f).astype('uint16')
        shape=self.f.shape[:-1]+(4096,)
        self.lut=np.repeat(np.tile(np.arange(256,dtype='uint8'),self.f.size//256),self.f.ravel()).reshape(shape)
    def call(self,l,b,wire,width,decode=True,encoded=None):
        sizes=np.empty(len(wire),np.int32);out=np.empty_like(wire) if decode else None
        args=[v[l,b].ctypes.data for v in (self.f,self.c,self.lut)]
        rc=self.fn(wire.ctypes.data,len(wire),wire.shape[1],width,self.group,*args,sizes.ctypes.data,out.ctypes.data if decode else None,encoded.ctypes.data if encoded is not None else None)
        assert rc==0 and (out is None or np.array_equal(out,wire))
        return sizes,out
def tables(m,d,w):
    root=H/'tables';root.mkdir(exist_ok=True)
    counts=np.zeros((d,2,w//8,256),np.int64)
    for p in sorted((H/'captures'/m).glob('*.npz')):
        with np.load(p) as z:
            for l,b,wire,x in groups(z,w):
                for g in range(w//8):counts[l,b,g]+=np.bincount(x[:,8*g:8*g+8].ravel(),minlength=256)
    assert len(list((H/'captures'/m).glob('*.npz')))==24
    scores={}
    for g in (w,128,32,8):
        p=root/f'{m}-{g}.npy'
        h=counts.reshape(d,2,w//g,g//8,256).sum(3)
        f=np.stack([normalize(v,True) for v in h.reshape(-1,256)]).reshape(h.shape)
        with p.with_suffix('.tmp').open('wb') as fp:np.save(fp,f)
        os.replace(p.with_suffix('.tmp'),p)
        coder=Codec(m,g);scores[g]=[0,0]
        for file in sorted((H.parent/'fp8_entropy/captures'/m).glob('*.npz')):
            dest=root/m/str(g)/(file.stem+'.json')
            if not dest.exists():
                raw=coded=0
                with np.load(file) as z:
                    for l,b,wire,x in groups(z,w):
                        sizes,_=coder.call(l,b,wire,w)
                        raw+=wire.nbytes;coded+=int(sizes.sum())
                save(dest,[raw,coded])
            scores[g]=[a+b for a,b in zip(scores[g],read(dest))]
    best=min(scores,key=lambda g:(scores[g][1],-g))
    save(root/(m+'.json'),dict(best=best,scores=scores))
if __name__=='__main__':
    for spec in [('olmoe',16,2048),('granite',24,1024)]:tables(*spec)
