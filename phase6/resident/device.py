"""Direct Torch MPS buffers, an independent sender input, and live GPU-built return plans."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import sys
from time import perf_counter

import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"phase5"/"metal"
sys.path.insert(0,str(OLD))
from cases import ARMS,model_weights,parts4,codec

def source_hashes():
    files=[OLD/"codec.metal",HERE/"device.metal",HERE/"device.py"]
    return {str(p.relative_to(HERE.parents[1])):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

@lru_cache(None)
def shaders():
    # The installed Torch shader interface binds an MPS tensor and launches on its current stream.
    return torch.mps.compile_shader((OLD/"codec.metal").read_text()+'\n'+(HERE/"device.metal").read_text())

def launch(name,args,grid,group):
    getattr(shaders(),name)(*args,threads=grid,group_size=group)

def stats(x):
    return dict(p50=float(np.median(x)),p95=float(np.quantile(x,.95)),raw=[float(a) for a in x])

class Parameters:
    def __init__(self,model,layers):
        self.model=model;self.by_layer={};self.installed_bytes=0;self.gemm_bytes=0
        for l in layers:
            w=model_weights(model,l)
            self.by_layer[l]=[]
            for _ in range(2):
                repl={k:w[k].to('mps') for k in ('V','C','U','b')}
                self.installed_bytes+=sum(t.nbytes for t in repl.values())
                self.by_layer[l].append(repl)
        self.lookup=codec.levels(ARMS["rotated2"]).to('mps');self.signs=codec.signs(1024 if model=="granite" else 2048).to('mps')
    def prepare_gemm(self):
        for replicas in self.by_layer.values():
            for w in replicas:
                if 'V32' not in w:
                    w['V32']=w['V'].float();w['U32']=w['U'].float();self.gemm_bytes+=w['V32'].nbytes+w['U32'].nbytes

class BufferSet:
    """An 8-rank fixed shape avoids a per-layer active-count readback. Empty rows are scratch."""
    def __init__(self,t,d,name,layers,m=None):
        self.t,self.d,self.m=t,d,t*7 if m is None else m
        self.name=name;self.bufs={};self.stride=sum(parts4(ARMS[name],d))
        self.predictive=name.startswith("shared32")
        m=self.m
        def allocate(k,sh,dt):
            x=torch.empty(sh,device='mps',dtype=dt);self.bufs[k]=x;return x
        bf=torch.bfloat16;fp=torch.float32;it=torch.int32
        for k,sh,dt in [('rt',(m,4),it),('table',(t,8),it),('id',(m,8),it),('gate',(m,8),bf),
                         ('inv',(8*t,),it),('y',(m,d),bf),('local',(t,d),bf),('out',(t,d),bf),
                         ('wire',(m,self.stride),torch.uint8),('stub',(4,),fp)]:
            allocate(k,sh,dt)
        self.prm={l:torch.tensor([d,8,l,m,t,self.stride,t*7,32],dtype=it,device='mps') for l in layers}
        if self.predictive:
            for k,sh,dt in [('hs',(m,d),bf),('idS',(m,8),it),('gateS',(m,8),bf),('which',(m,),it),
                             ('sx',(m,32),fp),('hx',(t,32),fp),('sz',(m,32),fp),('hz',(m,32),fp),
                             ('sp',(m,d),fp),('hp',(m,d),fp),('sumz',(t,32),fp)]:
                allocate(k,sh,dt)
            self.bufs['seq']=torch.arange(m,dtype=it,device='mps')
        n=t*7 if name=='shared32_single' else 0
        allocate('mem',max(4,n*d),torch.int8)
        allocate('sc',max(4,n*d//64),torch.float16)
        self.reset()
    def prepare_gemm(self):
        for key,shape in (('sinput32',(self.m,self.d)),('hinput32',(self.t,self.d))):
            if key not in self.bufs:self.bufs[key]=torch.empty(shape,dtype=torch.float32,device='mps')
    def reset(self):
        self.bufs['mem'].zero_();self.bufs['sc'].zero_()
    def hot_bytes(self):
        return sum(b.nbytes for b in self.bufs.values())+sum(b.nbytes for b in self.prm.values())
    def plan(self,order,experts,gates,sorted_y,h,l,E):
        b=self.bufs;t,d,m=self.t,self.d,self.m
        if m!=7*t:raise ValueError("Dense routing capacity required for a live forward")
        p=self.prm[l]
        launch('inv6',[order,b['inv']],8*t,min(32,8*t))
        launch('plan6',[experts,gates,b['rt'],b['table'],b['id'],b['gate'],E],t*8,min(t*8,32))
        launch('group6',[experts,b['inv'],sorted_y,b['y'],b['local'],p,E],(d,t*8),(64,1))
        if self.predictive:
            launch('copy_dispatch6',[h,b['rt'],b['hs'],p],(d,m),(64,1))
            b['idS'].copy_(b['id']);b['gateS'].copy_(b['gate'])
            launch('gather_x6',[b['rt'],b['which']],m,min(m,32))
    def stages(self,h,l,weights,mode):
        """Yield each exact stage so the same implementation drives component and end-to-end timings."""
        b=self.bufs;d,t,m=self.d,self.t,self.m;p=self.prm[l];stub=b['stub'];pred=self.predictive
        denom=weights.lookup;sign=weights.signs
        def k(n,args,grid,sz):return lambda:launch(n,args,grid,sz)
        if pred:
            for endpoint,(x,w,ix,ids,g,xbuf,zbuf,pbuf) in enumerate([
                (b['hs'],weights.by_layer[l][0],b['seq'],b['idS'],b['gateS'],b['sx'],b['sz'],b['sp']),
                (h,weights.by_layer[l][1],b['which'],b['id'],b['gate'],b['hx'],b['hz'],b['hp'])]):
                tag=('sender','owner')[endpoint]
                if mode=='gemm_rank':
                    self.prepare_gemm()
                    xf=b[('sinput32','hinput32')[endpoint]]
                    yield tag+'_cast_input',lambda x=x,xf=xf:xf.copy_(x)
                    yield tag+'_input',lambda xf=xf,w=w,xb=xbuf:torch.mm(xf,w['V32'],out=xb)
                else:
                    yield (tag+'_input'),k('project',[x,w['V'],xbuf,p],(len(x)*256,),256)
                yield tag+'_mix',k('mix_latent',[xbuf,ix,ids,g,w['C'],zbuf,p],m*32,32)
                if endpoint==0 and mode=='gemm_rank':
                    yield tag+'_expand_gemm',lambda z=zbuf,w=w,out=pbuf:torch.mm(z,w['U32'],out=out)
                    yield tag+'_bias',k('bias6',[pbuf,ids,g,w['b'],p],(d,m),(64,1))
                elif endpoint==0 or mode=='same':
                    yield tag+'_expand',k('expand_pred',[zbuf,ids,g,w['U'],w['b'],pbuf,p],(d,m),(64,1))
        yield 'encode',k('send6_'+self.name,[b['y'],b.get('sp',stub),b['rt'],b['wire'],b['mem'],b['sc'],denom,sign,p],(d,m),(64,1))
        if pred and mode!='same':
            w=weights.by_layer[l][1]
            yield 'owner_sum',k('reduce_z6',[b['hz'],b['table'],b['table'],b['wire'],b['sumz'],p],(32,t),(32,1))
            yield 'combine',k('finish6',[b['wire'],b['table'],b['table'],b['local'],b['out'],b['sumz'],b['id'],b['gate'],w['U'],w['b'],p],(d,t),(64,1))
        else:
            yield 'combine',k('combine_'+self.name,[b['wire'],b.get('hp',stub),b['table'],b['local'],stub,b['out'],denom,sign,p],(d,t),(64,1))
    def forward(self,h,l,w,mode):
        for _,fn in self.stages(h,l,w,mode):fn()
        return self.bufs['out']
