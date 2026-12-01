"""Build resident two-endpoint workloads from real routed, weighted expert returns."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent))
from study import registry,P4
from wire4 import parts4
from prediction_api import dispatch_buckets
from safetensors.torch import load_file
import codec
import numpy as np
import torch
from backend import step

ARMS=registry()
def bits(t):return t.bfloat16().contiguous().view(torch.uint16).numpy()
def bf(a):return torch.from_numpy(a.copy()).view(torch.bfloat16).float()
def model_weights(model,l):
    root="granite_results" if model=="granite" else "prediction_results"
    return load_file(str(P4/root/"models/shared32"/f"{l:02}.safetensors"))
def trace(model,l=5):
    if model=="granite":
        p=Path.home()/"Library/Caches/rectification-phase5/algorithm-traces/granite/dev"/f"{l:02}.safetensors"
    else:
        p=Path.home()/"Library/Caches/rectification-phase4/pairs/dev/batch00"/f"{l:02}.safetensors"
    return load_file(str(p))
def grouping(h,ids,gates,weighted,nexperts,mask=None):
    t,d=h.shape
    if mask is None:mask=torch.ones(t,dtype=torch.bool)
    rows=torch.where(mask.flatten())[0];owners=ids[rows].long()//(nexperts//8)
    keys,inv=(rows[:,None]*8+owners).flatten().unique(sorted=True,return_inverse=True)
    sums=torch.zeros(len(keys),d).index_add_(0,inv,weighted[rows].flatten(0,1).float()).bfloat16()
    where=keys%8!=keys//8%8;local=torch.zeros(t,d,dtype=torch.bfloat16);local_rows=keys[~where]//8
    local[local_rows]=sums[~where]
    return dict(h=h,ids=ids,g=gates,keys=keys[where],y=sums[where],local=local,local_rows=local_rows,nexperts=nexperts)
def fixture(model,m,l=5):
    t=trace(model,l);e=64 if model=="olmoe" else 32
    # Reuse captured tokens with distinct ledger keys only in the throughput stress cases.
    count=min(m//3+8,m+1)
    while True:
        ix=torch.arange(count)%len(t["h"]);g=t["gates"][ix];ids=t["experts"][ix]
        f=grouping(t["h"][ix],ids,g,t["raw"][ix]*g[:,:,None],e)
        if len(f["keys"])>=m:break
        count*=2
    f["keys"],f["y"]=f["keys"][:m],f["y"][:m]
    n=int(f["keys"][-1]//8)+1
    for k in ("h","ids","g","local"):f[k]=f[k][:n]
    f["local_rows"]=f["local_rows"][f["local_rows"]<n]
    return f
class Case:
    def __init__(self,dev,name,f,model,layer,state=None,flags=None,weights=None):
        self.dev=dev;self.b=[];new=self.new
        self.name=name;a=ARMS[name];self.a=a
        t,d=f["h"].shape;m=len(f["keys"]);self.t,self.d,self.m=t,d,m
        self.stride=stride=sum(parts4(a,d));self.banks=banks=2 if a.method=="echo" else int(a.storage=="q8")
        row=f["keys"]//8;sender=f["keys"]%8;slot=row*7+sender-(sender>row%8).long()
        self.flags=torch.zeros(m,dtype=torch.int32) if flags is None else flags
        route=new(torch.stack([row,sender,slot,self.flags],1).int().numpy());self.route=route
        tile=256 if a.bits==3 else 64
        prm=(d,8,layer,m,t,stride,t*7,32);self.prm=prm
        self.wire=new(m*stride);self.restored=new(m*d*4);self.output=new(t*d*2)
        self.gather=np.full((t,8),-1,np.int32)
        self.gather[f["local_rows"],f["local_rows"]%8]=-2
        self.gather[row.numpy(),sender.numpy()]=np.arange(m)
        self.y=new(bits(f["y"]));self.table=new(self.gather);local=new(bits(f["local"]))
        if state is None:self.state=(new(max(4,banks*7*t*d)),new(max(4,banks*7*t*d//32)))
        else:self.state=state
        self.state_bytes=banks*7*t*(d+d//32)
        book=new(codec.levels(ARMS["rotated2"]).numpy());sign=new(codec.signs(d).numpy())
        self.sender=[];self.home=[];self.predictors=[];self.predweight_bytes=0
        if a.prediction:
            w=weights if weights is not None else model_weights(model,layer)
            self.predweight_bytes=sum(v.nbytes for v in w.values())
            sent_h=torch.empty((m,d),dtype=torch.bfloat16)
            fields=[]
            for _ in range(2):
                fields.append((torch.full((m,8),-1,dtype=torch.int32),torch.zeros(m,8,dtype=torch.bfloat16)))
            for use,home,sent,_ in dispatch_buckets(f["h"],f["g"],f["ids"],f["keys"],8,f["nexperts"],layer,"bf16"):
                sent_h[use]=sent[0]
                for (idx,coeff),data in zip(fields,(sent,home)):
                    k=data[1].shape[1];idx[use,:k]=data[1].int();coeff[use,:k]=data[2]
            for h,which,(idx,coeff),stages in zip((sent_h,f["h"]),(torch.arange(m),row),fields,(self.sender,self.home)):
                hbuf=new(bits(h));ix=new(which.int().numpy());idbuf=new(idx.numpy());g=new(bits(coeff))
                V,C,U,b=[new(bits(w[k])) for k in ("V","C","U","b")]
                x=new(len(h)*32*4);z=new(m*32*4);pred=new(m*d*4);self.predictors.append(pred)
                stages.extend([step("project",[hbuf,V,x],(len(h),1,256),prm),
                    step("mix_latent",[x,ix,idbuf,g,C,z],(m,1,32),prm),
                    step("expand_pred",[z,idbuf,g,U,b,pred],(d//64,m,64),prm)])
        else:self.predictors=[new(4)]*2
        self.enc=[step("encode_"+name,[self.y,self.predictors[0],route,self.wire,*self.state,book,sign],(d//tile,m,tile),prm)]
        bufs=[self.wire,self.predictors[1],self.table,local,self.restored,self.output,book,sign]
        self.dec=[step("decode_"+name,bufs,(d//tile,m,tile),prm)]
        self.combine=[step("combine_"+name,bufs,(d//tile,t,tile),prm)]
        self.path=self.sender+self.home+self.enc+self.combine
    def new(self,x):
        k=self.dev.buf(x);self.b.append(k);return k
    def close(self):self.dev.release(self.b)
