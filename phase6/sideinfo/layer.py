"""Live expert computation from decoded dispatch records; histories belong to the forward."""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
import numpy as np
import torch
from shared import P4
from protocol import dispatch,encode,decode
from routefit import factors,predict,projects
from study4 import grouped,rotated,fitted,single,cr
from communication import route
from wire4 import encode4,decode4
from common import Store
from prediction_api import weights,predict_endpoint
import codec

@dataclass(frozen=True)
class Config:
    name:str
    dispatch:str='bf16'
    returns:str='grouped'
    predictor:str=''
    home:str='match'
    both_bf16:bool=False

ARMS=[Config('native'),Config('bf16_grouped'),Config('bf16_rotated',returns='rotated'),
      Config('bf16_fitted',returns='fitted'),Config('bf16_cr',returns='cr'),
      Config('bf16_shared32_plain',returns='fitted',predictor='shared32'),
      Config('bf16_shared32_single',returns='single',predictor='shared32'),
      Config('fp8_grouped','fp8'),Config('fp8_fp8','fp8','fp8'),
      Config('fp8_rotated','fp8','rotated'),Config('fp8_cr','fp8','cr'),
      Config('fp8_shared32_single','fp8','single','shared32'),
      Config('fp8_original_home','fp8','single','shared32','original'),
      Config('bf16_home_bf16_products',returns='single',predictor='shared32',home='bf16'),
      Config('bf16_both_bf16_products',returns='single',predictor='shared32',both_bf16=True),
      Config('bf16_home_reverse',returns='single',predictor='shared32',home='reverse'),
      Config('bf16_home_injected',returns='single',predictor='shared32',home='injected'),
      *[Config('bf16_'+r,returns='fitted',predictor=r) for r in ('route','paid','oracle')]]
CODECS={'grouped':grouped,'rotated':rotated,'fitted':fitted,'cr':cr(fitted),'single':single(fitted,.3)}

def alternative(fields,w,mode):
    x,ids,g,s=fields;dt=torch.bfloat16 if mode=='bf16' else torch.float32
    def product(x,A):
        if mode=='reverse':return x.flip((-1,)).float()@A.flip((0,)).float()
        return x.to(dt)@A.to(dt)
    z=product(x,w['V']);u=torch.zeros(len(x),z.shape[1])
    b=torch.zeros(len(x),x.shape[1])
    for j in range(ids.shape[1]):b+=w['b'][ids[:,j]].float()*g[:,j,None].float()
    for e in ids.unique().tolist():
        i,j=torch.where(ids==e)
        u[i]+=product(z[i],w['C'][e]).float()*g[i,j,None].float()
    return b+product(u,w['U']).float()

def make_predictions(cfg,buckets,hidden,logits,keys,layer):
    width=hidden.shape[1];sp=torch.zeros(len(keys),width);hp=torch.zeros_like(sp)
    if not cfg.predictor:return sp,hp
    side=cfg.predictor!='shared32'
    w=factors(layer) if side else weights('shared32',layer)
    for b in buckets:
        for ishome,fields in [(False,b.sender),(True,b.owner)]:
            x,e,g,s,extra=fields
            if side:
                # This is the sole nondeployable side channel; it is excluded from rate comparisons.
                f=logits[keys[b.keys]//8].clone() if cfg.predictor=='oracle' else extra
                p=predict(cfg.predictor,e,g,f,w)
            else:
                if ishome and cfg.home=='original':x=hidden[keys[b.keys]//8]
                args=(x,e,g,s)
                if cfg.both_bf16 or (ishome and cfg.home in ('bf16','reverse')):
                    p=alternative(args,w,'bf16' if cfg.both_bf16 else cfg.home)
                else:p=predict_endpoint(args,w,8)
                if ishome and cfg.home=='injected':
                    # Fixed ratio injection is independent of y and never feeds the sender.
                    sign=1.-2.*((torch.arange(width)[None,:]+keys[b.keys,None]+layer)%2)
                    p=p+sign*(.1*p.square().mean(1,keepdim=True).sqrt())
            (hp if ishome else sp)[b.keys]=p
    if cfg.home=='match' and not torch.equal(sp,hp):raise RuntimeError('Independent predictions disagree')
    return sp,hp

class Forward:
    def __init__(self,cfg,mask):
        self.cfg=cfg;self.mask=mask;self.ids=[];self.layers=[];self.store=None

    def run(self,block,h):
        cfg=self.cfg;flat=h.flatten(0,1);nt,width=flat.shape;nexperts=len(block.experts);layer=len(self.ids)
        logits=block.gate(flat);gates,ids=route(block,logits,h.dtype);self.ids.append(ids.byte())
        valid=torch.where(self.mask.flatten())[0];owners=ids[valid]//(nexperts//8)
        active=(valid[:,None]*8+owners).flatten().unique(sorted=True);row=active//8;s=active%8
        remote=torch.where(s!=row%8)[0];local=torch.where(s==row%8)[0]
        latent=projects(logits,factors(layer)) if cfg.predictor=='paid' else None
        keys=active[remote]
        buckets,rx,er,gr,sizes,clock=dispatch(flat,ids,gates,active,remote,nexperts,layer,cfg.dispatch,latent)
        # Separate sender-local queues. One home retains its own BF16 activation.
        x=torch.empty(len(active),width,dtype=h.dtype);x[remote]=rx;x[local]=flat[row[local]]
        E=torch.full((len(active),8),-1,dtype=torch.long);G=torch.zeros(len(active),8,dtype=h.dtype);E[remote]=er;G[remote]=gr
        locrows=row[local];locids=ids[locrows];locmask=locids//(nexperts//8)==s[local,None]
        a,b=torch.where(locmask);pos=(locmask.cumsum(dim=1)-1)[a,b]
        E[local[a],pos]=locids[a,b];G[local[a],pos]=gates[locrows[a],b]
        gc=torch.zeros(len(active),width)
        # Native expert and BF16 gate multiplication on the actual sender's decoded inputs.
        # Owner-specific input rows are already disjoint. Only same-owner experts read these rows.
        # Preserve original in-group order for the final FP32 sum independently of expert loop order.
        groups,slots=torch.where(E>=0)
        weighted=torch.empty(len(groups),width,dtype=h.dtype);exp=E[groups,slots]
        for e,expert in enumerate(block.experts):
            loc=torch.where(exp==e)[0]
            if len(loc):
                sel=groups[loc];weighted[loc]=expert(x[sel])*G[sel,slots[loc],None]
        gc.index_add_(0,groups,weighted.float());gc=gc.bfloat16().float()
        t=perf_counter();sp,hp=make_predictions(cfg,buckets,flat,logits,keys,layer);clock['predict_s']=perf_counter()-t
        name=cfg.returns;arm=CODECS.get(name);y=gc[remote];out=[];sizes_out=[];innov=[]
        if name in ('cr','single') and self.store is None:self.store=Store('q8',nt,8,width)
        for i in range(0,len(keys),128):
            ix=slice(i,i+128);k=keys[ix];original=y[ix]
            hist=self.store.get(k) if self.store else 0.
            u=original-sp[ix]+(arm.gain*hist if self.store else 0.)
            if name=='fp8':
                empty=gates[:len(k),:0] if len(k)<=len(gates) else torch.empty(len(k),0,dtype=h.dtype)
                wire=encode(u.bfloat16(),empty.long(),empty,empty,k//8,k%8,layer,'fp8',True)
                got,peer,q,*_=decode(wire,layer,width,nexperts,True)
                assert torch.equal(got,k//8) and torch.equal(peer,k%8)
                q=q.float()
            else:
                wire=encode4(u,arm,k//8,k%8,layer)
                hdr=wire[:,:16].copy().view(codec.HEAD).reshape(-1)
                assert np.array_equal(hdr['token'],(k//8).numpy()) and np.array_equal(hdr['sender'],(k%8).numpy()) and (hdr['layer']==layer).all()
                q=decode4(wire,arm,width,layer).float()
            if self.store:
                beta=.3 if name=='single' else 0.
                self.store.put(k,beta*hist+(1.-beta)*(u-q))
            out.append(q+hp[ix]);sizes_out.append(torch.full((len(k),),wire.shape[1],dtype=torch.int64));innov.append((u-q).square().sum(1))
        yhat=torch.cat(out) if out else y.clone();gc[remote]=yhat
        def per(z):return torch.bincount((keys//8)//self.mask.shape[1],weights=z.double(),minlength=self.mask.shape[0]).tolist()
        self.layers.append(dict(dispatch_bytes=per(sizes),return_bytes=per(torch.cat(sizes_out) if sizes_out else sizes),messages=per(torch.ones(len(keys))),
            signal_sse=per(y.square().sum(1)),prediction_sse=per((y-sp).square().sum(1)),quantization_sse=per(torch.cat(innov) if innov else sizes),
            mismatch_sse=per((hp-sp).square().sum(1)),return_error_sse=per((yhat-y).square().sum(1)),
            prediction_signal_sse=per(sp.square().sum(1)),private_state_bytes=self.store.nbytes if self.store else 0,
            clocks=clock))
        combined=torch.zeros(nt,width).index_add_(0,row,gc).bfloat16()
        return combined.reshape_as(h),logits
