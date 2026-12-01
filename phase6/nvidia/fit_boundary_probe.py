"""Ablate fitted-parameter arithmetic and run a disjoint-layer implementation screen."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import fit_boundary as ordered
import rate_bench as rate
import device_codec as dc
import codec
from adapter import shared
from dist_runner import CpuCodec


def rotation(x, span, kind):
    if not span:return x
    signed=x*codec.signs(x.shape[1]);blocks=signed.reshape(-1,span)
    if kind=='dense':
        return (blocks@codec.basis(span)).reshape_as(x)
    if kind=='fp64':
        return (blocks.double()@codec.basis(span).double()).float().reshape_as(x)
    for level in range(span.bit_length()-1):
        a,b=blocks.reshape(-1,2,1<<level).unbind(1)
        blocks=torch.stack((a+b,a-b),1).reshape(-1,span)
    return (blocks*(span**-.5)).reshape_as(x)


def reduce_fit(x, mode):
    if mode=='dense':return x.sum(-1,keepdim=True)
    if mode=='fp64':return x.double().sum(-1,keepdim=True).float()
    if mode=='ordered':
        a=x.reshape(*x.shape[:-1],-1,4,8)
        partial=a[:,:,0].clone()
        if a.shape[2]==2:partial+=a[:,:,1]
        u=partial[:,:,0].clone()
        for k in range(1,4):u+=partial[:,:,k]
        h=u[:,:,:1].clone()
        for k in range(1,8):h+=u[:,:,k:k+1]
        return h
    while x.shape[-1]>1:x=x[...,::2]+x[...,1::2]
    return x


def stage(y,spec,transform,reduction):
    x=rotation(y,spec.rotation,transform).reshape(len(y),-1,spec.group)
    low=x.amin(-1,keepdim=True);step=(x.amax(-1,keepdim=True)-low)/((1<<spec.bits)-1)
    initial_float=(x-low)/step.clamp_min(1e-20)
    initial=initial_float.round().clamp(0,(1<<spec.bits)-1)
    center=reduce_fit(x,reduction)/spec.group;mean=reduce_fit(initial,reduction)/spec.group
    d=initial-mean;s=(reduce_fit((x-center)*d,reduction)/reduce_fit(d.square(),reduction).clamp_min(1.)).clamp_min(0.)
    s16=s.half();b=center-s16.float()*mean;b16=b.half()
    code=((x-b16.float())/s16.float().clamp_min(1e-20)).round().clamp(0,(1<<spec.bits)-1)
    return dict(initial_float=initial_float,initial=initial,s=s,s16=s16,b=b,b16=b16,code=code)


def describe(arch):
    width={'olmoe':2048,'granite':1024}[arch];frames,meta=rate.workload(width,2,torch.device('cpu'))
    n=meta['intersecting_real_pairs'];frames,meta=rate.workload(width,n,torch.device('cpu'))
    keys=(['p3_ordinary','shared32_p3_stateless'] if arch=='olmoe' else ['shared32_fit4_single'])
    records=[]
    for name in keys:
        spec=dc.MODES[rate.ARMS[name]];base=CpuCodec(name,width,8);state=base.state(n)
        for f in frames:
            pred=rate.predict(f,True) if spec.predictive else None
            u=f['y'].float()-(pred if pred is not None else 0)
            if spec.history:u+=.75*state.get(0,f['slots'].long())
            w=rate.send(base,f,pred,state)
            gold=stage(u,spec,'dense','dense');naive=stage(u,spec,'fast','tree')
            packed=codec.unpacked(w[:,16:16+width*spec.bits//8].numpy(),spec.bits)
            assert torch.equal(torch.from_numpy(packed),gold['code'].reshape(n,width))
            bad=torch.stack([(gold[k]!=naive[k]).any(-1) for k in ['code','s16','b16']]).any(0)
            index=torch.nonzero(bad)
            if not len(index):continue
            counts={}
            for rot,red in [('fast','tree'),('dense','tree'),('fast','dense'),('dense','dense'),('fp64','fp64'),('dense','ordered')]:
                test=stage(u,spec,rot,red);counts[rot+'_'+red]={k:int((test[k]!=gold[k]).sum()) for k in ('initial','s16','b16','code')}
            for row,group in index.tolist():
                def values(a):
                    return {k:float(a[k][row,group,0]) for k in ('s','s16','b','b16')}
                coords=torch.where(gold['initial'][row,group]!=naive['initial'][row,group])[0]
                records.append(dict(candidate=name,layer=f['layer'],token=int(f['token'][row]),sender=int(f['sender'][row]),
                    row=row,group=group,oracle=values(gold),fast=values(naive),
                    first_assignment_changes=[dict(channel=group*spec.group+i,
                        dense_input=float(gold['initial_float'][row,group,i]),fast_input=float(naive['initial_float'][row,group,i])) for i in coords.tolist()],
                    whole_layer_different_elements=counts))
    return dict(fixture=meta,records=records)


def holdout(arch,device):
    width={'olmoe':2048,'granite':1024}[arch];experts={'olmoe':64,'granite':32}[arch]
    base=dc.P5/'dist/fixtures'/arch;meta=json.loads(base.with_suffix('.json').read_text())
    archive=base.with_suffix('.safetensors');assert dc.sha(archive)==meta['capture_sha256']
    d=load_file(str(archive));a,b=[rate.frame(d,l,experts) for l in (2,3)]
    keys=a['active'];keys=keys[(keys%8!=keys//8%8)&torch.isin(keys,b['active'])]
    assert len(keys)==len(keys.unique()) and len(keys)>0
    stride=((len(a['h'])+7)//8)*8
    f=[rate.materialize(q,keys,len(keys),stride,arch,l,device) for q,l in zip((a,b),(2,3))]
    with patch.object(dc,'source',ordered.source):
        r=rate.screen(f,list(rate.ARMS),width,device)
    cases={name:r[old] for name,old in ordered.BASE.items()}
    return dict(layers=[2,3],pairs=len(keys),capture=meta['capture_sha256'],candidates=cases,
        eligible=[k for k,rows in cases.items() if all(x['strict_layer_pass'] and x['bytes_different']==0 for x in rows)])


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['explain','holdout','offline'])
    p.add_argument('--device',default='cpu');p.add_argument('--base-device-gate',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();torch.set_num_threads(1);ordered.register();dev=dc.normalize_device(a.device)
    if a.output.exists():raise ValueError('Use a new output path')
    if a.action=='offline':
        import compile_offline
        compile_offline.MODES={k:dc.MODES[v] for k,v in ordered.CANDIDATES.items()}
        compile_offline.source=ordered.source;compile_offline.build_id=lambda:dc.build_id()|ordered.digest()
        sys.argv=[sys.argv[0],'--output',str(a.output)];compile_offline.main();return
    if a.action=='holdout' and dev.type=='cuda':
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False;ordered.check_device_gate(a.base_device_gate,dev)
    result={m:(describe(m) if a.action=='explain' else holdout(m,dev)) for m in ('granite','olmoe')}
    shared.save_json(a.output,dict(action=a.action,device=str(dev),sources=ordered.digest()|{str(Path(__file__).resolve().relative_to(dc.ROOT)):dc.sha(__file__)},
        results=result,torch=str(torch.__version__)))
if __name__=='__main__':main()
